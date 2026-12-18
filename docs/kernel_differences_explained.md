# `flash_fwd_extract_kernel.h` versus the vanilla split-KV kernel

Companion note to `csrc/flash_attn/src/flash_fwd_extract_kernel.h`.
Line numbers refer to the files in this release.

## 1. Why the extraction kernel is *shorter* although it does more

| Function | File | Lines | Length |
|---|---|---|---|
| `compute_attn_1rowblock_splitkv` (vanilla) | `flash_fwd_kernel.h` | 499–1086 | 588 |
| `compute_attn_1rowblock_splitkv_extract` | `flash_fwd_extract_kernel.h` | 132–509 | 378 |
| `xmix_extract_candidates` (the new scan) | `flash_fwd_extract_kernel.h` | 55–127 | 73 |

About 270 vanilla lines are absent from the extraction kernel. They belong to four
groups, none of which the extraction kernel can be asked to execute:

1. **Append-KV: writing new K/V into the paged cache, with rotary embedding
   (vanilla 695–805, 111 lines).** The vanilla split-KV kernel doubles as the
   `flash_attn_with_kvcache` kernel, which appends the current step's keys/values
   into the cache and applies RoPE to them before attending. vLLM never uses that
   entry point: it writes the cache itself and calls `varlen_fwd`. The launcher only
   selects the extraction kernel when `Append_KV` is false, so this block would be
   dead code.
2. **Rotary embedding of Q (vanilla 808–847, 40 lines).** Same origin. vLLM rotates
   Q before calling attention, so only the plain Q load remains.
3. **Two loops collapsed into one (vanilla 878–954 masked loop, 957–1008 unmasked
   loop, 129 lines; extraction 379–433, 55 lines).** The vanilla kernel walks key
   blocks *downward* and splits the work into a loop for the top one or two blocks
   that need masking and a second loop for the rest, each with its own copy of the
   load / GEMM / softmax / PV code. The extraction kernel uses a single loop body
   for both, in either key-block order (see below):
   the mask call is skipped for blocks below `first_masked_block` (the same block set
   the vanilla kernel masks). This is where most of the "missing" code went.
4. **Features the host rejects together with extraction: ALiBi, local sliding
   window, softcap.** Each is a template parameter in the vanilla kernel; each adds a
   few lines and multiplies the number of compiled variants. `mha_varlen_fwd` raises
   if any of them is requested with extraction, the launcher mirrors that, and the
   extraction kernel hard-wires them off (`Mask<Is_causal, false, false>`).

Why a separate function instead of `if constexpr` branches inside the vanilla one:
the vanilla path must stay byte-identical, and the simplest guarantee is to not touch
its source. Copying only the subset vLLM exercises also keeps the new instantiations
at four kernels (causal/non-causal × Split on/off) instead of doubling every vanilla
variant, which matters for the long FA2 compile.

**Key-block order** (`scores_ascending`, a template parameter). Descending (the
default) is the vanilla kernel's order: the same floating-point operations in the same
order, so O and the LSE are bitwise identical to vanilla FlashAttention, at the cost of
more false-positive candidates early in a row. Ascending (block 0 first) puts the
attention sink into the running max and sum first, which gives the tightest candidate
bound, but changes the bf16 rounding of O; over many layers and long contexts that can
change the model's output.

Identical between the two kernels: the early-exit block for empty splits, the Q/K/V
tensor and shared-memory setup, the predicate setup, the K/V prefetch pipeline
(K of the next block in iteration order is fetched while the current one is processed), the
`softmax_rescale_o` calls, the PV GEMM, and the whole epilogue that normalizes O and
writes O and the LSE.

## 2. How the work is split over threads (background for the scan)

- One **thread block (CTA)** = 128 threads = 4 warps. It handles a tile of
  `kBlockM = 64` query rows of one (sequence, head) and *all* key blocks of its
  split. The grid has one CTA per (64-row query tile, sequence, head[, split]).
- Inside the CTA the key blocks (`kBlockN = 128` keys each) are processed
  **sequentially by the key-block loop** (`for (int it = 0; it < n_blocks; ++it, n_block += step)`) — not by
  launching further thread blocks. Each iteration computes the 64×128 score tile
  S = Q·Kᵀ for that key block with tensor-core MMA instructions, in parallel over
  all 128 columns.
- Each **warp** owns 16 of the 64 rows (`TiledMma` is 4 warps along M, 16-row
  atoms). The MMA atom `m16n8k16` produces a 16×8 output fragment spread over the 32
  lanes: each lane holds 2 rows (`lane/4` and `lane/4 + 8`) × 2 adjacent columns
  (`(lane%4)*2`, `+1`). 128 columns = 16 such 8-column tiles, so each lane ends up
  holding **2 rows × 32 columns** of the score tile, the columns being
  `(lane%4)*2 + 8*nj + j` for `nj ∈ 0..15`, `j ∈ 0..1`.
- The 4 lanes with the same `lane/4` form a **quad**; together they cover all 128
  columns of the same 2 rows. That is why row reductions (max, sum) in FlashAttention
  are per-thread partial reductions followed by a 4-lane shuffle reduction.

So "each thread owns 2 rows × (kBlockN/4) columns" means: of the 64×128 tile of the
*current key block*, this thread's registers hold the scores of 2 query rows (8 rows
apart in the tile, not consecutive tokens) at 32 of the 128 key columns. Nothing is
sequential across columns; the sequential dimension is the key-block loop.

## 3. `xmix_extract_candidates` line by line

Called once per key block, right after `softmax_rescale_o`, so `acc_s` holds
p̃ᵢⱼ = exp(sᵢⱼ − m_running) in [0, 1] and `softmax` holds the running row max
(already quad-reduced) and the running row sum (thread-partial).

**Line 59, `make_tensor(acc_s.data(), convert_layout_acc_rowcol(acc_s.layout()))`.**
CuTe's `make_tensor(pointer, layout)` builds a *view*: same registers, different
indexing, no copy. `acc_s` is laid out as the MMA produced it, `(MMA=4, MMA_M, MMA_N)`
= 4 accumulator values per atom × 1 × 16 atoms. `convert_layout_acc_rowcol` reshapes
that to `(nrow=(2,1), ncol=(2,16))`, so `scores(mi, ni)` addresses "row `mi`, column
`ni`" of this thread's 2×32 slice. `ni = j + 2*nj` (j fastest), which is how line 117
turns `ni` back into a key column.

**`mi`** (lines 73, 93) selects which of the thread's two rows: `mi = 0` is tile row
`lane/4`, `mi = 1` is tile row `lane/4 + 8` (plus the warp's 16-row offset and the
tile's 64-row offset). `cnt_idx[mi]` is that row's index into the candidate buffers
(`token * num_heads + head`), or −1 for a padded row beyond the sequence's length.

**Lines 73–87, per-row threshold and count.**
`Allreduce<4>::run(softmax.row_sum(mi), sum_op)` adds the 4 lanes' partial sums with
two `__shfl_xor_sync` steps, giving `l_row`, the full running row sum *including this
block*, in every lane. It is a reduced *copy*; `softmax.row_sum` itself stays partial
so the vanilla epilogue is unchanged. The candidate test is p̃ ≥ t·l_row (a provable
superset of P ≥ t, because the final max is ≥ the running max and the final sum is ≥
the running sum). `row_ok` gates padded rows and rows with no unmasked key yet; the
gate is a boolean, not an infinite threshold, because padded rows run on
uninitialized Q data whose scores can be Inf/NaN. `cnt[mi]` = number of this
thread's 32 columns that pass.

**Line 90, `__any_sync(0xffffffff, …)`.** Warp vote: true if any lane has a candidate
in either row. At useful thresholds most blocks emit nothing, so the whole warp skips
the rest. All 32 lanes evaluate it (the mask `0xffffffff` names all lanes), so the
early return is warp-uniform.

**Lines 95–98, the quad prefix sum.** `__shfl_up_sync(mask, var, delta)` is a warp
shuffle: every lane receives `var` from lane `laneId − delta` of the same warp (lanes
with `laneId < delta` keep their own value); `mask = 0xffffffff` means all 32 lanes
take part. Two steps give an inclusive prefix sum within each quad (a Hillis–Steele
scan): after step 1 (delta 1) lane q holds c_q + c_{q−1}; after step 2 (delta 2) it
adds lane q−2's step-1 value, so lane 3 holds c_0+c_1+c_2+c_3. The guards
`qlane >= 1` / `qlane >= 2` stop the scan from crossing into the neighbouring quad.
`__shfl_sync(mask, var, srcLane)` lets every lane read `var` from one source lane:
`lane | 3` is lane 3 of the quad (quad total), `lane & ~3` is lane 0 of the quad.
`excl = incl − cnt` is this lane's exclusive prefix: how many candidates the lower
lanes of the quad hold.

**Lines 100–104, claiming slots.** Lane 0 of the quad does one `atomicAdd` on the
row's counter in global memory, reserving `total` consecutive slots; the returned
old value is the quad's `base`, broadcast to the other three lanes. One atomic per
quad per block, and only when the quad has candidates. With split-KV decode several
CTAs write the same row, which is why this must be an atomic.

**Line 105, `if (cnt[mi] > 0 && row_ok[mi])`.** Only lanes that have candidates in
this row enter; the branch is divergent, so it contains only plain loads and stores
(all shuffles happened above, in convergent code). Inside: `slot = base + excl` is
this lane's first slot — lane 0's candidates come first, then lane 1's, and so on.
`max_scaled = m_running · scale · log2e` is the per-row constant needed to turn p̃
back into the logit. `row_base` is the start of this row in the `[T, H, cand_cap]`
buffers. The loop revisits the 32 columns; for each one that passes:
- if `slot < cand_cap`: write the key column and the value, advance `slot`;
- otherwise: set the sticky overflow flag and still advance `slot` (so the final
  count exceeds `cand_cap`, which the host can also detect per row).

**Where HBM is written.** Lines 117–118 are the candidate writes: plain global stores
from registers into `scores_cols_ptr` / `scores_vals_ptr` (int32 key position, fp32
value). Line 103 is the atomic on `scores_counts_ptr`, line 120 the overflow flag.
Nothing else in the scan touches memory; the scores tile itself stays in registers,
exactly as in vanilla FlashAttention. The attention output O and the LSE are written
in the epilogue (identical to the vanilla kernel). The post-pass on the vLLM side
(`xmix_scores_fa_compact_kernel`) later reads cols/vals/counts, computes
P = exp2(val − LSE/ln 2) with the LSE this kernel wrote, drops the false positives and
compacts the survivors into the existing `cols/vals/counts` output format.

**Why the value is `log2f(p̃) + max_scaled` (line 118).** It equals
s·scale·log2e, the scaled logit in log2 units, independent of the running max at the
time of the write. That makes the value valid across key blocks and across split-KV
splits, which each have their own running max, and lets the post-pass normalise with
the single final LSE. `log2f` only runs for the rare survivors.

**Column formula (line 117).** `n_block*kBlockN + (lane%4)*2 + (ni/2)*8 + (ni%2)` is
the absolute key position of element `(mi, ni)`, matching the index arithmetic in
`mask.h` for the same fragment layout. Because the paged block table maps sequence
blocks, this is directly the position in the sequence.

## 4. Where the final normalisation happens (and the false positives are dropped)

Not in the FlashAttention kernel. Inside the kernel the final row max and row sum are
only known after the last key block, and with split-KV decode not even then: each
split finishes with its own partial (m, l) and the separate combine kernel
(`combine_attn_seqk_parallel`) merges them into the final LSE. Rather than add two
normalisation paths (non-split epilogue, split combine), the kernel writes raw scaled
logits and leaves normalisation to one post-pass that always sees the final LSE.

The post-pass is the Triton kernel `xmix_scores_fa_compact_kernel` in
`vllm/activations_extractor/attn_scores.py` (vLLM side), launched by
`AttnScoresBuffers.compact_fa`, which `LayerHandle.run` calls through the app hook
right after the FlashAttention call in `vllm/v1/attention/backends/flash_attn.py`.
Per (token, head) row it:

1. reads `count` (clamped to `cand_cap`) and the first `count` candidate slots;
2. computes `P = exp2(val − LSE·log2e)` — since LSE = m_final + ln(l_final), this is
   exp(s − m_final) / l_final, the exact final probability (the LSE is the one the
   FlashAttention call returned, i.e. after the combine kernel when splits were used);
3. keeps `P ≥ t`, which discards the false positives admitted by the running-sum bound;
4. compacts the survivors with an exclusive prefix sum into this layer's
   `cols[l] / vals[l] / counts[l]` rows (the unchanged output format), with
   `counts = min(kept, cap)`.

It runs on the same CUDA stream immediately after the layer's FlashAttention call and
before the next layer's call, which is what allows one candidate scratch to be shared
by all layers. Cost: one program per 32 tokens per head reading at most a few hundred
bytes per row; a few microseconds per layer.

## 5. Sequential versus parallel key blocks, and what the post-pass needs

**Within one CTA, key blocks are sequential.** Each CTA walks its range of key blocks
one after the other with the online softmax: one running max m and one running sum l,
both updated per block, exactly as in the FlashAttention paper. In prefill there is a
single CTA per 64 query rows, so it sees every key block and finishes with the true
final m and l. Even there the candidates were written *during* the walk, when m and l
were still partial, so they need the final values afterwards.

**Across CTAs, key blocks run in parallel only in split-KV mode.** That is vLLM's
decode case: one query token per sequence gives too few CTAs to fill the GPU, so
FlashAttention splits each sequence's key range into `num_splits` chunks and launches
one CTA per chunk. Each CTA has its own partial (m, l) over its chunk and writes a
partial output and a partial LSE = m + ln l into accumulation buffers. The separate
combine kernel (`combine_attn_seqk_parallel`) then reduces them:
m_final = max of the partial maxes, l_final = Σₛ lₛ·exp(mₛ − m_final),
LSE = m_final + ln l_final, and the partial outputs are rescaled and summed the same
way. None of this is new; it is the vanilla FA2 split-KV design.

**The post-pass only needs the final LSE.** Because LSE = m_final + ln l_final, one
number per row packages both final statistics. `xmix_scores_fa_compact_kernel`
computes P = exp(s − LSE) = exp(s − m_final) / l_final for each candidate and drops the
ones below t. It never needs the partial maxes or sums, and it does not care which
split produced a candidate. The one property that makes this work is that the value
the kernel writes is the *absolute* scaled logit s (as `s·scale·log2e`), not the
block-relative p̃: p̃ depends on the running max at the moment of the write, which
differs between blocks and between splits, while s does not.

**Division of labour.** The FlashAttention kernels decide *which* entries might
survive (running-sum bound) and record their raw logits; FlashAttention's own
epilogue or combine kernel produces the final LSE as it always has; the post-pass
turns raw logits plus final LSE into exact probabilities and applies the threshold.

## 6. Per-block cost of the scan (no candidates)

Per thread: one 2-step shuffle reduction per row (4 shuffles), 64 compares and
adds, one warp vote. When candidates exist: 4 more shuffles per row, one atomic per
quad, and the stores. Register footprint: the extraction kernels compile to 240–252
registers with zero spills, below the vanilla kernels' 250–255.
