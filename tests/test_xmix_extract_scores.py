#
# xMIx: in-kernel sparse attention-score extraction (FA2 split-KV, hdim128 bf16).
#
# For each (head, query row) the kernel must emit a SUPERSET of the key
# positions whose softmax probability is >= t, with values from which the exact
# probability is recovered as P = exp2(val - lse / ln 2), while leaving the
# attention output within the usual tolerance of a dense fp32 reference.
#
import math
from typing import List, Tuple

import pytest
import torch

try:
    # Built into vLLM / OrigaMI (VLLM_FLASH_ATTN_SRC_DIR=<this repo>)
    from vllm.vllm_flash_attn.flash_attn_interface import (
        flash_attn_varlen_func,
        is_fa_version_supported,
    )
except ImportError:
    # Standalone build of this repo
    from vllm_flash_attn.flash_attn_interface import (
        flash_attn_varlen_func,
        is_fa_version_supported,
    )

pytestmark = pytest.mark.skipif(not is_fa_version_supported(2), reason="FA2 not available")

HEAD_SIZE = 128
DTYPE = torch.bfloat16
NUM_BLOCKS = 2048
LOG2E = 1.4426950408889634

# name -> (seq_lens as (query_len, kv_len), (num_query_heads, num_kv_heads))
CASES = {
    # causal prefill kernel, one split
    "prefill": ([(1, 1328), (5, 18), (129, 463)], (16, 2)),
    # exactly two masked key blocks (kBlockM=64 rows, kBlockN=128 keys), n_block_max <= 3
    "prefill_square": ([(300, 300)], (8, 2)),
    "prefill_long": ([(1000, 1500), (3, 2049)], (8, 2)),
    # max_seqlen_q == 1 and GQA: ngroups-swapped path, non-causal kernel, num_splits > 1
    "decode_swapped": ([(1, 1328), (1, 18), (1, 463)], (16, 2)),
    # larger batch keeps num_splits == 1 on the swapped path
    "decode_b48": ([(1, int(x)) for x in torch.randint(1, 600, (48,), generator=torch.Generator().manual_seed(0))], (32, 8)),
}
THRESHOLDS = [0.5, 0.05, 0.01]
CAND_FACTOR = 8


def _ref_probs_lse(query, key_cache, query_lens, kv_lens, block_tables, scale):
    """Per sequence: dense fp32 probabilities [H, qlen, kvlen] (masked -> 0) and lse [H, qlen]."""
    bt = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape
    probs, lses = [], []
    start = 0
    for i, (qlen, kvlen) in enumerate(zip(query_lens, kv_lens)):
        q = query[start:start + qlen].float()  # [qlen, H, D]
        nblk = (kvlen + block_size - 1) // block_size
        k = key_cache[bt[i, :nblk]].view(-1, num_kv_heads, head_size)[:kvlen].float()
        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) * scale
        mask = torch.triu(torch.ones(qlen, kvlen, dtype=torch.bool), diagonal=kvlen - qlen + 1)
        s.masked_fill_(mask[None], float("-inf"))
        probs.append(torch.softmax(s, dim=-1))
        lses.append(torch.logsumexp(s, dim=-1))
        start += qlen
    return probs, lses


def _make_inputs(seq_lens, num_heads, block_size):
    torch.cuda.manual_seed_all(0)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_q, num_kv = num_heads
    query = torch.randn(sum(query_lens), num_q, HEAD_SIZE, dtype=DTYPE)
    key_cache = torch.randn(NUM_BLOCKS, block_size, num_kv, HEAD_SIZE, dtype=DTYPE)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32)
    max_blocks = (max(kv_lens) + block_size - 1) // block_size
    block_tables = torch.randint(0, NUM_BLOCKS, (len(seq_lens), max_blocks), dtype=torch.int32)
    return query, key_cache, value_cache, cu_query_lens, seqused_k, block_tables, query_lens, kv_lens


def _scores_buffers(total_q, num_q_heads, cand_cap, guard=1024):
    """Token-major candidate buffers plus a guard region after cols to detect OOB writes."""
    cols_flat = torch.full((total_q * num_q_heads * cand_cap + guard,), -1, dtype=torch.int32)
    cols = cols_flat[: total_q * num_q_heads * cand_cap].view(total_q, num_q_heads, cand_cap)
    vals = torch.zeros(total_q, num_q_heads, cand_cap, dtype=torch.float32)
    counts = torch.full((total_q, num_q_heads), 12345, dtype=torch.int32)  # op must zero it
    overflow = torch.zeros(1, dtype=torch.int32)
    enable = torch.ones(1, dtype=torch.int32)
    return dict(scores_cols=cols, scores_vals=vals, scores_counts=counts,
                scores_overflow=overflow, scores_enable=enable), cols_flat


def _call(query, key_cache, value_cache, cu_query_lens, seqused_k, block_tables, query_lens, kv_lens, scale, **extra):
    return flash_attn_varlen_func(
        q=query, k=key_cache, v=value_cache,
        cu_seqlens_q=cu_query_lens, seqused_k=seqused_k,
        max_seqlen_q=max(query_lens), max_seqlen_k=max(kv_lens),
        softmax_scale=scale, causal=True, window_size=(-1, -1),
        block_table=block_tables, softcap=0, fa_version=2,
        return_softmax_lse=True, **extra,
    )


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("t", THRESHOLDS)
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("ascending", [True, False], ids=["asc", "desc"])
@torch.inference_mode()
def test_extract_scores(case: str, t: float, block_size: int, ascending: bool) -> None:
    torch.set_default_device("cuda")
    seq_lens, num_heads = CASES[case]
    inputs = _make_inputs(seq_lens, num_heads, block_size)
    query, key_cache, value_cache, cu_query_lens, seqused_k, block_tables, query_lens, kv_lens = inputs
    scale = HEAD_SIZE**-0.5
    total_q, num_q_heads = query.shape[0], query.shape[1]
    cap = int(math.floor(1.0 / t))
    cand_cap = CAND_FACTOR * cap

    # 1. extraction off: the vanilla kernel is untouched
    out_off, lse_off = _call(*inputs, scale)
    # 2. extraction on
    bufs, cols_flat = _scores_buffers(total_q, num_q_heads, cand_cap)
    out_on, lse_on = _call(*inputs, scale, scores_threshold=t, scores_ascending=ascending, **bufs)
    torch.cuda.synchronize()
    if not ascending:
        # vanilla block order: the extraction kernel performs the same floating-point
        # operations in the same order as the vanilla kernel -> O and LSE bitwise identical
        assert torch.equal(out_on, out_off), f"{case}: descending-order O differs from vanilla"
        assert torch.equal(lse_on, lse_off), f"{case}: descending-order LSE differs from vanilla"

    probs, lses = _ref_probs_lse(query, key_cache, query_lens, kv_lens, block_tables, scale)
    ref_out = torch.cat([
        torch.einsum("hqk,khd->qhd", p, torch.repeat_interleave(
            value_cache[block_tables[i, : (kv + block_size - 1) // block_size].cpu().numpy()]
            .view(-1, num_heads[1], HEAD_SIZE)[:kv].float(), num_q_heads // num_heads[1], dim=1))
        for i, (p, kv) in enumerate(zip(probs, kv_lens))
    ])
    torch.testing.assert_close(out_off, ref_out.to(DTYPE), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out_on, ref_out.to(DTYPE), atol=2e-2, rtol=1e-2)
    # ascending block order changes fp32 accumulation order: close, not bitwise
    torch.testing.assert_close(lse_on, lse_off, atol=1e-3, rtol=1e-4)
    assert lse_on.shape == (num_q_heads, total_q)

    cols, vals, counts = bufs["scores_cols"], bufs["scores_vals"], bufs["scores_counts"]
    assert int(bufs["scores_overflow"]) == 0, "unexpected candidate overflow"
    assert (counts <= cand_cap).all()
    assert (cols_flat[total_q * num_q_heads * cand_cap:] == -1).all(), "write past the candidate buffer"

    lse2 = (lse_on.float() * LOG2E).t()  # [total_q, H]
    margin = 1e-3
    start = 0
    for i, (qlen, kvlen) in enumerate(zip(query_lens, kv_lens)):
        p_ref = probs[i]  # [H, qlen, kvlen]
        c = cols[start:start + qlen].long()  # [qlen, H, cand_cap]
        v = vals[start:start + qlen]
        n = counts[start:start + qlen]  # [qlen, H]
        slot_ok = torch.arange(cand_cap)[None, None, :] < n[..., None]

        # candidates are valid, unique, causal key positions
        assert ((c >= 0) & (c < kvlen))[slot_ok].all(), f"{case}: col out of range"
        qpos = kvlen - qlen + torch.arange(qlen)
        assert (c <= qpos[:, None, None])[slot_ok].all(), f"{case}: col violates causality"
        got = torch.zeros(qlen, num_q_heads, kvlen, dtype=torch.int32)
        got.scatter_add_(2, c.clamp(0, kvlen - 1), slot_ok.int())
        assert (got <= 1).all(), f"{case}: duplicate col in a row"
        got = got.bool().permute(1, 0, 2)  # [H, qlen, kvlen]

        # superset: every entry clearly >= t must be a candidate
        must = p_ref >= t * (1 + margin) + 1e-6
        assert (must <= got).all(), f"{case}: missing entries >= t"

        # recovered probabilities match the reference at every candidate
        p_rec = torch.exp2(v - lse2[start:start + qlen][:, :, None])  # [qlen, H, cand_cap]
        p_at = torch.gather(p_ref.permute(1, 0, 2), 2, c.clamp(0, kvlen - 1))  # [qlen, H, cand_cap]
        err = (p_rec - p_at).abs()
        assert (err[slot_ok] <= 1e-3 + 2e-2 * p_at[slot_ok]).all(), f"{case}: value mismatch"

        # and after thresholding the recovered values, the set equals the reference set
        kept = slot_ok & (p_rec >= t)
        got_kept = torch.zeros(qlen, num_q_heads, kvlen, dtype=torch.int32)
        got_kept.scatter_add_(2, c.clamp(0, kvlen - 1), kept.int())
        got_kept = got_kept.bool().permute(1, 0, 2)
        may = p_ref >= t * (1 - margin) - 1e-6
        assert (must <= got_kept).all() and (got_kept <= may).all(), f"{case}: thresholded set mismatch"
        start += qlen


@pytest.mark.parametrize("extract", [False, True], ids=["vanilla", "extract"])
@pytest.mark.parametrize("a_len", [24, 300])
@pytest.mark.parametrize("ascending", [True, False], ids=["asc", "desc"])
@torch.inference_mode()
def test_rows_independent_of_batch(extract: bool, a_len: int, ascending: bool) -> None:
    """Prefill rows of one sequence must be BITWISE identical whether the
    sequence is alone in the batch or packed between other sequences (same
    tokens, same KV blocks). Holds for the vanilla kernel; must hold for the
    extraction kernel too (its O, LSE and candidate sets)."""
    torch.set_default_device("cuda")
    torch.cuda.manual_seed_all(1)
    num_q, num_kv, block_size, t = 16, 2, 16, 0.05
    key_cache = torch.randn(NUM_BLOCKS, block_size, num_kv, HEAD_SIZE, dtype=DTYPE)
    value_cache = torch.randn_like(key_cache)
    scale = HEAD_SIZE**-0.5
    # A: the tracked sequence (prefill, kv == q); B and C: neighbours of other lengths
    seqs = {"B": (300, 700), "A": (a_len, a_len), "C": (5, 1328)}
    q = {k: torch.randn(ql, num_q, HEAD_SIZE, dtype=DTYPE) for k, (ql, _) in seqs.items()}
    max_blocks = (1328 + block_size - 1) // block_size
    bt = {k: torch.randint(0, NUM_BLOCKS, (1, max_blocks), dtype=torch.int32) for k in seqs}

    def run(order):
        query = torch.cat([q[k] for k in order])
        qlens = [seqs[k][0] for k in order]
        kvlens = [seqs[k][1] for k in order]
        cu = torch.tensor([0] + qlens, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        extra, bufs = {}, None
        if extract:
            bufs, _ = _scores_buffers(sum(qlens), num_q, CAND_FACTOR * int(1 / t))
            extra = dict(scores_threshold=t, scores_ascending=ascending, **bufs)
        out, lse = flash_attn_varlen_func(
            q=query, k=key_cache, v=value_cache, cu_seqlens_q=cu,
            seqused_k=torch.tensor(kvlens, dtype=torch.int32),
            max_seqlen_q=max(qlens), max_seqlen_k=max(kvlens), softmax_scale=scale,
            causal=True, window_size=(-1, -1), block_table=torch.cat([bt[k] for k in order]),
            softcap=0, fa_version=2, return_softmax_lse=True, **extra,
        )
        torch.cuda.synchronize()
        s = int(cu[order.index("A")]); e = s + seqs["A"][0]
        cands = None
        if extract:
            cols, vals, cnt = bufs["scores_cols"][s:e], bufs["scores_vals"][s:e], bufs["scores_counts"][s:e]
            assert int(bufs["scores_overflow"]) == 0
            # candidate SET per row (slot order within a block is lane order, so sort)
            cands = [sorted(zip(cols[r, h, : int(cnt[r, h])].tolist(), vals[r, h, : int(cnt[r, h])].tolist()))
                     for r in range(e - s) for h in range(num_q)]
        return out[s:e].clone(), lse[:, s:e].clone(), cands

    out_alone, lse_alone, c_alone = run(["A"])
    out_pack, lse_pack, c_pack = run(["B", "A", "C"])
    assert torch.equal(out_alone, out_pack), f"O of A depends on the batch ({'extract' if extract else 'vanilla'} kernel)"
    assert torch.equal(lse_alone, lse_pack), "LSE of A depends on the batch"
    if extract:
        assert c_alone == c_pack, "candidate sets of A depend on the batch"


@torch.inference_mode()
def test_extract_scores_disabled_and_overflow() -> None:
    torch.set_default_device("cuda")
    seq_lens, num_heads = CASES["prefill"]
    inputs = _make_inputs(seq_lens, num_heads, 16)
    query = inputs[0]
    scale = HEAD_SIZE**-0.5
    total_q, num_q_heads = query.shape[0], query.shape[1]

    # device-side enable == 0: the kernel runs (default, descending order) but writes nothing
    bufs, _ = _scores_buffers(total_q, num_q_heads, 16)
    bufs["scores_enable"].zero_()
    out, _ = _call(*inputs, scale, scores_threshold=0.05, **bufs)
    out_ref, _ = _call(*inputs, scale)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=1e-2)
    assert (bufs["scores_counts"] == 0).all() and int(bufs["scores_overflow"]) == 0
    assert (bufs["scores_cols"] == -1).all()

    # tiny capacity: counts keep growing past cand_cap, the sticky flag is set,
    # nothing is written outside the buffer
    cand_cap = 2
    bufs, cols_flat = _scores_buffers(total_q, num_q_heads, cand_cap)
    _call(*inputs, scale, scores_threshold=0.01, **bufs)
    torch.cuda.synchronize()
    assert int(bufs["scores_overflow"]) == 1
    assert (bufs["scores_counts"] > cand_cap).any()
    assert (cols_flat[total_q * num_q_heads * cand_cap:] == -1).all()


@torch.inference_mode()
def test_extract_scores_rejects_unsupported() -> None:
    torch.set_default_device("cuda")
    seq_lens, num_heads = CASES["prefill"]
    inputs = _make_inputs(seq_lens, num_heads, 16)
    query = inputs[0]
    scale = HEAD_SIZE**-0.5
    total_q, num_q_heads = query.shape[0], query.shape[1]
    bufs, _ = _scores_buffers(total_q, num_q_heads, 16)
    with pytest.raises(RuntimeError):  # t must be > 0
        _call(*inputs, scale, scores_threshold=0.0, **bufs)
    with pytest.raises(RuntimeError):  # fp16 is not built
        fp16 = (inputs[0].half(), inputs[1].half(), inputs[2].half()) + tuple(inputs[3:])
        _call(*fp16, scale, scores_threshold=0.05, **bufs)
    with pytest.raises(RuntimeError):  # wrong counts shape
        bad = dict(bufs)
        bad["scores_counts"] = torch.zeros(total_q, num_q_heads + 1, dtype=torch.int32)
        _call(*inputs, scale, scores_threshold=0.05, **bad)
