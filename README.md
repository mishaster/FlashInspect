# FlashInspect: FlashAttention with attention-score extraction

This branch adds **FlashInspect** to vLLM's FlashAttention: a FlashAttention-2 kernel
that also returns the sparse attention probabilities `P ≥ t` of every query row while
computing attention, at FlashAttention speed. It is the attention-score backend of
[OrigaMI](https://github.com/mishaster/OrigaMI)
([paper](https://arxiv.org/abs/2607.22595)).

- **Base:** [vllm-project/flash-attention](https://github.com/vllm-project/flash-attention)
  at commit `86f8f15`, the version pinned by the vLLM release OrigaMI is built on.
  The vanilla kernels are not modified; extraction is a separate kernel that runs only
  when the caller passes the score buffers.
- **Kernel:** `csrc/flash_attn/src/flash_fwd_extract_kernel.h`. Design notes:
  [docs/kernel_differences_explained.md](docs/kernel_differences_explained.md).
- **API:** `flash_attn_varlen_func(..., scores_cols, scores_vals, scores_counts,
  scores_overflow, scores_enable, scores_threshold, scores_ascending)`.
  With `scores_ascending=False` the attention output and LSE are bitwise identical to
  vanilla FlashAttention.
- **Scope:** FA2, paged KV cache, head size 128, bf16; no ALiBi, softcap, dropout or
  sliding window.

### Using it with OrigaMI

```bash
git clone -b flashinspect https://github.com/mishaster/flash-attention.git flashinspect
cd /path/to/OrigaMI
VLLM_FLASH_ATTN_SRC_DIR=/path/to/flashinspect pip install -e . --no-build-isolation
XMIX_ATTN_SCORES_THRESHOLD=0.01 XMIX_ATTN_SCORES_BACKEND=fa \
    vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --disable-cascade-attn
```

`XMIX_ATTN_SCORES_FA_ORDER=desc` selects the bitwise-identical order. For faster
development builds, the CMake option `FA2_HDIM128_ONLY` (off by default) compiles
only the head size 128 kernels.

### Tests

```bash
pytest tests/test_xmix_extract_scores.py
```

### License

BSD-3-Clause, as upstream (see [LICENSE](LICENSE)). The attention-score extraction is
a modification by the OrigaMI authors under the same license.

---

# FlashAttention for vLLM

This is a fork of https://github.com/Dao-AILab/flash-attention customized for vLLM.

We have the following customizations:

- Build: Cmake, torch library (this package is bundled into vLLM).
- Size: reduced templating and removal of (training) kernels
- Features: Small page size support (FA2), DCP support (FA3)
- Performance: Some decode specific optimizations for sizes we care about; as well as mixed batch performance optimizations. (Upstream is understandably hesitant on specializing for inference as they also need to support training; we on the other hand compile out the backward pass kernels and do not test that our optimizations do not break them.)
