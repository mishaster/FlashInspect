# FlashInspect: FlashAttention with attention-score extraction

**FlashInspect is an adaptation of the FlashAttention algorithm** that also returns
the sparse attention probabilities `P ≥ t` of every query row while it computes
attention, at FlashAttention speed. It is the attention-score backend of
[OrigaMI](https://github.com/mishaster/OrigaMI)
([paper](https://arxiv.org/abs/2607.22595)).

> **Credit.** FlashInspect is built directly on
> [FlashAttention](https://github.com/Dao-AILab/flash-attention) by Tri Dao and
> collaborators, through vLLM's fork
> [vllm-project/flash-attention](https://github.com/vllm-project/flash-attention).
> The attention algorithm, the FlashAttention-2 kernel the extraction kernel is derived
> from, and the build system are their work. FlashInspect adds the score-extraction
> kernel and its API. If you use FlashInspect, please also cite FlashAttention
> (see [Citation](#citation)).

- **Base:** [vllm-project/flash-attention](https://github.com/vllm-project/flash-attention)
  at commit `86f8f15`, the version pinned by the vLLM version OrigaMI is built on.
  The vanilla kernels are not modified; extraction is a separate kernel that runs only
  when the caller passes the score buffers.
- **Kernel:** `csrc/flash_attn/src/flash_fwd_extract_kernel.h`. Design notes:
  [docs/kernel_differences_explained.md](docs/kernel_differences_explained.md).
- **API:** `flash_attn_varlen_func(..., scores_cols, scores_vals, scores_counts,
  scores_overflow, scores_enable, scores_threshold, scores_ascending)`.
  With the default `scores_ascending=False` (vanilla key-block order) the attention
  output and LSE are bitwise identical to vanilla FlashAttention. `True` visits block 0
  first: a tighter candidate bound, but the output differs from vanilla by bf16 rounding.
- **Scope:** FA2, paged KV cache, head size 128, bf16; no ALiBi, softcap, dropout or
  sliding window.

### Using it with OrigaMI

```bash
git clone https://github.com/mishaster/FlashInspect.git
cd /path/to/OrigaMI
VLLM_FLASH_ATTN_SRC_DIR=/path/to/flashinspect pip install -e . --no-build-isolation
XMIX_ATTN_SCORES_THRESHOLD=0.01 XMIX_ATTN_SCORES_BACKEND=fa \
    vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --disable-cascade-attn
```

OrigaMI uses the bitwise-identical descending order by default
(`XMIX_ATTN_SCORES_FA_ORDER=asc` selects ascending). For faster
development builds, the CMake option `FA2_HDIM128_ONLY` (off by default) compiles
only the head size 128 kernels.

### Tests

```bash
pytest tests/test_xmix_extract_scores.py
```

### Citation

```bibtex
@misc{blum2026origamillmservingfirstclass,
      title={OrigaMI: An LLM Serving System with First-Class Interpretability Apps},
      author={Michael Blum and Mark Silberstein and Yaniv David},
      year={2026},
      eprint={2607.22595},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2607.22595},
}

@inproceedings{dao2022flashattention,
  title={Flash{A}ttention: Fast and Memory-Efficient Exact Attention with {IO}-Awareness},
  author={Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{\'e}, Christopher},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2022}
}

@inproceedings{dao2023flashattention2,
  title={Flash{A}ttention-2: Faster Attention with Better Parallelism and Work Partitioning},
  author={Dao, Tri},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024}
}
```

### License

BSD-3-Clause, as upstream (see [LICENSE](LICENSE)); the original copyright notices are
kept. The attention-score extraction is a modification by the OrigaMI authors under the
same license.

---

*The original README of vLLM's FlashAttention fork follows.*

# FlashAttention for vLLM

This is a fork of https://github.com/Dao-AILab/flash-attention customized for vLLM.

We have the following customizations:

- Build: Cmake, torch library (this package is bundled into vLLM).
- Size: reduced templating and removal of (training) kernels
- Features: Small page size support (FA2), DCP support (FA3)
- Performance: Some decode specific optimizations for sizes we care about; as well as mixed batch performance optimizations. (Upstream is understandably hesitant on specializing for inference as they also need to support training; we on the other hand compile out the backward pass kernels and do not test that our optimizations do not break them.)
