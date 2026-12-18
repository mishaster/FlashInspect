/******************************************************************************
 * xMIx: split-KV forward kernel variant that emits sparse attention scores.
 *
 * Copy of compute_attn_1rowblock_splitkv (flash_fwd_kernel.h) restricted to the
 * configuration vLLM uses (paged KV, no Append_KV / rotary / alibi / local
 * window / softcap) with two changes:
 *
 *  1. The key-block order is a template parameter. Ascending (block 0 first): the
 *     running max and running sum of a row include every earlier key (the
 *     attention sink at position 0 first), which gives the tightest candidate
 *     bound. Descending (the vanilla kernel's order): the same floating-point
 *     operations in the same order as the vanilla kernel, so O and LSE are
 *     bitwise identical to it; the bound is looser early in a row (more false
 *     positives). The K/V prefetch pipeline is the vanilla one in either direction.
 *
 *  2. After each block's online-softmax step the unnormalized probabilities
 *     p~_ij = exp(s_ij - m_running) are still in registers. The final probability
 *     is P_ij = exp(s_ij - m_final) / l_final <= p~_ij / l_running, because
 *     m_final >= m_running and l_final >= l_running. So every (i, j) with
 *     p~_ij >= t * l_running is a candidate for P_ij >= t, and no true survivor is
 *     ever missed. Candidates are written to HBM as (absolute key column,
 *     s_ij * scale * log2 e); the caller recovers P_ij = exp2(val - LSE_i / ln 2)
 *     with the LSE this kernel already returns, and drops the false positives.
 *
 * The vanilla kernel is untouched; this file is only instantiated when
 * params.scores_cols_ptr != nullptr (see run_flash_splitkv_fwd).
 ******************************************************************************/

#pragma once

#include "namespace_config.h"

#include <cute/tensor.hpp>

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>

#include "block_info.h"
#include "kernel_traits.h"
#include "utils.h"
#include "softmax.h"
#include "mask.h"

namespace FLASH_NAMESPACE {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

// Candidate scan for one key block. acc_s holds p~ (output of softmax_rescale_o), softmax holds
// the running row max (quad-reduced) and the thread-partial running row sum including this block.
// Each thread owns 2 rows x (kBlockN / 4) columns of the tile; the 4 lanes of a quad share rows.
// All shuffles run in convergent code; only plain loads/stores sit in the divergent region.
template<int kBlockN, typename Params, typename Tensor0, typename SoftmaxT>
__forceinline__ __device__ void xmix_extract_candidates(const Params &params, Tensor0 &acc_s, SoftmaxT &softmax,
                                                        const int n_block, const int cnt_idx0, const int cnt_idx1) {
    // Reshape acc_s from (MMA=4, MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, MMA_N))
    Tensor scores = make_tensor(acc_s.data(), FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_s.layout()));
    static_assert(decltype(size<0>(scores))::value == 2, "extract kernel assumes 2 rows per thread (kBlockM == 16 * kNWarps)");
    constexpr int kNCols = decltype(size<1>(scores))::value;   // kBlockN / 4
    static_assert(kNCols * 4 == kBlockN);

    const int lane = threadIdx.x % 32;
    const int qlane = lane % 4;
    const int cnt_idx[2] = {cnt_idx0, cnt_idx1};
    SumOp<float> sum_op;

    float thr[2];
    int cnt[2];
    bool row_ok[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        // Reduced COPY of the running row sum; softmax.row_sum itself stays thread-partial so the
        // vanilla normalize_softmax_lse epilogue is unchanged.
        const float l_row = Allreduce<4>::run(softmax.row_sum(mi), sum_op);
        // Rows that must never emit: padded rows (cnt_idx < 0; their sQ rows hold uninitialized
        // data, so their scores can be Inf/NaN and no float compare may be trusted), and rows with
        // no unmasked key yet (l_row == 0, all p~ == 0). Gate on a boolean, not on the threshold.
        row_ok[mi] = cnt_idx[mi] >= 0 && l_row > 0.f;
        thr[mi] = params.scores_threshold * l_row;
        cnt[mi] = 0;
        if (row_ok[mi]) {
            #pragma unroll
            for (int ni = 0; ni < kNCols; ++ni) { cnt[mi] += scores(mi, ni) >= thr[mi] ? 1 : 0; }
        }
    }

    // Most blocks emit nothing at useful thresholds: one warp-uniform test skips the rest.
    if (!__any_sync(0xffffffffu, (cnt[0] | cnt[1]) != 0)) { return; }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        // Inclusive prefix of cnt over the 4 lanes of the quad (lanes 4k..4k+3 share a row).
        int incl = cnt[mi];
        int v = __shfl_up_sync(0xffffffffu, incl, 1); if (qlane >= 1) { incl += v; }
        v = __shfl_up_sync(0xffffffffu, incl, 2);     if (qlane >= 2) { incl += v; }
        const int total = __shfl_sync(0xffffffffu, incl, lane | 3);
        const int excl = incl - cnt[mi];
        int base = 0;
        // total > 0 implies some lane of the quad had row_ok, and the quad shares the row, so
        // cnt_idx[mi] >= 0 here; the extra test keeps the OOB impossible even if that changes.
        if (qlane == 0 && total > 0 && cnt_idx[mi] >= 0) { base = atomicAdd(params.scores_counts_ptr + cnt_idx[mi], total); }
        base = __shfl_sync(0xffffffffu, base, lane & ~3);
        if (cnt[mi] > 0 && row_ok[mi]) {
            int slot = base + excl;
            // s_ij * scale * log2(e) = log2(p~_ij) + m_running * scale * log2(e)
            const float max_scaled = softmax.row_max(mi) * params.scale_softmax_log2;
            const int64_t row_base = int64_t(cnt_idx[mi]) * params.scores_cand_cap;
            #pragma unroll
            for (int ni = 0; ni < kNCols; ++ni) {
                const float p = scores(mi, ni);
                if (p >= thr[mi]) {
                    if (slot < params.scores_cand_cap) {
                        // Column of element (mi, ni) in the rowcol layout: ni = j + 2 * nj,
                        // col = n_block * kBlockN + (lane % 4) * 2 + nj * 8 + j   (see mask.h)
                        params.scores_cols_ptr[row_base + slot] = n_block * kBlockN + qlane * 2 + (ni / 2) * 8 + (ni % 2);
                        params.scores_vals_ptr[row_base + slot] = log2f(p) + max_scaled;
                    } else {
                        *params.scores_overflow_ptr = 1;
                    }
                    ++slot;
                }
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Kernel_traits, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Split, bool Ascending, typename Params>
inline __device__ void compute_attn_1rowblock_splitkv_extract(const Params &params, const int bidb, const int bidh, const int m_block, const int n_split_idx, const int num_n_splits) {

    using Element = typename Kernel_traits::Element;
    using ElementAccum = typename Kernel_traits::ElementAccum;
    using index_t = typename Kernel_traits::index_t;

    // Shared memory.
    extern __shared__ char smem_[];

    // The thread index.
    const int tidx = threadIdx.x;

    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kNWarps = Kernel_traits::kNWarps;
    static_assert(kBlockM == 16 * kNWarps, "extract kernel assumes one 16-row MMA tile per warp (2 rows per thread)");

    using GmemTiledCopyO = std::conditional_t<
        !Split,
        typename Kernel_traits::GmemTiledCopyO,
        typename Kernel_traits::GmemTiledCopyOaccum
    >;
    using ElementO = std::conditional_t<!Split, Element, ElementAccum>;

    const BlockInfo</*Varlen=*/!Is_even_MN> binfo(params, bidb);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;

    const int n_blocks_per_split = ((binfo.actual_seqlen_k + kBlockN - 1) / kBlockN + num_n_splits - 1) / num_n_splits;
    const int n_block_min = n_split_idx * n_blocks_per_split;
    int n_block_max = std::min(cute::ceil_div(binfo.actual_seqlen_k, kBlockN), (n_split_idx + 1) * n_blocks_per_split);
    if (Is_causal) {
        n_block_max = std::min(n_block_max,
                               cute::ceil_div((m_block + 1) * kBlockM + binfo.actual_seqlen_k - binfo.actual_seqlen_q + params.window_size_right, kBlockN));
    }
    if (n_block_min >= n_block_max) {  // This also covers the case where n_block_max <= 0
        // We exit early and write 0 to gOaccum and -inf to gLSEaccum.
        // Otherwise we might read OOB elements from gK and gV,
        // or get wrong results when we combine gOaccum from different blocks.
        const index_t row_offset_o = binfo.q_offset(params.o_batch_stride, params.o_row_stride, bidb)
            + m_block * kBlockM * params.o_row_stride + bidh * params.o_head_stride;
        const index_t row_offset_oaccum = (((n_split_idx * params.b + bidb) * params.h + bidh) * params.seqlen_q
            + m_block * kBlockM) * params.d_rounded;
        const index_t row_offset_lseaccum = ((n_split_idx * params.b + bidb) * params.h + bidh) * params.seqlen_q + m_block * kBlockM;
        Tensor gOaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementO *>(Split ? params.oaccum_ptr : params.o_ptr) + (Split ? row_offset_oaccum : row_offset_o)),
                                      Shape<Int<kBlockM>, Int<kHeadDim>>{},
                                     make_stride(Split ? kHeadDim : params.o_row_stride, _1{}));
        Tensor gLSEaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum *>(Split ? params.softmax_lseaccum_ptr : params.softmax_lse_ptr) + row_offset_lseaccum),
                                      Shape<Int<kBlockM>>{}, Stride<_1>{});

        GmemTiledCopyO gmem_tiled_copy_Oaccum;
        auto gmem_thr_copy_Oaccum = gmem_tiled_copy_Oaccum.get_thread_slice(tidx);
        Tensor tOgOaccum = gmem_thr_copy_Oaccum.partition_D(gOaccum);
        Tensor tOrOaccum = make_tensor<ElementO>(shape(tOgOaccum));
        clear(tOrOaccum);
        // Construct identity layout for sO
        Tensor cO = make_identity_tensor(make_shape(size<0>(gOaccum), size<1>(gOaccum)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tOcO = gmem_thr_copy_Oaccum.partition_D(cO);
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgOaccum)));
        if (!Is_even_K) {
            #pragma unroll
            for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(0, 0, k)) < params.d; }
        }
        // Clear_OOB_K must be false since we don't want to write zeros to gmem
        FLASH_NAMESPACE::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
            gmem_tiled_copy_Oaccum, tOrOaccum, tOgOaccum, tOcO, tOpO, binfo.actual_seqlen_q - m_block * kBlockM
        );
        #pragma unroll
        for (int m = 0; m < size<1>(tOgOaccum); ++m) {
            const int row = get<0>(tOcO(0, m, 0));
            if (row < binfo.actual_seqlen_q - m_block * kBlockM && get<1>(tOcO(0, m, 0)) == 0) { gLSEaccum(row) = Split ? -INFINITY : INFINITY; }
        }
        return;
    }

    // Unlike the vanilla kernel we iterate over the key blocks in ascending order. gK / gV are
    // positioned at block 0 of the (head's) K/V; per-block offsets are added below.
    const int bidb_cache = params.cache_batch_idx == nullptr ? bidb : params.cache_batch_idx[bidb];
    const int *block_table = params.block_table == nullptr ? nullptr : params.block_table + bidb * params.block_table_batch_stride;
    const index_t row_offset_k = block_table == nullptr
        ? binfo.k_offset(params.k_batch_stride, params.k_row_stride, bidb_cache) + (bidh / params.h_h_k_ratio) * params.k_head_stride
        : (bidh / params.h_h_k_ratio) * params.k_head_stride; // block addresses are later resolved per-thread
    const index_t row_offset_v = block_table == nullptr
        ? binfo.k_offset(params.v_batch_stride, params.v_row_stride, bidb_cache) + (bidh / params.h_h_k_ratio) * params.v_head_stride
        : (bidh / params.h_h_k_ratio) * params.v_head_stride;

    Tensor mQ = make_tensor(make_gmem_ptr(reinterpret_cast<Element*>(params.q_ptr) + binfo.q_offset(params.q_batch_stride, params.q_row_stride, bidb)),
                            make_shape(binfo.actual_seqlen_q, params.h, params.d),
                            make_stride(params.q_row_stride, params.q_head_stride, _1{}));
    Tensor gQ = local_tile(mQ(_, bidh, _), Shape<Int<kBlockM>, Int<kHeadDim>>{},
                           make_coord(m_block, 0));  // (kBlockM, kHeadDim)
    Tensor gK = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.k_ptr) + row_offset_k),
                            Shape<Int<kBlockN>, Int<kHeadDim>>{},
                            make_stride(params.k_row_stride, _1{}));
    Tensor gV = make_tensor(make_gmem_ptr(reinterpret_cast<Element *>(params.v_ptr) + row_offset_v),
                            Shape<Int<kBlockN>, Int<kHeadDim>>{},
                            make_stride(params.v_row_stride, _1{}));

    Tensor sQ = make_tensor(make_smem_ptr(reinterpret_cast<Element *>(smem_)),
                            typename Kernel_traits::SmemLayoutQ{});
    Tensor sK = make_tensor(sQ.data() + size(sQ), typename Kernel_traits::SmemLayoutKV{});
    Tensor sV = make_tensor(sK.data() + size(sK), typename Kernel_traits::SmemLayoutKV{});
    Tensor sVt = make_tensor(sV.data(), typename Kernel_traits::SmemLayoutVtransposed{});
    Tensor sVtNoSwizzle = make_tensor(sV.data().get(), typename Kernel_traits::SmemLayoutVtransposedNoSwizzle{});

    typename Kernel_traits::GmemTiledCopyQKV gmem_tiled_copy_Q;
    auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(tidx);
    typename Kernel_traits::GmemTiledCopyQKVPaged gmem_tiled_copy_KV;
    auto gmem_thr_copy_KV = gmem_tiled_copy_KV.get_thread_slice(tidx);

    Tensor tQgQ = gmem_thr_copy_Q.partition_S(gQ);
    Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);

    Tensor tKgK_ = gmem_thr_copy_KV.partition_S(gK);  // (KCPY, KCPY_N, KCPY_K)
    Tensor tKsK_ = gmem_thr_copy_KV.partition_D(sK);
    Tensor tVgV_ = gmem_thr_copy_KV.partition_S(gV);  // (VCPY, VCPY_N, VCPY_K)
    Tensor tVsV_ = gmem_thr_copy_KV.partition_D(sV);

    Tensor tKgK = make_tensor(tKgK_.data(), reshape_thread_tile(tKgK_.layout()));
    Tensor tKsK = make_tensor(tKsK_.data(), reshape_thread_tile(tKsK_.layout()));
    Tensor tVgV = make_tensor(tVgV_.data(), reshape_thread_tile(tVgV_.layout()));
    Tensor tVsV = make_tensor(tVsV_.data(), reshape_thread_tile(tVsV_.layout()));

    // Block-0 positions of this thread's K/V slices (non-paged path only).
    const auto tKgK_base = tKgK.data();
    const auto tVgV_base = tVgV.data();
    // Point this thread's K (resp. V) slice at key block nb. Always pass the partial-block clamp:
    // it is a no-op for full blocks and keeps the last (partial) block from indexing block_table
    // past the sequence's pages.
    auto set_k_block = [&](const int nb) {
        if (block_table == nullptr) {
            tKgK.data() = tKgK_base + index_t(nb) * kBlockN * params.k_row_stride;
        } else {
            tKgK.data() = gK.data() + FLASH_NAMESPACE::resolve_thread_kv_page_slice_offset<Kernel_traits>(tidx, nb, params.page_block_size,
                block_table, params.k_batch_stride, params.k_row_stride, std::optional<int>(binfo.actual_seqlen_k - nb * kBlockN));
        }
    };
    auto set_v_block = [&](const int nb) {
        if (block_table == nullptr) {
            tVgV.data() = tVgV_base + index_t(nb) * kBlockN * params.v_row_stride;
        } else {
            tVgV.data() = gV.data() + FLASH_NAMESPACE::resolve_thread_kv_page_slice_offset<Kernel_traits>(tidx, nb, params.page_block_size,
                block_table, params.v_batch_stride, params.v_row_stride, std::optional<int>(binfo.actual_seqlen_k - nb * kBlockN));
        }
    };

    typename Kernel_traits::TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(tidx);
    Tensor tSrQ  = thr_mma.partition_fragment_A(sQ);                           // (MMA,MMA_M,MMA_K)
    Tensor tSrK  = thr_mma.partition_fragment_B(sK);                           // (MMA,MMA_N,MMA_K)
    Tensor tOrVt  = thr_mma.partition_fragment_B(sVtNoSwizzle);                // (MMA, MMA_K,MMA_N)

    Tensor acc_o = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});  // MMA, MMA_M, MMA_K

    //
    // Copy Atom retiling
    //

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);

    auto smem_tiled_copy_K = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtom{}, tiled_mma);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    Tensor tSsK = smem_thr_copy_K.partition_S(sK);

    auto smem_tiled_copy_V = make_tiled_copy_B(typename Kernel_traits::SmemCopyAtomTransposed{}, tiled_mma);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);

    // PREDICATES
    //

    // Construct identity layout for sQ and sK
    Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    Tensor cKV = make_identity_tensor(make_shape(size<0>(sK), size<1>(sK)));    // (BLK_N,BLK_K) -> (blk_n,blk_k)

    // Repeat the partitioning with identity layouts
    Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    Tensor tKVcKV_ = gmem_thr_copy_KV.partition_S(cKV);   // (BCPY,BCPY_N,BCPY_K) -> (blk_n,blk_k)
    Tensor tKVcKV = make_tensor(tKVcKV_.data(), reshape_thread_tile(tKVcKV_.layout()));

    // Allocate predicate tensors for k
    Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
    Tensor tKVpKV = make_tensor<bool>(make_shape(size<2>(tKsK)));

    // Set predicates for k bounds
    if (!Is_even_K) {
        #pragma unroll
        for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(0, 0, k)) < params.d; }
        #pragma unroll
        for (int k = 0; k < size(tKVpKV); ++k) { tKVpKV(k) = get<1>(tKVcKV(0, 0, k)) < params.d; }
    }

    // Prologue

    // Read Q from gmem to smem.
    // We don't need to clear the sQ smem tiles since we'll only write out the valid outputs
    FLASH_NAMESPACE::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_Q, tQgQ, tQsQ, tQcQ, tQpQ,
                                                 binfo.actual_seqlen_q - m_block * kBlockM);

    // Block order: ascending visits n_block_min first, descending (vanilla order) n_block_max - 1 first.
    constexpr int step = Ascending ? 1 : -1;
    const int n_blocks = n_block_max - n_block_min;
    int n_block = Ascending ? n_block_min : n_block_max - 1;
    set_k_block(n_block);
    // We don't need to clear the sK smem tiles since we'll mask out the scores anyway.
    FLASH_NAMESPACE::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_KV, tKgK, tKsK, tKVcKV, tKVpKV,
                                                 binfo.actual_seqlen_k - n_block * kBlockN);
    cute::cp_async_fence();

    clear(acc_o);

    FLASH_NAMESPACE::Softmax<2 * size<1>(acc_o)> softmax;

    FLASH_NAMESPACE::Mask<Is_causal, /*Is_local=*/false, /*Has_alibi=*/false> mask(binfo.actual_seqlen_k, binfo.actual_seqlen_q, params.window_size_left, params.window_size_right, 0.f);

    // The vanilla kernel masks the top n_masking_steps blocks (the ones that can be cut by
    // seqlen_k and/or the causal diagonal); the block set is the same in either order.
    constexpr int n_masking_steps = !Is_causal
        ? 1
        : ((Is_even_MN && Is_causal) ? cute::ceil_div(kBlockM, kBlockN) : cute::ceil_div(kBlockM, kBlockN) + 1);
    const int first_masked_block = n_block_max - n_masking_steps;
    const int row_idx_offset = m_block * kBlockM + (tidx / 32) * 16 + (tidx % 32) / 4;

    // Candidate-row bookkeeping: the two rows this thread owns, mapped to (head, token) of the
    // ORIGINAL query layout, flattened as tok * scores_num_heads + head. -1 marks padded rows.
    //   varlen prefill:   head = bidh, tok = cu_seqlens_q[bidb] + row
    //   ngroups-swapped:  rows are the GQA group index g, bidh is the kv head:
    //                     head = bidh * ngroups + g, tok = bidb (one query token per sequence)
    const bool do_extract = params.scores_enable_ptr == nullptr || *params.scores_enable_ptr != 0;
    int cnt_idx[2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int q_row = row_idx_offset + mi * 8;   // row within this sequence's query rows
        int head, tok;
        if (params.seqlenq_ngroups_swapped) {
            head = bidh * params.seqlen_q + q_row;
            tok = bidb;
        } else {
            head = bidh;
            tok = (binfo.sum_s_q == -1 ? bidb * params.seqlen_q : binfo.sum_s_q) + q_row;
        }
        cnt_idx[mi] = q_row < binfo.actual_seqlen_q ? tok * params.scores_num_heads + head : -1;
    }

    for (int it = 0; it < n_blocks; ++it, n_block += step) {
        Tensor acc_s = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});  // (MMA=4, MMA_M, MMA_N)
        clear(acc_s);
        FLASH_NAMESPACE::cp_async_wait<0>();
        __syncthreads();   // K[n_block] landed; every warp finished the previous PV gemm, so sV is free

        // Load V[n_block]. Clear the smem rows beyond seqlen_k: 0 * garbage could be NaN.
        set_v_block(n_block);
        FLASH_NAMESPACE::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/true>(
            gmem_tiled_copy_KV, tVgV, tVsV, tKVcKV, tKVpKV, binfo.actual_seqlen_k - n_block * kBlockN
        );
        cute::cp_async_fence();

        FLASH_NAMESPACE::gemm(
            acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma, smem_tiled_copy_Q, smem_tiled_copy_K,
            smem_thr_copy_Q, smem_thr_copy_K
        );

        if (n_block >= first_masked_block) {
            mask.template apply_mask<Is_causal, Is_even_MN>(acc_s, n_block * kBlockN, row_idx_offset, kNWarps * 16);
        }

        FLASH_NAMESPACE::cp_async_wait<0>();
        __syncthreads();   // V[n_block] landed; every warp finished reading sK, so sK is free

        if (it + 1 < n_blocks) {
            // Prefetch the next block in iteration order
            set_k_block(n_block + step);
            FLASH_NAMESPACE::copy<Is_even_MN, Is_even_K>(gmem_tiled_copy_KV, tKgK, tKsK, tKVcKV, tKVpKV,
                                                         binfo.actual_seqlen_k - (n_block + step) * kBlockN);
            // This cp_async_fence needs to be in the if block, otherwise the synchronization
            // isn't right and we get race conditions.
            cute::cp_async_fence();
        }

        // Check_inf on every block: a row may be fully masked in its first processed block(s)
        // (seqlen_k < seqlen_q, a late split, or the diagonal block first in descending order);
        // the cost is one select per row, and it is a no-op whenever the row max is finite, so
        // descending order stays bitwise identical to the vanilla kernel.
        it == 0
            ? softmax.template softmax_rescale_o</*Is_first=*/true,  /*Check_inf=*/true>(acc_s, acc_o, params.scale_softmax_log2)
            : softmax.template softmax_rescale_o</*Is_first=*/false, /*Check_inf=*/true>(acc_s, acc_o, params.scale_softmax_log2);

        if (do_extract) {
            xmix_extract_candidates<kBlockN>(params, acc_s, softmax, n_block, cnt_idx[0], cnt_idx[1]);
        }

        // Convert acc_s from fp32 to fp16/bf16
        Tensor rP = FLASH_NAMESPACE::convert_type<Element>(acc_s);
        // Reshape rP from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
        // if using m16n8k16 or (4, MMA_M, MMA_N) if using m16n8k8.
        Tensor tOrP = make_tensor(rP.data(), FLASH_NAMESPACE::convert_layout_acc_Aregs<typename Kernel_traits::TiledMma>(rP.layout()));

        FLASH_NAMESPACE::gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
    }

    // Epilogue (identical to the vanilla kernel)

    Tensor lse = softmax.template normalize_softmax_lse</*Is_dropout=*/false, Split>(acc_o, params.scale_softmax);

    Tensor sOaccum = make_tensor(make_smem_ptr(reinterpret_cast<ElementO *>(smem_)), typename Kernel_traits::SmemLayoutO{}); // (SMEM_M,SMEM_N)
    // Partition sO to match the accumulator partitioning
    using SmemTiledCopyO = std::conditional_t<
        !Split,
        typename Kernel_traits::SmemCopyAtomO,
        typename Kernel_traits::SmemCopyAtomOaccum
    >;
    auto smem_tiled_copy_Oaccum = make_tiled_copy_C(SmemTiledCopyO{}, tiled_mma);
    auto smem_thr_copy_Oaccum = smem_tiled_copy_Oaccum.get_thread_slice(tidx);
    Tensor rO = FLASH_NAMESPACE::convert_type<ElementO>(acc_o);
    Tensor taccOrOaccum = smem_thr_copy_Oaccum.retile_S(rO);        // ((Atom,AtomNum), MMA_M, MMA_N)
    Tensor taccOsOaccum = smem_thr_copy_Oaccum.partition_D(sOaccum);     // ((Atom,AtomNum),PIPE_M,PIPE_N)

    // sOaccum is larger than sQ, so we need to syncthreads here
    // TODO: allocate enough smem for sOaccum
    if constexpr (Split) { __syncthreads(); }

    cute::copy(smem_tiled_copy_Oaccum, taccOrOaccum, taccOsOaccum);

    const index_t row_offset_o = binfo.q_offset(params.o_batch_stride, params.o_row_stride, bidb)
        + m_block * kBlockM * params.o_row_stride + bidh * params.o_head_stride;
    const index_t row_offset_oaccum = (((n_split_idx * params.b + bidb) * params.h + bidh) * params.seqlen_q
                                         + m_block * kBlockM) * params.d_rounded;
    const index_t row_offset_lseaccum = (Split || !params.unpadded_lse ?
            ((n_split_idx * params.b + bidb) * params.h + bidh) * params.seqlen_q : bidh * params.total_q + binfo.q_offset(params.seqlen_q, 1, bidb)
        ) + m_block * kBlockM;

    Tensor gOaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementO *>(Split ? params.oaccum_ptr : params.o_ptr) + (Split ? row_offset_oaccum : row_offset_o)),
                                 Shape<Int<kBlockM>, Int<kHeadDim>>{},
                                 make_stride(Split ? kHeadDim : params.o_row_stride, _1{}));
    Tensor gLSEaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum *>(Split ? params.softmax_lseaccum_ptr : params.softmax_lse_ptr) + row_offset_lseaccum),
                                   Shape<Int<kBlockM>>{}, Stride<_1>{});

    GmemTiledCopyO gmem_tiled_copy_Oaccum;
    auto gmem_thr_copy_Oaccum = gmem_tiled_copy_Oaccum.get_thread_slice(tidx);
    Tensor tOsOaccum = gmem_thr_copy_Oaccum.partition_S(sOaccum);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
    Tensor tOgOaccum = gmem_thr_copy_Oaccum.partition_D(gOaccum);

    __syncthreads();

    Tensor tOrOaccum = make_tensor<ElementO>(shape(tOgOaccum));
    cute::copy(gmem_tiled_copy_Oaccum, tOsOaccum, tOrOaccum);

    Tensor caccO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    Tensor taccOcO = thr_mma.partition_C(caccO);                           // (MMA,MMA_M,MMA_K)
    static_assert(decltype(size<0>(taccOcO))::value == 4);
    // Convert to ((2, 2), MMA_M, MMA_K) then take only the row indices.
    Tensor taccOcO_row = logical_divide(taccOcO, Shape<_2>{})(make_coord(0, _), _, 0);
    CUTE_STATIC_ASSERT_V(size(lse) == size(taccOcO_row));                     // MMA_M
    if (get<1>(taccOcO_row(0)) == 0) {
        #pragma unroll
        for (int mi = 0; mi < size(lse); ++mi) {
            const int row = get<0>(taccOcO_row(mi));
            if (row < binfo.actual_seqlen_q - m_block * kBlockM) { gLSEaccum(row) = lse(mi); }
        }
    }

    // Construct identity layout for sO
    Tensor cO = make_identity_tensor(make_shape(size<0>(sOaccum), size<1>(sOaccum)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
    // Repeat the partitioning with identity layouts
    Tensor tOcO = gmem_thr_copy_Oaccum.partition_D(cO);                           // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
    Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOgOaccum)));
    if (!Is_even_K) {
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(0, 0, k)) < params.d; }
    }
    // Clear_OOB_K must be false since we don't want to write zeros to gmem
    FLASH_NAMESPACE::copy<Is_even_MN, Is_even_K, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
        gmem_tiled_copy_Oaccum, tOrOaccum, tOgOaccum, tOcO, tOpO, binfo.actual_seqlen_q - m_block * kBlockM
    );
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Kernel_traits, bool Is_causal, bool Is_even_MN, bool Is_even_K, bool Split, bool Ascending, typename Params>
inline __device__ void compute_attn_splitkv_extract(const Params &params) {
    const int m_block = blockIdx.x;
    // The block index for the batch.
    const int bidb = Split ? blockIdx.z / params.h : blockIdx.y;
    // The block index for the head.
    const int bidh = Split ? blockIdx.z - bidb * params.h : blockIdx.z;
    const int n_split_idx = Split ? blockIdx.y : 0;
    const int num_n_splits = Split ? gridDim.y : 1;
    FLASH_NAMESPACE::compute_attn_1rowblock_splitkv_extract<Kernel_traits, Is_causal, Is_even_MN, Is_even_K, Split, Ascending>(params, bidb, bidh, m_block, n_split_idx, num_n_splits);
}

}  // namespace FLASH_NAMESPACE
