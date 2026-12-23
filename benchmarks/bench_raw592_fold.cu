// Opus Ultra v4 Microbenchmark:
// 1. Raw-592 (bank-conflict-free!) hoisted cp.async.ca Q81Block staging on IQ3_S & IQ2_S & IQ2_XS
// 2. Integer scale fold on IQ2_S & IQ2_XS
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include "nc_iq_tables.hpp"
#include "glimmer_tc16.cuh"

namespace strata::nemochonk::iq {
extern const uint64_t* const g_host_iq1s_grid=nullptr;
extern const uint64_t* const g_host_iq2xxs_grid=nullptr;
extern const uint64_t* const g_host_iq2xs_grid=nullptr;
extern const uint64_t* const g_host_iq2s_grid=nullptr;
extern const uint32_t* const g_host_iq3xxs_grid=nullptr;
extern const uint32_t* const g_host_iq3s_grid=nullptr;
extern const int8_t* const g_host_kvalues_iq4nl=nullptr;
extern const int8_t* const g_host_kvalues_mxfp4x2=nullptr;
extern const unsigned char* const g_host_ksigns_iq2xs=nullptr;
extern const unsigned char* const g_host_kmask_iq2xs=nullptr;
}
namespace strata::glimmer {
bool glimmer_gemv_q8_1(int,const void*,const void*,float*,int,int,int,cudaStream_t){return false;}
}

using namespace strata::glimmer;
using namespace strata::glimmer::tc16;
using namespace strata::glimmer::tc16::wide;

#define CK(x) do { auto e=(x); if(e!=cudaSuccess){ printf("CUDA ERR %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

// Hoisted Raw-592 cp.async.ca on IQ3_S (zero bank conflicts: 592 B = 148 words = 20 mod 32!)
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq3s_raw592(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 110;
    constexpr int PAIR_BYTES = 220;
    constexpr int SEGS = 15;
    constexpr int STRIDE = 240;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const uint8_t* const xraw_tile = reinterpret_cast<const uint8_t*>(xq + static_cast<size_t>(t_base) * nb32);
    const size_t xrow_bytes = static_cast<size_t>(nb32) * 36u;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[512];
    __shared__ union {
        struct {
            alignas(16) uint8_t raw[BN][592]; // 148 words = 20 mod 32 -> 8 distinct bank offsets!
        } act;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(u) <= 49152u, "SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    stage_u32_grid<512>(s_grid, strata::nemochonk::iq::c_iq3s_grid, tid);
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint32_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint32_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint32_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    // Zero persistent loop registers! For idx < 576, (idx * 1821) >> 16 == idx / 36 EXACTLY for all 0 <= idx < 576!
    constexpr int N_IT = (BN * 36 + 255) / 256;
    auto stage_hoisted = [&](int pair) {
        const size_t poff = static_cast<size_t>(pair) * 576u;
#pragma unroll
        for (int k = 0; k < N_IT; ++k) {
            const int idx = tid + k * 256;
            if (idx < BN * 36) {
                const int tk = (idx * 1821) >> 16;
                const int seg = idx - tk * 36;
                const bool ok = (tk < T_cur);
                const unsigned sd = static_cast<unsigned>(__cvta_generic_to_shared(&u.act.raw[tk][seg * 16]));
                const uint8_t* gs = xraw_tile + static_cast<size_t>(ok ? tk : 0) * xrow_bytes + poff + seg * 16;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                             :: "r"(sd), "l"(gs), "r"(ok ? 16 : 0) : "memory");
            }
        }
    };

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    stage_hoisted(0);
    tc16_cp_async_commit();
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp;

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            const int blk_off = b_act * 36;
            uint32_t b0_h[NTILES], b1_h[NTILES];
            float dx0_h[NTILES], dx1_h[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(&u.act.raw[tg][blk_off + 4 + tig * 8]);
                b0_h[nt] = qp[0];
                b1_h[nt] = qp[1];
                const int t0 = nt * 8 + 2 * tig;
                dx0_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.act.raw[t0][blk_off]));
                dx1_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.act.raw[t0 + 1][blk_off]));
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const uint32_t off0 = ((row_off0[rm] + p_mod) & 15u);
                const uint32_t off1 = ((row_off1[rm] + p_mod) & 15u);
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                const float d0_all = smem_f16_a2(blk0);
                const float d1_all = smem_f16_a2(blk1);
                const uint32_t sc0 = (blk0[106 + (b >> 1)] >> ((b & 1) << 2)) & 15u;
                const uint32_t sc1 = (blk1[106 + (b >> 1)] >> ((b & 1) << 2)) & 15u;
                const float dw0 = d0_all * tc16_odd_scale_f32<0>(sc0);
                const float dw1 = d1_all * tc16_odd_scale_f32<0>(sc1);
                const uint32_t qh0 = (blk0[66 + b] >> (2 * tig)) & 3u;
                const uint32_t qh1 = (blk1[66 + b] >> (2 * tig)) & 3u;
                const uint32_t sg0 = blk0[74 + 4 * b + tig];
                const uint32_t sg1 = blk1[74 + 4 * b + tig];
                const uint32_t i0 = smem_u16_a2(blk0 + 2 + 8 * b + 2 * tig);
                const uint32_t i1 = smem_u16_a2(blk1 + 2 + 8 * b + 2 * tig);
                const uint32_t a0 = apply_sign_nib4_odd(s_grid[(i0 & 255u) | ((qh0 & 1u) << 8)], sg0);
                const uint32_t a2 = apply_sign_nib4_odd(s_grid[(i0 >> 8) | ((qh0 & 2u) << 7)], sg0 >> 4);
                const uint32_t a1 = apply_sign_nib4_odd(s_grid[(i1 & 255u) | ((qh1 & 1u) << 8)], sg1);
                const uint32_t a3 = apply_sign_nib4_odd(s_grid[(i1 >> 8) | ((qh1 & 2u) << 7)], sg1 >> 4);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {TC16_F32_BIAS, TC16_F32_BIAS, TC16_F32_BIAS, TC16_F32_BIAS};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0_h[nt], b1_h[nt]);
                    acc[rm][nt][0] = fmaf(dw0 * dx0_h[nt], tc16_biased_to_f32(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1_h[nt], tc16_biased_to_f32(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0_h[nt], tc16_biased_to_f32(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1_h[nt], tc16_biased_to_f32(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (p + 1 < pairs) {
            __syncthreads();
            stage_hoisted(p + 1);
            tc16_cp_async_commit();
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#endif
}

// IQ2_S with BOTH Raw-592 cp.async.ca AND Integer Scale Fold!
template <int RM, int NTILES, bool USE_RAW592, bool USE_FOLD>
__global__ void __launch_bounds__(256) k_tc16_iq2s_test(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 82;
    constexpr int PAIR_BYTES = 164;
    constexpr int SEGS = 12;
    constexpr int STRIDE = 192;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int pairs = n_in >> 9, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(pairs) * PAIR_BYTES;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + static_cast<size_t>(n_out) * rbytes;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    const uint8_t* const xraw_tile = reinterpret_cast<const uint8_t*>(xq_tile);
    const size_t xrow_bytes = static_cast<size_t>(nb32) * 36u;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][BM][STRIDE];
    __shared__ alignas(16) uint32_t s_grid[2][1024];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN][528];
            alignas(16) __half dx[16][BN];
        } act;
        struct {
            alignas(16) uint8_t raw[BN][592];
        } ract;
        float red[8][BN][17];
    } u;
    static_assert(sizeof(sw) + sizeof(s_grid) + sizeof(u) <= 49152u, "SMEM <= 48 KiB");

    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= n_out) return;

    const int w_row0 = tid >> 4, w_seg = tid & 15;
    for (int i = tid; i < 1024; i += 256) {
        const uint64_t g64 = strata::nemochonk::iq::c_iq2s_grid[i];
        s_grid[0][i] = static_cast<uint32_t>(g64);
        s_grid[1][i] = static_cast<uint32_t>(g64 >> 32);
    }
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= n_out);
    uint32_t row_off0[RM], row_off1[RM];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
        row_off0[rm] = (r0 < n_out) ? static_cast<uint32_t>((w_lo + static_cast<size_t>(r0) * rbytes) & 15u) : 0u;
        row_off1[rm] = (r1 < n_out) ? static_cast<uint32_t>((w_lo + static_cast<size_t>(r1) * rbytes) & 15u) : 0u;
    }

    constexpr int N_IT = (BN * 36 + 255) / 256;
    auto stage_act = [&](int pair) {
        if constexpr (USE_RAW592) {
            const size_t poff = static_cast<size_t>(pair) * 576u;
#pragma unroll
            for (int k = 0; k < N_IT; ++k) {
                const int idx = tid + k * 256;
                if (idx < BN * 36) {
                    const int tk = (idx * 1821) >> 16;
                    const int seg = idx - tk * 36;
                    const bool ok = (tk < T_cur);
                    const unsigned sd = static_cast<unsigned>(__cvta_generic_to_shared(&u.ract.raw[tk][seg * 16]));
                    const uint8_t* gs = xraw_tile + static_cast<size_t>(ok ? tk : 0) * xrow_bytes + poff + seg * 16;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(sd), "l"(gs), "r"(ok ? 16 : 0) : "memory");
                }
            }
            tc16_cp_async_commit();
        } else {
            stage_act_k512<BN, 0>(xq_tile, pair, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
    };

    cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    stage_act(0);
    tc16_cp_async_wait<0>();
    if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[0], w_lo, w_hi, rbytes, m0, n_out, 0, w_row0, w_seg);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp;
    const int half = tig >> 1;

    for (int p = 0; p < pairs; ++p) {
        const int slot = p & 1, next_slot = slot ^ 1;
        if (p + 1 < pairs) {
            cp_async_slab_wide<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
        }
        const uint32_t p_mod = static_cast<uint32_t>((p * (PAIR_BYTES & 15)) & 15);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int b_act = hf * 8 + b;
            const int blk_off = b_act * 36;
            uint32_t b0_lo[NTILES], b0_hi[NTILES];
            float dx0_h[NTILES], dx1_h[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const int t0 = nt * 8 + 2 * tig;
                if constexpr (USE_RAW592) {
                    b0_lo[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][blk_off + 4 + tig * 4]);
                    b0_hi[nt] = *reinterpret_cast<const uint32_t*>(&u.ract.raw[tg][blk_off + 4 + 16 + tig * 4]);
                    dx0_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0][blk_off]));
                    dx1_h[nt] = __half2float(*reinterpret_cast<const __half*>(&u.ract.raw[t0 + 1][blk_off]));
                } else {
                    b0_lo[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][b_act * 32 + tig * 4]);
                    b0_hi[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[tg][b_act * 32 + 16 + tig * 4]);
                    const half2 hdx = *reinterpret_cast<const half2*>(&u.act.dx[b_act][t0]);
                    dx0_h[nt] = __low2float(hdx);
                    dx1_h[nt] = __high2float(hdx);
                }
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const uint32_t off0 = ((row_off0[rm] + p_mod) & 15u);
                const uint32_t off1 = ((row_off1[rm] + p_mod) & 15u);
                const uint8_t* blk0 = sw[slot][rm * 16 + g] + off0 + hf * CHUNK_BYTES;
                const uint8_t* blk1 = sw[slot][rm * 16 + g + 8] + off1 + hf * CHUNK_BYTES;
                const float d0_all = smem_f16_a2(blk0);
                const float d1_all = smem_f16_a2(blk1);
                const uint32_t sc0 = blk0[74 + b];
                const uint32_t sc1 = blk1[74 + b];
                const uint32_t qh0 = blk0[66 + b];
                const uint32_t qh1 = blk1[66 + b];
                const uint32_t sg0 = blk0[34 + 4 * b + (tig >> 1) * 2 + (tig & 1)];
                const uint32_t sg1 = blk1[34 + 4 * b + (tig >> 1) * 2 + (tig & 1)];
                // Wait: IQ2_S layout: qs[0..31] at +2, signs[0..31] at +34, qh[0..7] at +66, scales[0..7] at +74
                // Matches glimmer_tc16_wide.cuh:990-1035
                const uint32_t qs0_lo = blk0[2 + 4 * b + (tig >> 1)];
                const uint32_t qs1_lo = blk1[2 + 4 * b + (tig >> 1)];
                const uint32_t qs0_hi = blk0[2 + 4 * b + 2 + (tig >> 1)];
                const uint32_t qs1_hi = blk1[2 + 4 * b + 2 + (tig >> 1)];
                const uint32_t idx0_lo = qs0_lo | ((qh0 << (8 - 2 * (tig >> 1))) & 0x300u);
                const uint32_t idx1_lo = qs1_lo | ((qh1 << (8 - 2 * (tig >> 1))) & 0x300u);
                const uint32_t idx0_hi = qs0_hi | ((qh0 << (4 - 2 * (tig >> 1))) & 0x300u);
                const uint32_t idx1_hi = qs1_hi | ((qh1 << (4 - 2 * (tig >> 1))) & 0x300u);
                const uint32_t sg0_lo = blk0[34 + 4 * b + (tig >> 1)] >> ((tig & 1) * 4);
                const uint32_t sg1_lo = blk1[34 + 4 * b + (tig >> 1)] >> ((tig & 1) * 4);
                const uint32_t sg0_hi = blk0[34 + 4 * b + 2 + (tig >> 1)] >> ((tig & 1) * 4);
                const uint32_t sg1_hi = blk1[34 + 4 * b + 2 + (tig >> 1)] >> ((tig & 1) * 4);
                const uint32_t a0_lo = apply_sign_nib4_odd(s_grid[tig & 1][idx0_lo], sg0_lo);
                const uint32_t a1_lo = apply_sign_nib4_odd(s_grid[tig & 1][idx1_lo], sg1_lo);
                const uint32_t a0_hi = apply_sign_nib4_odd(s_grid[tig & 1][idx0_hi], sg0_hi);
                const uint32_t a1_hi = apply_sign_nib4_odd(s_grid[tig & 1][idx1_hi], sg1_hi);
                const int s0_0 = static_cast<int>(2u * (sc0 & 15u) + 1u);
                const int s0_1 = static_cast<int>(2u * (sc0 >> 4) + 1u);
                const int s1_0 = static_cast<int>(2u * (sc1 & 15u) + 1u);
                const int s1_1 = static_cast<int>(2u * (sc1 >> 4) + 1u);
                const float d0_s = d0_all * 0.125f;
                const float d1_s = d1_all * 0.125f;
                (void)sg0; (void)sg1; (void)half;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    if constexpr (USE_FOLD) {
                        int32_t dlo[4] = {}, dhi[4] = {};
                        mma_s8_m16n8k16(dlo, a0_lo, a1_lo, b0_lo[nt]);
                        mma_s8_m16n8k16(dhi, a0_hi, a1_hi, b0_hi[nt]);
                        const int32_t t0 = dlo[0] * s0_0 + dhi[0] * s0_1 + TC16_F32_BIAS;
                        const int32_t t1 = dlo[1] * s0_0 + dhi[1] * s0_1 + TC16_F32_BIAS;
                        const int32_t t2 = dlo[2] * s1_0 + dhi[2] * s1_1 + TC16_F32_BIAS;
                        const int32_t t3 = dlo[3] * s1_0 + dhi[3] * s1_1 + TC16_F32_BIAS;
                        acc[rm][nt][0] = fmaf(d0_s * dx0_h[nt], tc16_biased_to_f32(t0), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(d0_s * dx1_h[nt], tc16_biased_to_f32(t1), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(d1_s * dx0_h[nt], tc16_biased_to_f32(t2), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(d1_s * dx1_h[nt], tc16_biased_to_f32(t3), acc[rm][nt][3]);
                    } else {
                        int32_t dlo[4] = {TC16_F32_BIAS, TC16_F32_BIAS, TC16_F32_BIAS, TC16_F32_BIAS};
                        int32_t dhi[4] = {TC16_F32_BIAS, TC16_F32_BIAS, TC16_F32_BIAS, TC16_F32_BIAS};
                        mma_s8_m16n8k16(dlo, a0_lo, a1_lo, b0_lo[nt]);
                        mma_s8_m16n8k16(dhi, a0_hi, a1_hi, b0_hi[nt]);
                        const float f00 = d0_s * static_cast<float>(s0_0), f01 = d0_s * static_cast<float>(s0_1);
                        const float f10 = d1_s * static_cast<float>(s1_0), f11 = d1_s * static_cast<float>(s1_1);
                        acc[rm][nt][0] = fmaf(f00 * dx0_h[nt], tc16_biased_to_f32(dlo[0]), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(f00 * dx1_h[nt], tc16_biased_to_f32(dlo[1]), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(f10 * dx0_h[nt], tc16_biased_to_f32(dlo[2]), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(f10 * dx1_h[nt], tc16_biased_to_f32(dlo[3]), acc[rm][nt][3]);
                        acc[rm][nt][0] = fmaf(f01 * dx0_h[nt], tc16_biased_to_f32(dhi[0]), acc[rm][nt][0]);
                        acc[rm][nt][1] = fmaf(f01 * dx1_h[nt], tc16_biased_to_f32(dhi[1]), acc[rm][nt][1]);
                        acc[rm][nt][2] = fmaf(f11 * dx0_h[nt], tc16_biased_to_f32(dhi[2]), acc[rm][nt][2]);
                        acc[rm][nt][3] = fmaf(f11 * dx1_h[nt], tc16_biased_to_f32(dhi[3]), acc[rm][nt][3]);
                    }
                }
            }
        }
        if (p + 1 < pairs) {
            __syncthreads();
            stage_act(p + 1);
            tc16_cp_async_wait<0>();
            if (tile_has_edge) fixup_slab_edge<RM, PAIR_BYTES, SEGS, STRIDE>(sw[next_slot], w_lo, w_hi, rbytes, m0, n_out, p + 1, w_row0, w_seg);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#endif
}

int main() {
    const size_t RING = 130u << 20;
    std::mt19937_64 rng(42);
    auto make_buf = [&](size_t sb) {
        size_t n = (RING / sb / 16) * 16 * sb;
        std::vector<uint8_t> h(n + 16);
        for (size_t i = 0; i < n; i += 8) { uint64_t r = rng(); memcpy(&h[i], &r, 8); }
        for (size_t i = 0; i < n; i += sb) { uint16_t d = 0x1000 + (rng() & 0x3ff); memcpy(&h[i], &d, 2); }
        uint8_t* d = nullptr; CK(cudaMalloc(&d, n)); CK(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice));
        return std::pair<uint8_t*, size_t>(d, n);
    };
    auto [dw3, n3] = make_buf(110);
    auto [dw2, n2] = make_buf(82);

    const int KM = 19968;
    std::vector<Q81Block> hx(size_t(32) * (KM / 32));
    for (auto& blk : hx) {
        uint16_t d = 0x2000 + (rng() & 0x7ff), z = 0;
        memcpy(&blk.ds, &d, 2); memcpy((char*)&blk.ds + 2, &z, 2);
        for (int j = 0; j < 32; ++j) blk.qs[j] = (int8_t)((int)(rng() % 255) - 127);
    }
    Q81Block* dx = nullptr; float *dy0 = nullptr, *dy1 = nullptr;
    CK(cudaMalloc(&dx, hx.size() * sizeof(Q81Block)));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81Block), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dy0, size_t(32) * 32768 * 4));
    CK(cudaMalloc(&dy1, size_t(32) * 32768 * 4));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    auto bench = [&](auto&& fn) {
        for (int i = 0; i < 15; ++i) fn(); CK(cudaStreamSynchronize(s));
        std::vector<float> us;
        for (int r = 0; r < 7; ++r) {
            CK(cudaEventRecord(e0, s)); for (int i = 0; i < 40; ++i) fn(); CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1)); float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            us.push_back((ms / 40.0f) * 1000.0f);
        }
        std::sort(us.begin(), us.end()); return us[3];
    };

    struct Shape { const char* name; int K, N; };
    Shape shapes[] = {{"ffn_gu", 6656, 19968}, {"ffn_dn", 19968, 6656}, {"qkvg", 6656, 4096}};

    printf("=== 1. IQ3_S T=16: stock vs raw592_hoisted ===\n");
    for (auto sh : shapes) {
        size_t mb = size_t(sh.K / 256) * 110 * sh.N, cur = 0;
        auto nw = [&]() { size_t al = 110*16, off = (cur+al-1)/al*al; if (off+mb > n3) off = 0; cur = off+mb; return dw3+off; };
        dim3 g((sh.N + 31) / 32, 1);
        float u0 = bench([&]() { k_tc16_iq3_wide<21, 2, 2, false><<<g, 256, 0, s>>>(nw(), dx, dy0, sh.K, sh.N, 16, 1, 0); });
        float u1 = bench([&]() { k_tc16_iq3s_raw592<2, 2><<<g, 256, 0, s>>>(nw(), dx, dy1, sh.K, sh.N, 16); });
        k_tc16_iq3_wide<21, 2, 2, false><<<g, 256, 0, s>>>(dw3, dx, dy0, sh.K, sh.N, 16, 1, 0);
        k_tc16_iq3s_raw592<2, 2><<<g, 256, 0, s>>>(dw3, dx, dy1, sh.K, sh.N, 16);
        CK(cudaStreamSynchronize(s));
        size_t ny = 16u * sh.N; std::vector<float> a(ny), b(ny);
        CK(cudaMemcpy(a.data(), dy0, ny*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), dy1, ny*4, cudaMemcpyDeviceToHost));
        double mx = 0, rf = 0; for (size_t i = 0; i < ny; ++i) { mx = std::max(mx, (double)fabs(a[i]-b[i])); rf = std::max(rf, (double)fabs(a[i])); }
        printf("  IQ3_S %-6s | stock=%6.1fus (%5.1f GB/s) | raw592=%6.1fus (%5.1f GB/s) | delta=%+5.1f%% | err=%.1e\n",
               sh.name, u0, mb/u0/1e3, u1, mb/u1/1e3, (u0-u1)/u0*100.0, mx/(rf+1e-30));
    }

    printf("\n=== 2. IQ2_S T=16: stock vs raw592 vs fold vs raw592+fold ===\n");
    for (auto sh : shapes) {
        size_t mb = size_t(sh.K / 256) * 82 * sh.N, cur = 0;
        auto nw = [&]() { size_t al = 82*16, off = (cur+al-1)/al*al; if (off+mb > n2) off = 0; cur = off+mb; return dw2+off; };
        dim3 g((sh.N + 31) / 32, 1);
        float us = bench([&]() { k_tc16_iq2s_wide<2, 2, false><<<g, 256, 0, s>>>(nw(), dx, dy0, sh.K, sh.N, 16, 1, 0); });
        float ur = bench([&]() { k_tc16_iq2s_test<2, 2, true, false><<<g, 256, 0, s>>>(nw(), dx, dy1, sh.K, sh.N, 16); });
        float uf = bench([&]() { k_tc16_iq2s_test<2, 2, false, true><<<g, 256, 0, s>>>(nw(), dx, dy1, sh.K, sh.N, 16); });
        float ub = bench([&]() { k_tc16_iq2s_test<2, 2, true, true><<<g, 256, 0, s>>>(nw(), dx, dy1, sh.K, sh.N, 16); });
        k_tc16_iq2s_wide<2, 2, false><<<g, 256, 0, s>>>(dw2, dx, dy0, sh.K, sh.N, 16, 1, 0);
        k_tc16_iq2s_test<2, 2, true, true><<<g, 256, 0, s>>>(dw2, dx, dy1, sh.K, sh.N, 16);
        CK(cudaStreamSynchronize(s));
        size_t ny = 16u * sh.N; std::vector<float> a(ny), b(ny);
        CK(cudaMemcpy(a.data(), dy0, ny*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), dy1, ny*4, cudaMemcpyDeviceToHost));
        double mx = 0, rf = 0; for (size_t i = 0; i < ny; ++i) { mx = std::max(mx, (double)fabs(a[i]-b[i])); rf = std::max(rf, (double)fabs(a[i])); }
        printf("  IQ2_S %-6s | stock=%6.1fus | raw592=%6.1fus (%+5.1f%%) | fold=%6.1fus (%+5.1f%%) | both=%6.1fus (%+5.1f%%) | err=%.1e\n",
               sh.name, us, ur, (us-ur)/us*100.0, uf, (us-uf)/us*100.0, ub, (us-ub)/us*100.0, mx/(rf+1e-30));
    }
    return 0;
}
