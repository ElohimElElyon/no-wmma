#pragma once

// Optional WLoader adapters connecting no-bf16, no-fp8, no-fp4, and no-intq directly
// into no_wmma::gemm<Loader>, no_wmma::gemv_shfl<Loader>, and no_wmma::gemm_grouped<Loader>.
//
// Each loader stages 16 weights/thread into registers via LDG.128/64 and implements BOTH:
//   - store<SW_STRIDE>(sW_wr_ptr)  : 2D GEMM & Grouped-MoE (32x16 / 64x32 / 64x64)
//   - unpack_h2(half2 out[8])      : 1D SHFL_X GEMV (N=1..8, 0 SMEM, 0 barriers)
//
// Auto-detects available no-* headers via __has_include (pass -I<repo>/include).

#include "no_wmma.cuh"

#if __has_include("no_bf16.cuh")
#include "no_bf16.cuh"
#define NO_WMMA_HAS_NO_BF16 1
#endif

#if __has_include("no_fp8.cuh")
#include "no_fp8.cuh"
#define NO_WMMA_HAS_NO_FP8 1
#endif

#if __has_include("no_fp4.cuh")
#include "no_fp4.cuh"
#define NO_WMMA_HAS_NO_FP4 1
#endif

#if __has_include("no_intq.cuh")
#include "no_intq.cuh"
#define NO_WMMA_HAS_NO_INTQ 1
#endif

namespace no_wmma {

// ----------------------------------------------------------------------------
// 1. BF16 (row-major uint16_t W[M, K], ldw multiple of 8) -> 10-ALU no_bf16
// ----------------------------------------------------------------------------
#if defined(NO_WMMA_HAS_NO_BF16)
struct Bf16WLoader {
    struct Params {
        const uint16_t * W;
        int              ldw;
    };
    const uint4 * cur_ptr;
    bool          valid;
    uint4         q0, q1;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        cur_ptr = valid ? reinterpret_cast<const uint4 *>(p.W + int64_t(row) * p.ldw + k0) : nullptr;
        q0      = make_uint4(0u, 0u, 0u, 0u);
        q1      = make_uint4(0u, 0u, 0u, 0u);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q0 = __ldg(cur_ptr + 0);
            q1 = __ldg(cur_ptr + 1);
            cur_ptr += (bk >> 3);
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        out[0] = no_bf16x2_to_half2_safe(q0.x);
        out[1] = no_bf16x2_to_half2_safe(q0.y);
        out[2] = no_bf16x2_to_half2_safe(q0.z);
        out[3] = no_bf16x2_to_half2_safe(q0.w);
        out[4] = no_bf16x2_to_half2_safe(q1.x);
        out[5] = no_bf16x2_to_half2_safe(q1.y);
        out[6] = no_bf16x2_to_half2_safe(q1.z);
        out[7] = no_bf16x2_to_half2_safe(q1.w);
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * __restrict__ sW_wr_ptr) const {
        half2 h[8];
        unpack_h2(h);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const half * p = reinterpret_cast<const half *>(&h[i]);
            sW_wr_ptr[(i * 2 + 0) * SW_STRIDE] = p[0];
            sW_wr_ptr[(i * 2 + 1) * SW_STRIDE] = p[1];
        }
    }
};
#endif

// ----------------------------------------------------------------------------
// 2. FP8 E4M3FN (row-major uint8_t W[M, K], optional per-row float scales[M])
// ----------------------------------------------------------------------------
#if defined(NO_WMMA_HAS_NO_FP8)
struct Fp8RowWLoader {
    struct Params {
        const uint8_t * W;
        const float   * row_scales; // nullptr => unit scale 1.0f
        int             ldw;        // multiple of 16
    };
    const uint4 * cur_ptr;
    bool          valid;
    half2         sc_h2;
    uint4         q;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        cur_ptr = valid ? reinterpret_cast<const uint4 *>(p.W + int64_t(row) * p.ldw + k0) : nullptr;
        const float sc = (valid && p.row_scales) ? __ldg(&p.row_scales[row]) : 1.0f;
        sc_h2   = __float2half2_rn(sc);
        q       = make_uint4(0u, 0u, 0u, 0u);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q = __ldg(cur_ptr);
            cur_ptr += (bk >> 4); // 16 bytes per uint4
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k256 = 0x5C005C00u;
        const half2 h256 = *reinterpret_cast<const half2 *>(&k256);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 lo, hi;
            no_fp8_e4m3x4_to_half2x2_raw_finite(w[i], lo, hi);
            out[i * 2 + 0] = __hmul2(__hmul2(lo, h256), sc_h2);
            out[i * 2 + 1] = __hmul2(__hmul2(hi, h256), sc_h2);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * __restrict__ sW_wr_ptr) const {
        constexpr uint32_t k256 = 0x5C005C00u;
        const half2 h256 = *reinterpret_cast<const half2 *>(&k256);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_fp8_e4m3x4_to_half2x2_eo_raw_finite(w[i], ev, od);
            ev = __hmul2(__hmul2(ev, h256), sc_h2);
            od = __hmul2(__hmul2(od, h256), sc_h2);
            const half * pe = reinterpret_cast<const half *>(&ev);
            const half * po = reinterpret_cast<const half *>(&od);
            sW_wr_ptr[(i * 4 + 0) * SW_STRIDE] = pe[0];
            sW_wr_ptr[(i * 4 + 1) * SW_STRIDE] = po[0];
            sW_wr_ptr[(i * 4 + 2) * SW_STRIDE] = pe[1];
            sW_wr_ptr[(i * 4 + 3) * SW_STRIDE] = po[1];
        }
    }
};
#endif

// ----------------------------------------------------------------------------
// 3. NVFP4 E2M1 block-16 (packed qs[M, K/2] + UE4M3 scales[M, K/16])
//    Byte layout per 16-elem block: lo nibbles = elems 0..7, hi nibbles = elems 8..15.
// ----------------------------------------------------------------------------
#if defined(NO_WMMA_HAS_NO_FP4)
struct Nvfp4B16WLoader {
    struct Params {
        const uint8_t * qs;     // [M, K/2] packed 2 nibbles/byte
        const uint8_t * scales; // [M, K/16] UE4M3 scales
        int             ldq;    // K / 2 (multiple of 8)
        int             lds;    // K / 16
    };
    const uint2   * cur_q;
    const uint8_t * cur_s;
    bool            valid;
    uint2           q;
    uint8_t         sc_b;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid = (row < M);
        cur_q = valid ? reinterpret_cast<const uint2 *>(p.qs + int64_t(row) * p.ldq + (k0 >> 1)) : nullptr;
        cur_s = valid ? (p.scales + int64_t(row) * p.lds + (k0 >> 4)) : nullptr;
        q     = make_uint2(0u, 0u);
        sc_b  = 0u;
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q     = __ldg(cur_q);
            sc_b  = __ldg(cur_s);
            cur_q += (bk >> 4); // 16 nibbles = 8 bytes = 1 uint2
            cur_s += (bk >> 4); // 1 scale per 16 weights
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k16384 = 0x74007400u;
        const half2 h16k = *reinterpret_cast<const half2 *>(&k16384);
        const half2 sc   = __float2half2_rn(no_fp4_ue4m3_to_float(sc_b));
        half2 l0, l1, h0, h1;
        no_fp4_e2m1x8_to_half2x4_raw(q.x, l0, l1, h0, h1);
        out[0] = __hmul2(__hmul2(l0, h16k), sc);
        out[1] = __hmul2(__hmul2(l1, h16k), sc);
        out[4] = __hmul2(__hmul2(h0, h16k), sc);
        out[5] = __hmul2(__hmul2(h1, h16k), sc);
        no_fp4_e2m1x8_to_half2x4_raw(q.y, l0, l1, h0, h1);
        out[2] = __hmul2(__hmul2(l0, h16k), sc);
        out[3] = __hmul2(__hmul2(l1, h16k), sc);
        out[6] = __hmul2(__hmul2(h0, h16k), sc);
        out[7] = __hmul2(__hmul2(h1, h16k), sc);
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * __restrict__ sW_wr_ptr) const {
        constexpr uint32_t k16384 = 0x74007400u;
        const half2 h16k = *reinterpret_cast<const half2 *>(&k16384);
        const half2 sc   = __float2half2_rn(no_fp4_ue4m3_to_float(sc_b));
        const uint32_t w[2] = { q.x, q.y };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            half2 le, lo, he, ho;
            no_fp4_e2m1x8_to_half2x4_eo_raw(w[i], le, lo, he, ho);
            le = __hmul2(__hmul2(le, h16k), sc);
            lo = __hmul2(__hmul2(lo, h16k), sc);
            he = __hmul2(__hmul2(he, h16k), sc);
            ho = __hmul2(__hmul2(ho, h16k), sc);
            const half * ple = reinterpret_cast<const half *>(&le);
            const half * plo = reinterpret_cast<const half *>(&lo);
            const half * phe = reinterpret_cast<const half *>(&he);
            const half * pho = reinterpret_cast<const half *>(&ho);
            sW_wr_ptr[(0 + i * 4 + 0) * SW_STRIDE] = ple[0];
            sW_wr_ptr[(0 + i * 4 + 1) * SW_STRIDE] = plo[0];
            sW_wr_ptr[(0 + i * 4 + 2) * SW_STRIDE] = ple[1];
            sW_wr_ptr[(0 + i * 4 + 3) * SW_STRIDE] = plo[1];
            sW_wr_ptr[(8 + i * 4 + 0) * SW_STRIDE] = phe[0];
            sW_wr_ptr[(8 + i * 4 + 1) * SW_STRIDE] = pho[0];
            sW_wr_ptr[(8 + i * 4 + 2) * SW_STRIDE] = phe[1];
            sW_wr_ptr[(8 + i * 4 + 3) * SW_STRIDE] = pho[1];
        }
    }
};
#endif

// ----------------------------------------------------------------------------
// 4. Signed INT8 (row-major int8_t W[M, K], optional per-row float scales[M])
//    Uses 3-ALU PRMT subnormal unpack no_int8x4_to_half2x2_sub_p24_raw (* 2^-24).
// ----------------------------------------------------------------------------
#if defined(NO_WMMA_HAS_NO_INTQ)
struct Int8RowWLoader {
    struct Params {
        const int8_t * W;
        const float  * row_scales; // nullptr => unit scale 1.0f
        int            ldw;        // multiple of 16
    };
    const uint4 * cur_ptr;
    bool          valid;
    half2         sc_a;
    half2         sc_b;
    uint4         q;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        cur_ptr = valid ? reinterpret_cast<const uint4 *>(p.W + int64_t(row) * p.ldw + k0) : nullptr;
        const float sc = (valid && p.row_scales) ? __ldg(&p.row_scales[row]) : 1.0f;
        // (u * 2^-24) * 32768 * (512 * sc) - 128 * sc = (u - 128) * sc = q * sc
        sc_a = __float2half2_rn(512.0f * sc);
        sc_b = __float2half2_rn(-128.0f * sc);
        q    = make_uint4(0u, 0u, 0u, 0u);
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            q = __ldg(cur_ptr);
            cur_ptr += (bk >> 4);
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k32768 = 0x78007800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_int8x4_to_half2x2_sub_p24_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            const uint32_t r0 = __byte_perm(ue, uo, 0x5410u);
            const uint32_t r1 = __byte_perm(ue, uo, 0x7632u);
            out[i * 2 + 0] = *reinterpret_cast<const half2 *>(&r0);
            out[i * 2 + 1] = *reinterpret_cast<const half2 *>(&r1);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * __restrict__ sW_wr_ptr) const {
        constexpr uint32_t k32768 = 0x78007800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_int8x4_to_half2x2_sub_p24_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const half * pe = reinterpret_cast<const half *>(&ev);
            const half * po = reinterpret_cast<const half *>(&od);
            sW_wr_ptr[(i * 4 + 0) * SW_STRIDE] = pe[0];
            sW_wr_ptr[(i * 4 + 1) * SW_STRIDE] = po[0];
            sW_wr_ptr[(i * 4 + 2) * SW_STRIDE] = pe[1];
            sW_wr_ptr[(i * 4 + 3) * SW_STRIDE] = po[1];
        }
    }
};

namespace loader_detail {
// Safe 2-byte-aligned 32-bit load for 34B block_q8_0 and 18B block_q4_0 structs.
__device__ __forceinline__ uint32_t load_u32_align2(const void * p) {
    const uint16_t * p16 = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(__ldg(p16)) | (static_cast<uint32_t>(__ldg(p16 + 1)) << 16);
}
} // namespace loader_detail

// ----------------------------------------------------------------------------
// 5. ggml Q8_0 (34B/32 weights: half d + int8_t qs[32])
//    Uses 3-ALU PRMT subnormal unpack no_int8x4_to_half2x2_sub_p24_raw (* 2^-24).
// ----------------------------------------------------------------------------
struct Q8_0WLoader {
    struct Params {
        const uint8_t * W;              // row-major array of 34-byte block_q8_0
        int             stride_w_bytes; // (K / 32) * 34
    };
    const uint8_t * row_ptr;
    int             cur_k;
    bool            valid;
    uint4           q;
    float           d_f;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        row_ptr = valid ? (p.W + int64_t(row) * p.stride_w_bytes) : nullptr;
        cur_k   = k0;
        q       = make_uint4(0u, 0u, 0u, 0u);
        d_f     = 0.0f;
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            const uint8_t * bp = row_ptr + (cur_k >> 5) * 34;
            d_f = __half2float(__ldg(reinterpret_cast<const half *>(bp)));
            const uint8_t * qp = bp + 2 + ((cur_k & 16) ? 16 : 0);
            q.x = loader_detail::load_u32_align2(qp + 0);
            q.y = loader_detail::load_u32_align2(qp + 4);
            q.z = loader_detail::load_u32_align2(qp + 8);
            q.w = loader_detail::load_u32_align2(qp + 12);
            cur_k += bk;
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k32768 = 0x78007800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const half2 sc_a = __float2half2_rn(512.0f * d_f);
        const half2 sc_b = __float2half2_rn(-128.0f * d_f);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_int8x4_to_half2x2_sub_p24_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            const uint32_t r0 = __byte_perm(ue, uo, 0x5410u);
            const uint32_t r1 = __byte_perm(ue, uo, 0x7632u);
            out[i * 2 + 0] = *reinterpret_cast<const half2 *>(&r0);
            out[i * 2 + 1] = *reinterpret_cast<const half2 *>(&r1);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * __restrict__ sW_wr_ptr) const {
        constexpr uint32_t k32768 = 0x78007800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const half2 sc_a = __float2half2_rn(512.0f * d_f);
        const half2 sc_b = __float2half2_rn(-128.0f * d_f);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            no_int8x4_to_half2x2_sub_p24_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const half * pe = reinterpret_cast<const half *>(&ev);
            const half * po = reinterpret_cast<const half *>(&od);
            sW_wr_ptr[(i * 4 + 0) * SW_STRIDE] = pe[0];
            sW_wr_ptr[(i * 4 + 1) * SW_STRIDE] = po[0];
            sW_wr_ptr[(i * 4 + 2) * SW_STRIDE] = pe[1];
            sW_wr_ptr[(i * 4 + 3) * SW_STRIDE] = po[1];
        }
    }
};

// ----------------------------------------------------------------------------
// 6. ggml Q4_0 (18B/32 weights: half d + uint8_t qs[16]; lo=0..15, hi=16..31)
//    Uses zero-HSUB2 subnormal unpack no_int4x4_{lo,hi}_to_half2x2_sub_raw (* 2^-18).
// ----------------------------------------------------------------------------
struct Q4_0WLoader {
    struct Params {
        const uint8_t * W;              // row-major array of 18-byte block_q4_0
        int             stride_w_bytes; // (K / 32) * 18
    };
    const uint8_t * row_ptr;
    int             cur_k;
    bool            valid;
    bool            is_hi;
    uint4           q;
    float           d_f;

    __device__ __forceinline__ void init(const Params & p, int row, int M, int k0) {
        valid   = (row < M);
        row_ptr = valid ? (p.W + int64_t(row) * p.stride_w_bytes) : nullptr;
        cur_k   = k0;
        is_hi   = false;
        q       = make_uint4(0u, 0u, 0u, 0u);
        d_f     = 0.0f;
    }

    __device__ __forceinline__ void load_and_advance(int bk) {
        if (valid) {
            const uint8_t * bp = row_ptr + (cur_k >> 5) * 18;
            d_f   = __half2float(__ldg(reinterpret_cast<const half *>(bp)));
            is_hi = ((cur_k & 16) != 0);
            const uint8_t * qp = bp + 2;
            q.x = loader_detail::load_u32_align2(qp + 0);
            q.y = loader_detail::load_u32_align2(qp + 4);
            q.z = loader_detail::load_u32_align2(qp + 8);
            q.w = loader_detail::load_u32_align2(qp + 12);
            cur_k += bk;
        }
    }

    __device__ __forceinline__ void unpack_h2(half2 out[8]) const {
        constexpr uint32_t k32768 = 0x78007800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const half2 sc_a = __float2half2_rn(8.0f * d_f);
        const half2 sc_b = __float2half2_rn(-8.0f * d_f);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            if (!is_hi) no_int4x4_lo_to_half2x2_sub_raw(w[i], ev, od);
            else        no_int4x4_hi_to_half2x2_sub_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const uint32_t ue = *reinterpret_cast<const uint32_t *>(&ev);
            const uint32_t uo = *reinterpret_cast<const uint32_t *>(&od);
            const uint32_t r0 = __byte_perm(ue, uo, 0x5410u);
            const uint32_t r1 = __byte_perm(ue, uo, 0x7632u);
            out[i * 2 + 0] = *reinterpret_cast<const half2 *>(&r0);
            out[i * 2 + 1] = *reinterpret_cast<const half2 *>(&r1);
        }
    }

    template <int SW_STRIDE>
    __device__ __forceinline__ void store(half * __restrict__ sW_wr_ptr) const {
        constexpr uint32_t k32768 = 0x78007800u;
        const half2 h32k = *reinterpret_cast<const half2 *>(&k32768);
        const half2 sc_a = __float2half2_rn(8.0f * d_f);
        const half2 sc_b = __float2half2_rn(-8.0f * d_f);
        const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 ev, od;
            if (!is_hi) no_int4x4_lo_to_half2x2_sub_raw(w[i], ev, od);
            else        no_int4x4_hi_to_half2x2_sub_raw(w[i], ev, od);
            ev = __hfma2(__hmul2(ev, h32k), sc_a, sc_b);
            od = __hfma2(__hmul2(od, h32k), sc_a, sc_b);
            const half * pe = reinterpret_cast<const half *>(&ev);
            const half * po = reinterpret_cast<const half *>(&od);
            sW_wr_ptr[(i * 4 + 0) * SW_STRIDE] = pe[0];
            sW_wr_ptr[(i * 4 + 1) * SW_STRIDE] = po[0];
            sW_wr_ptr[(i * 4 + 2) * SW_STRIDE] = pe[1];
            sW_wr_ptr[(i * 4 + 3) * SW_STRIDE] = po[1];
        }
    }
};
#endif

} // namespace no_wmma
