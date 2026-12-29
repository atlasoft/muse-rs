// CUDA kernels for Muse Glimmer 1.5 (dense, 32 query heads over 2 key/value heads of 128, Q4_K weights).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <ctime>

static int g_err = 0;
#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess && !g_err) {                                                     \
            g_err = (int)e_;                                                                   \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)e_, cudaGetErrorString(e_), __FILE__, __LINE__); \
        }                                                                                      \
    } while (0)

#define ACT_NONE 0
#define ACT_SIGMOID 1
#define ACT_SILU 2
#define ACT_QGKV 3 // stacked q | gate | k | v projection: rows 4096..8191 (the gate) get a sigmoid

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float apply_act(float v, int act, int row) {
    if (act == ACT_SIGMOID || (act == ACT_QGKV && row >= 4096 && row < 8192)) return 1.0f / (1.0f + expf(-v));
    if (act == ACT_SILU) return v / (1.0f + expf(-v));
    return v;
}

// ---------------------------------------------------------------------------
// Q4_K matrix, repacked at load into the order the tensor-core kernel reads it ("tile layout"). Rows come
// in groups of 16, columns in blocks of 256 (8 sub-blocks of 32 weights; weight = d*scale*q - dmin*min).
//   nib  [group][block][lane = 4 * gid + tig][64 bytes]: for each of the block's four 64-weight chunks j,
//        four 32-bit words {row gid: bytes 4 * tig .. + 3 of the chunk's 32 nibble bytes, the same + 16;
//        row gid + 8: likewise}. A byte holds weight l of the chunk in its low nibble and weight 32 + l in
//        its high nibble, as in the file. A warp reading its 32 records reads 2 KB in one piece.
//   meta [group][block][gid][2 rows: gid, gid + 8] x 20 bytes {f16 d; f16 dmin; u8 scale[8]; u8 min[8]}.
//
// k_q4k_gemv: the plain kernel (f32 activations, or int8 with a scale per 32 values; also the fallback
// when the integer tensor-core kernel is not available). One warp per row pair (gid, gid + 8); a lane owns
// records (block, tig), so each lane has a quarter of every sub-block of both rows. The "- dmin*min" term
// uses the per-32 sums of x (sx) and is added by the tig == 0 lanes.
// I8: x is int8 with a scale per 32 values (xs), dot products are integer (dp4a on the masked nibbles).
// nb <= NB inputs per pass (x[b] at stride cols, y[b] at stride rows).
// With a second matrix (nib2): y = silu(W2 x) * (W x), the SwiGLU hidden layer in one pass.
// ---------------------------------------------------------------------------
// One sub-block of a row pair, as the lane sees it: its 8 weights of each row (two words), d * scale, and
// dmin * min (zero on the lanes that do not add the min term).
struct PairOps {
    uint32_t w[2][2];
    float ds[2], ms[2];
};
// W: the lane's words of the 64-weight chunk; mw: the pair's meta (2 x 5 words); t: sub-block 0..7.
__device__ __forceinline__ PairOps pair_ops(const uint4 W, const uint32_t* mw, int t, bool with_min) {
    PairOps o;
    const int s = t & 1, sh = 8 * (t & 3), wd = t >> 2;
    o.w[0][0] = (W.x >> (4 * s)) & 0x0F0F0F0Fu;
    o.w[0][1] = (W.y >> (4 * s)) & 0x0F0F0F0Fu;
    o.w[1][0] = (W.z >> (4 * s)) & 0x0F0F0F0Fu;
    o.w[1][1] = (W.w >> (4 * s)) & 0x0F0F0F0Fu;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const uint32_t h = mw[5 * r];
        const float d = __half2float(__ushort_as_half((unsigned short)h));
        const float e = __half2float(__ushort_as_half((unsigned short)(h >> 16)));
        o.ds[r] = d * (float)((mw[5 * r + 1 + wd] >> sh) & 255u);
        o.ms[r] = with_min ? e * (float)((mw[5 * r + 3 + wd] >> sh) & 255u) : 0.0f;
    }
    return o;
}
__device__ __forceinline__ float nib_dot(uint32_t l, uint32_t h, const float4 f0, const float4 f1) {
    return (float)(l & 15u) * f0.x + (float)((l >> 8) & 15u) * f0.y + (float)((l >> 16) & 15u) * f0.z + (float)(l >> 24) * f0.w +
           (float)(h & 15u) * f1.x + (float)((h >> 8) & 15u) * f1.y + (float)((h >> 16) & 15u) * f1.z + (float)(h >> 24) * f1.w;
}
// The lane's share of one sub-block for one input and one row: x is the input's vector, xw the 4-value
// word where the lane's weights start (the second half is 4 words on), sx / e the block's sum and scale.
template <bool I8>
__device__ __forceinline__ float pair_term(const PairOps& o, int r, const void* x, int xw, float sx, float e) {
    if (I8) {
        const int* xi = (const int*)x + xw;
        const int dot = __dp4a((int)o.w[r][1], xi[4], __dp4a((int)o.w[r][0], xi[0], 0));
        return e * (o.ds[r] * (float)dot - o.ms[r] * sx);
    }
    const float4* xf = (const float4*)x + xw;
    return o.ds[r] * nib_dot(o.w[r][0], o.w[r][1], xf[0], xf[4]) - o.ms[r] * sx;
}
template <bool I8, int NB>
__global__ void k_q4k_gemv(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ meta,
                           const uint8_t* __restrict__ nib2, const uint8_t* __restrict__ meta2,
                           const void* __restrict__ xv, const float* __restrict__ sxv, const float* __restrict__ xsv,
                           float* __restrict__ y, int rows, int cols, int act, int nb) {
    const int lane = threadIdx.x & 31;
    const int pair = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (pair >= (rows >> 1)) return;
    const int group = pair >> 3, gi = pair & 7;
    const int nsb = cols >> 8, nsx = cols >> 5;
    const size_t xstride = I8 ? (size_t)cols : (size_t)cols * 4; // bytes per input
    float acc[2][2][NB]; // [matrix][row of the pair][input]
#pragma unroll
    for (int b = 0; b < NB; b++) acc[0][0][b] = acc[0][1][b] = acc[1][0][b] = acc[1][1][b] = 0.0f;
    const int nm = nib2 ? 2 : 1;
    for (int u = lane; u < nsb * 4; u += 32) {
        const int sb = u >> 2, tig = u & 3;
        const size_t rec = ((size_t)group * nsb + sb) * 8 + gi;
        uint4 W[2][4];
        uint32_t mw[2][10];
#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (m < nm) {
                const uint4* wp = (const uint4*)((m ? nib2 : nib) + (rec * 4 + tig) * 64);
                const uint32_t* mp = (const uint32_t*)((m ? meta2 : meta) + rec * 40);
#pragma unroll
                for (int j = 0; j < 4; j++) W[m][j] = wp[j];
#pragma unroll
                for (int j = 0; j < 10; j++) mw[m][j] = mp[j];
            }
        }
#pragma unroll
        for (int t = 0; t < 8; t++) {
            const int blk = sb * 8 + t;
            const int xw = (sb * 256 + t * 32 + tig * 4) >> 2;
            PairOps o[2];
#pragma unroll
            for (int m = 0; m < 2; m++)
                if (m < nm) o[m] = pair_ops(W[m][t >> 1], mw[m], t, tig == 0);
#pragma unroll
            for (int b = 0; b < NB; b++) {
                if (b < nb) {
                    const void* x = (const uint8_t*)xv + (size_t)b * xstride;
                    const float sx = sxv[(size_t)b * nsx + blk];
                    const float e = I8 ? xsv[(size_t)b * nsx + blk] : 1.0f;
#pragma unroll
                    for (int m = 0; m < 2; m++) {
                        if (m < nm) {
                            acc[m][0][b] += pair_term<I8>(o[m], 0, x, xw, sx, e);
                            acc[m][1][b] += pair_term<I8>(o[m], 1, x, xw, sx, e);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
        if (b < nb) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float a = warp_sum(acc[0][r][b]);
                if (nib2) {
                    const float g = warp_sum(acc[1][r][b]);
                    a *= g / (1.0f + expf(-g));
                }
                const int row = group * 16 + gi + 8 * r;
                if (lane == 0) y[(size_t)b * rows + row] = apply_act(a, act, row);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Input preparation for a matrix: y = x [* silu(g)] [/ rms(x)] [* w], written as f32 (xf) with sums over
// every 32 values (sxf), and as int8 (xi) with a scale per 32 values (xs) and the integer sums of the int8
// values (sxi, stored as float). qmode 1: one scale for the whole vector (max|y| / 127); 2: per 32 values.
// k_prep: one block of 1024 threads per input writes xf and max|y| (gmax; null: xf only);
// k_quant does the rest. All arrays at stride n or n/32; n is a multiple of 32.
// ---------------------------------------------------------------------------
__global__ void k_prep(const float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ w, int norm, float eps,
                       float* __restrict__ xf, float* __restrict__ gmax, int n) {
    __shared__ float red[1024];
    const int t = threadIdx.x, tok = blockIdx.x;
    x += (size_t)tok * n;
    xf += (size_t)tok * n;
    if (g) g += (size_t)tok * n;
    float inv = 1.0f;
    if (norm) {
        float ss = 0.0f;
        for (int j = t; j < n; j += 1024) ss += x[j] * x[j];
        red[t] = ss;
        __syncthreads();
        for (int s = 512; s > 0; s >>= 1) {
            if (t < s) red[t] += red[t + s];
            __syncthreads();
        }
        inv = 1.0f / sqrtf(red[0] / (float)n + eps);
        __syncthreads();
    }
    float mx = 0.0f;
    for (int j = t; j < n; j += 1024) {
        float v = x[j] * inv;
        if (g) v *= g[j] / (1.0f + expf(-g[j]));
        if (w) v *= w[j];
        xf[j] = v;
        mx = fmaxf(mx, fabsf(v));
    }
    if (!gmax) return;
    red[t] = mx;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        __syncthreads();
    }
    if (t == 0) gmax[tok] = red[0];
}

// xt (qmode 1): a second copy of the bytes in the order k_q4k_imma's lanes use them, so a lane loads the
// 16 bytes it needs of two sub-blocks as one word: within a 256-value block, value
// t * 32 + i * 16 + tig * 4 + byte (sub-block t, operand word i, lane group tig) sits at
// tig * 64 + t * 8 + i * 4 + byte. The kernel's time goes with the number of loads, not with the products.
#define XT_COLS 65536
static int8_t* g_xt = nullptr;
// xg (qmode 1, for the 2-bit kernel): the sum of every 16 activations as two bytes, sum = 16 * hi + lo
// (lo 0..15), so that one integer MMA gives a block's min term: per input and 256-block, [4 lane groups]
// {lo of groups 4 tig .. 4 tig + 3, hi of the same}.
static int8_t* g_xg = nullptr;
// Second half of the preparation: one warp per 32 values (blockIdx.y = input).
__global__ void k_quant(const float* __restrict__ xf, const float* __restrict__ gmax, int8_t* __restrict__ xi,
                        float* __restrict__ sxf, float* __restrict__ sxi, float* __restrict__ xs, int qmode, int n, int8_t* __restrict__ xt,
                        int8_t* __restrict__ xg) {
    const int tok = blockIdx.y, lane = threadIdx.x & 31;
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= (n >> 5)) return;
    const size_t j = (size_t)tok * n + b * 32 + lane;
    const float v = xf[j];
    float m = gmax[tok];
    if (qmode != 1) {
        m = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    const float sc = m / 127.0f;
    const float isc = sc > 0.0f ? 1.0f / sc : 0.0f;
    const int q = max(-127, min(127, (int)lrintf(v * isc)));
    xi[j] = (int8_t)q;
    if (xt) xt[(size_t)tok * n + (b >> 3) * 256 + ((b & 7) >> 1) * 64 + ((lane >> 2) & 3) * 16 + (b & 1) * 8 + (lane >> 4) * 4 + (lane & 3)] = (int8_t)q;
    const float sf = warp_sum(v);
    int si = q;
    for (int o = 8; o > 0; o >>= 1) si += __shfl_xor_sync(0xffffffffu, si, o);
    if (xg && !(lane & 15)) {
        const int gq = (b & 7) * 2 + (lane >> 4);
        int8_t* e = xg + (size_t)tok * (n >> 3) + (b >> 3) * 32 + (gq >> 2) * 8 + (gq & 3);
        e[0] = (int8_t)(si & 15);
        e[4] = (int8_t)(si >> 4);
    }
    si += __shfl_xor_sync(0xffffffffu, si, 16);
    if (lane == 0) {
        const size_t bi = (size_t)tok * (n >> 5) + b;
        sxf[bi] = sf;
        sxi[bi] = (float)si;
        xs[bi] = sc;
    }
}

// ---------------------------------------------------------------------------
// Integer tensor-core Q4_K GEMM (int8 activations with one scale per input): no dequantisation at all.
// The nibbles of a 32-weight sub-block, masked to bytes, are the u8 operand of an integer MMA
// (m16n8k32: 16 rows x 32 weights x 8 inputs, int32 result), the int8 activations the s8 operand, both
// loaded straight from memory as 32-bit words. Per 256-weight block the dot products are combined with
// the 6-bit sub-block scales in integers (exact), then y += d * I1 - dmin * I2 once per block and row.
// A block owns 16 rows; its SEG warps each take a contiguous range of 256-weight blocks; partial sums are
// added in warp order. Nothing depends on the number of inputs, so a pass of any size gives the same bits.
// Register layout of the PTX instruction (checked by k_imma_probe): lane = 4 * gid + tig;
//   A reg i: row gid + 8 * (i & 1), weights 4 * tig + 16 * (i >> 1) + byte
//   B reg i: input gid, weights 4 * tig + 16 * i + byte
//   C reg i: row gid + 8 * (i >> 1), input 2 * tig + (i & 1)
// ---------------------------------------------------------------------------
// d = A . B + c
__device__ __forceinline__ void imma(int* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, const int* c) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
// One 256-weight block of one row: d * I1 - dmin * I2, with pinned rounding so every kernel agrees.
__device__ __forceinline__ float blk_term(float d, int i1, float e, int i2) {
    return __fmaf_rn(d, (float)i1, -__fmul_rn(e, (float)i2));
}
// Operands of one 32-weight sub-block for the two rows of a lane: weight bytes (a), scales, and the min
// byte replicated (n) for the "- dmin * min * sum(x)" product.
struct SubOps {
    uint32_t a0, a1, a2, a3, n0, n1;
    int sc0, sc1;
};
// W: the lane's four words of a 64-weight chunk; s2: which nibble; t: sub-block 0..7 of the 256-block;
// sw / nw: scale and min bytes of rows gid and gid + 8.
__device__ __forceinline__ SubOps sub_ops(const uint4 W, int s2, int t, const uint32_t sw[2][2], const uint32_t nw[2][2]) {
    SubOps o;
    const int sh = 8 * (t & 3), wd = t >> 2;
    o.a0 = (W.x >> (4 * s2)) & 0x0F0F0F0Fu;
    o.a1 = (W.z >> (4 * s2)) & 0x0F0F0F0Fu;
    o.a2 = (W.y >> (4 * s2)) & 0x0F0F0F0Fu;
    o.a3 = (W.w >> (4 * s2)) & 0x0F0F0F0Fu;
    o.sc0 = (sw[0][wd] >> sh) & 255;
    o.sc1 = (sw[1][wd] >> sh) & 255;
    o.n0 = ((nw[0][wd] >> sh) & 255) * 0x01010101u;
    o.n1 = ((nw[1][wd] >> sh) & 255) * 0x01010101u;
    return o;
}
// One sub-block against one tile of 8 inputs (b0, b1: the lane's activation words).
template <int ABL = 0>
__device__ __forceinline__ void sub_acc(int* I1, int* I2, const SubOps& o, uint32_t b0, uint32_t b1) {
    const int zero[4] = {0, 0, 0, 0};
    int d[4];
    imma(d, o.a0, o.a1, o.a2, o.a3, b0, b1, zero);
    I1[0] += o.sc0 * d[0];
    I1[1] += o.sc0 * d[1];
    I1[2] += o.sc1 * d[2];
    I1[3] += o.sc1 * d[3];
    if (!(ABL & 8)) imma(I2, o.n0, o.n1, o.n0, o.n1, b0, b1, I2);
}
// d * I1 - dmin * I2 of a finished 256-block, added to the running sums (h0, h1: {f16 d, f16 dmin} of the two rows).
__device__ __forceinline__ void blk_add(float* yf, const int* I1, const int* I2, uint32_t h0, uint32_t h1) {
    const float d0 = __half2float(__ushort_as_half((unsigned short)h0)), e0 = __half2float(__ushort_as_half((unsigned short)(h0 >> 16)));
    const float d1 = __half2float(__ushort_as_half((unsigned short)h1)), e1 = __half2float(__ushort_as_half((unsigned short)(h1 >> 16)));
    yf[0] = __fadd_rn(yf[0], blk_term(d0, I1[0], e0, I2[0]));
    yf[1] = __fadd_rn(yf[1], blk_term(d0, I1[1], e0, I2[1]));
    yf[2] = __fadd_rn(yf[2], blk_term(d1, I1[2], e1, I2[2]));
    yf[3] = __fadd_rn(yf[3], blk_term(d1, I1[3], e1, I2[3]));
}
// The columns are cut into NSEG ranges whatever the block shape: a warp walks SPW = NSEG / warps of them.
// The partial sums are added as (s0 + s1) + (s2 + s3) + ... in that order, in every variant.
#define NSEG 16
// ABL (benchmark only, see ms_gemm_bench): 1 activations always those of block 0 (stay in L1), 2 weights and
// metadata always the first block's (no memory traffic), 4 no activation loads at all, 8 no tensor-core work.
template <int SPW, int NT, int ABL = 0>
__global__ void k_q4k_imma(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ meta,
                           const int8_t* __restrict__ xi, const float* __restrict__ xs,
                           float* __restrict__ y, int rows, int cols, int act, int nb, int xstride) {
    __shared__ float C[NSEG / 2][NT][128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int nsb = cols >> 8, nsx = cols >> 5;
    const uint4* wbase = (const uint4*)(nib + ((size_t)blockIdx.x * nsb * 32 + lane) * 64);
    const uint32_t* mbase = (const uint32_t*)(meta + ((size_t)blockIdx.x * nsb * 8 + gid) * 40);
    // word offset of input g * 8 + gid of tile g. Inputs past nb read input 0 instead (their results are
    // never stored): the same bytes as a live input, so they cost no extra cache.
    // (xi here is the copy in lane order, see k_quant: 16-byte words, 4 per 256-block and lane)
    const uint4* xp = (const uint4*)xi + tig;
    size_t xo[NT];
#pragma unroll
    for (int g = 0; g < NT; g++) xo[g] = (size_t)(g * 8 + gid < nb ? g * 8 + gid : 0) * xstride;
    for (int seg = warp * SPW; seg < (warp + 1) * SPW; seg++) {
        float yf[NT][4];
#pragma unroll
        for (int g = 0; g < NT; g++)
#pragma unroll
            for (int i = 0; i < 4; i++) yf[g][i] = 0.0f;
        const int sb_end = (seg + 1) * nsb / NSEG;
        for (int sb = seg * nsb / NSEG; sb < sb_end; sb++) {
            const uint4* wp = (ABL & 2) ? (const uint4*)(nib + lane * 64) : wbase + (size_t)sb * 128;
            const uint32_t* mw = (ABL & 2) ? (const uint32_t*)(meta + gid * 40) : mbase + (size_t)sb * 80;
            const uint32_t h0 = mw[0], h1 = mw[5];
            const uint32_t sw[2][2] = {{mw[1], mw[2]}, {mw[6], mw[7]}};
            const uint32_t nw[2][2] = {{mw[3], mw[4]}, {mw[8], mw[9]}};
            // 32 / 64: only every 2nd / 4th block streams the activations (what 32 / 64 rows per load would fetch)
            const bool xl1 = (ABL & 1) || ((ABL & 32) && (blockIdx.x & 1)) || ((ABL & 64) && (blockIdx.x & 3));
            const uint4* xb = xl1 ? xp : xp + (size_t)sb * 16;
            if (NT <= 4) {
                // every sub-block against all input tiles: the operands are built once
                int I1[NT][4], I2[NT][4];
#pragma unroll
                for (int g = 0; g < NT; g++)
#pragma unroll
                    for (int i = 0; i < 4; i++) I1[g][i] = I2[g][i] = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint4 Wj = wp[j];
                    const SubOps o0 = sub_ops(Wj, 0, 2 * j, sw, nw), o1 = sub_ops(Wj, 1, 2 * j + 1, sw, nw);
#pragma unroll
                    for (int g = 0; g < NT; g++)
                        if (g * 8 < nb) {
                            const uint4 X = (ABL & 4) ? make_uint4(lane + sb, j, g, 7u) : xb[xo[g] + j * 4];
                            sub_acc<ABL>(I1[g], I2[g], o0, X.x, X.y);
                            sub_acc<ABL>(I1[g], I2[g], o1, X.z, X.w);
                        }
                }
#pragma unroll
                for (int g = 0; g < NT; g++)
                    if (g * 8 < nb) blk_add(yf[g], I1[g], I2[g], h0, h1);
            } else {
                // more tiles than registers allow at once: one tile at a time over the block's weights
                const uint4 W[4] = {wp[0], wp[1], wp[2], wp[3]};
#pragma unroll
                for (int g = 0; g < NT; g++) {
                    if (g * 8 < nb) {
                        int I1[4] = {0, 0, 0, 0}, I2[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const uint4 X = (ABL & 4) ? make_uint4(lane + sb, j, g, 7u) : xb[xo[g] + j * 4];
                            sub_acc<ABL>(I1, I2, sub_ops(W[j], 0, 2 * j, sw, nw), X.x, X.y);
                            sub_acc<ABL>(I1, I2, sub_ops(W[j], 1, 2 * j + 1, sw, nw), X.z, X.w);
                        }
                        blk_add(yf[g], I1, I2, h0, h1);
                    }
                }
            }
        }
        // pair sums: the even range stores, the odd one adds (another warp when SPW == 1)
#pragma unroll
        for (int g = 0; g < NT; g++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                if (!(seg & 1)) C[seg >> 1][g][lane * 4 + i] = yf[g][i];
        if (SPW == 1) __syncthreads();
#pragma unroll
        for (int g = 0; g < NT; g++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                if (seg & 1) C[seg >> 1][g][lane * 4 + i] = __fadd_rn(C[seg >> 1][g][lane * 4 + i], yf[g][i]);
    }
    __syncthreads();
    if (warp) return;
    const int row0 = blockIdx.x * 16 + gid;
#pragma unroll
    for (int g = 0; g < NT; g++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int n = g * 8 + tig * 2 + (i & 1);
            if (n < nb) {
                const int row = row0 + 8 * (i >> 1);
                float v = 0.0f;
#pragma unroll
                for (int ww = 0; ww < NSEG / 2; ww++) v = __fadd_rn(v, C[ww][g][lane * 4 + i]);
                y[(size_t)n * rows + row] = apply_act(__fmul_rn(v, xs[(size_t)n * nsx]), act, row);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The same kernel for Q2_K matrices (2-bit weights, sixteen 16-weight groups per 256-block, each with a
// 4-bit scale and a 4-bit min). nib [rows/16][cols/256][32 lanes][32]: a lane's two 16-byte words hold
// four sub-blocks each, two bits per weight; meta as for Q4_K, but a scale / min byte holds the two groups
// of a 32-weight sub-block (low nibble: the first 16 weights). An operand register covers one row and one
// group, so the weights are multiplied by their scale in the register (3 * 15 fits a byte) and the
// tensor core sums scale * q * x over the whole block.
// ---------------------------------------------------------------------------
struct SubOps2 {
    uint32_t a0, a1, a2, a3;
};
__device__ __forceinline__ SubOps2 sub_ops2(const uint4 W, int t, const uint32_t sw[2][2]) {
    SubOps2 o;
    const int sh = 8 * (t & 3), wd = t >> 2, f = 2 * (t & 3);
    const uint32_t s0 = (sw[0][wd] >> sh) & 255, s1 = (sw[1][wd] >> sh) & 255;
    o.a0 = ((W.x >> f) & 0x03030303u) * (s0 & 15);
    o.a1 = ((W.z >> f) & 0x03030303u) * (s1 & 15);
    o.a2 = ((W.y >> f) & 0x03030303u) * (s0 >> 4);
    o.a3 = ((W.w >> f) & 0x03030303u) * (s1 >> 4);
    return o;
}
__device__ __forceinline__ void sub_acc2(int* I1, const SubOps2& o, uint32_t b0, uint32_t b1) {
    imma(I1, o.a0, o.a1, o.a2, o.a3, b0, b1, I1);
}
// The mins of the lane's four groups (4 tig .. 4 tig + 3) of one row, a byte each.
__device__ __forceinline__ uint32_t min_word(const uint32_t nw[2], int tig) {
    const uint32_t x = (nw[tig >> 1] >> (16 * (tig & 1))) & 0xFFFFu;
    return (x & 0xFu) | ((x & 0xF0u) << 4) | ((x & 0xF00u) << 8) | ((x & 0xF000u) << 12);
}
// I2 = sum over the block's 16 groups of min * sum(x): weights 0..15 of the product are min * lo,
// weights 16..31 are (16 * min) * hi.
__device__ __forceinline__ void min_acc2(int* I2, uint32_t m0, uint32_t m1, uint2 G) {
    const int zero[4] = {0, 0, 0, 0};
    imma(I2, m0, m1, m0 << 4, m1 << 4, G.x, G.y, zero);
}
template <int SPW, int NT, int ABL = 0>
__global__ void k_q2k_imma(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ meta,
                           const int8_t* __restrict__ xi, const int8_t* __restrict__ xg, const float* __restrict__ xs,
                           float* __restrict__ y, int rows, int cols, int act, int nb, int xstride) {
    __shared__ float C[NSEG / 2][NT][128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int nsb = cols >> 8, nsx = cols >> 5;
    const uint4* wbase = (const uint4*)(nib + ((size_t)blockIdx.x * nsb * 32 + lane) * 32);
    const uint32_t* mbase = (const uint32_t*)(meta + ((size_t)blockIdx.x * nsb * 8 + gid) * 40);
    // word offset of input g * 8 + gid of tile g. Inputs past nb read input 0 instead (their results are
    // never stored): the same bytes as a live input, so they cost no extra cache.
    // (xi here is the copy in lane order, see k_quant: 16-byte words, 4 per 256-block and lane)
    const uint4* xp = (const uint4*)xi + tig;
    size_t xo[NT];
#pragma unroll
    for (int g = 0; g < NT; g++) xo[g] = (size_t)(g * 8 + gid < nb ? g * 8 + gid : 0) * xstride;
    const uint2* gp = (const uint2*)xg + tig;
    for (int seg = warp * SPW; seg < (warp + 1) * SPW; seg++) {
        float yf[NT][4];
#pragma unroll
        for (int g = 0; g < NT; g++)
#pragma unroll
            for (int i = 0; i < 4; i++) yf[g][i] = 0.0f;
        const int sb_end = (seg + 1) * nsb / NSEG;
        for (int sb = seg * nsb / NSEG; sb < sb_end; sb++) {
            const uint4* wp = (ABL & 2) ? (const uint4*)(nib + lane * 32) : wbase + (size_t)sb * 64;
            const uint32_t* mw = (ABL & 2) ? (const uint32_t*)(meta + gid * 40) : mbase + (size_t)sb * 80;
            const uint32_t h0 = mw[0], h1 = mw[5];
            const uint32_t sw[2][2] = {{mw[1], mw[2]}, {mw[6], mw[7]}};
            const uint32_t nw[2][2] = {{mw[3], mw[4]}, {mw[8], mw[9]}};
            const uint32_t m0 = min_word(nw[0], tig), m1 = min_word(nw[1], tig);
            // the group sums of input g * 8 + gid: xstride / 4 words of 8 bytes per input, 4 per block
            const uint2* gb = gp + (size_t)sb * 4;
            // 32 / 64: only every 2nd / 4th block streams the activations (what 32 / 64 rows per load would fetch)
            const bool xl1 = (ABL & 1) || ((ABL & 32) && (blockIdx.x & 1)) || ((ABL & 64) && (blockIdx.x & 3));
            const uint4* xb = xl1 ? xp : xp + (size_t)sb * 16;
            if (NT <= 4) {
                // every sub-block against all input tiles: the operands are built once
                int I1[NT][4], I2[NT][4];
#pragma unroll
                for (int g = 0; g < NT; g++)
#pragma unroll
                    for (int i = 0; i < 4; i++) I1[g][i] = I2[g][i] = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint4 Wj = wp[j >> 1];
                    const SubOps2 o0 = sub_ops2(Wj, 2 * j, sw), o1 = sub_ops2(Wj, 2 * j + 1, sw);
#pragma unroll
                    for (int g = 0; g < NT; g++)
                        if (g * 8 < nb) {
                            const uint4 X = (ABL & 4) ? make_uint4(lane + sb, j, g, 7u) : xb[xo[g] + j * 4];
                            sub_acc2(I1[g], o0, X.x, X.y);
                            sub_acc2(I1[g], o1, X.z, X.w);
                        }
                }
#pragma unroll
                for (int g = 0; g < NT; g++)
                    if (g * 8 < nb) {
                        min_acc2(I2[g], m0, m1, gb[xo[g] / 4]);
                        blk_add(yf[g], I1[g], I2[g], h0, h1);
                    }
            } else {
                // more tiles than registers allow at once: one tile at a time over the block's weights
                const uint4 W[2] = {wp[0], wp[1]};
#pragma unroll
                for (int g = 0; g < NT; g++) {
                    if (g * 8 < nb) {
                        int I1[4] = {0, 0, 0, 0}, I2[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const uint4 X = (ABL & 4) ? make_uint4(lane + sb, j, g, 7u) : xb[xo[g] + j * 4];
                            sub_acc2(I1, sub_ops2(W[j >> 1], 2 * j, sw), X.x, X.y);
                            sub_acc2(I1, sub_ops2(W[j >> 1], 2 * j + 1, sw), X.z, X.w);
                        }
                        min_acc2(I2, m0, m1, gb[xo[g] / 4]);
                        blk_add(yf[g], I1, I2, h0, h1);
                    }
                }
            }
        }
        // pair sums: the even range stores, the odd one adds (another warp when SPW == 1)
#pragma unroll
        for (int g = 0; g < NT; g++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                if (!(seg & 1)) C[seg >> 1][g][lane * 4 + i] = yf[g][i];
        if (SPW == 1) __syncthreads();
#pragma unroll
        for (int g = 0; g < NT; g++)
#pragma unroll
            for (int i = 0; i < 4; i++)
                if (seg & 1) C[seg >> 1][g][lane * 4 + i] = __fadd_rn(C[seg >> 1][g][lane * 4 + i], yf[g][i]);
    }
    __syncthreads();
    if (warp) return;
    const int row0 = blockIdx.x * 16 + gid;
#pragma unroll
    for (int g = 0; g < NT; g++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int n = g * 8 + tig * 2 + (i & 1);
            if (n < nb) {
                const int row = row0 + 8 * (i >> 1);
                float v = 0.0f;
#pragma unroll
                for (int ww = 0; ww < NSEG / 2; ww++) v = __fadd_rn(v, C[ww][g][lane * 4 + i]);
                y[(size_t)n * rows + row] = apply_act(__fmul_rn(v, xs[(size_t)n * nsx]), act, row);
            }
        }
    }
}
// ok[0] stays 1 when the register layout assumed by k_q4k_imma holds: A[16][32] (0..15) and B[8][32]
// (int8) are pseudo-random, every lane checks its four results against plain sums.
__global__ void k_imma_probe(int* ok) {
    const int lane = threadIdx.x, gid = lane >> 2, tig = lane & 3;
    auto A = [](int r, int k) { return (uint32_t)((r * 7 + k * 13 + (r * k) % 5) & 15); };
    auto B = [](int n, int k) { return (int)((n * 31 + k * 17 + (n * k) % 11) % 255) - 127; };
    uint32_t a[4] = {0, 0, 0, 0}, b[2] = {0, 0};
    for (int i = 0; i < 4; i++)
        for (int e = 0; e < 4; e++) a[i] |= A(gid + 8 * (i & 1), 4 * tig + 16 * (i >> 1) + e) << (8 * e);
    for (int i = 0; i < 2; i++)
        for (int e = 0; e < 4; e++) b[i] |= ((uint32_t)B(gid, 4 * tig + 16 * i + e) & 255u) << (8 * e);
    int d[4];
    const int zero[4] = {0, 0, 0, 0};
    imma(d, a[0], a[1], a[2], a[3], b[0], b[1], zero);
    for (int i = 0; i < 4; i++) {
        int want = 0;
        for (int k = 0; k < 32; k++) want += (int)A(gid + 8 * (i >> 1), k) * B(2 * tig + (i & 1), k);
        if (d[i] != want) ok[0] = 0;
    }
}

// res += upd / rms(upd) * w   (the post-attention / post-FFN norm and the residual add)
__global__ void k_postnorm_add(const float* __restrict__ upd, const float* __restrict__ w, float* __restrict__ res, int n, float eps) {
    __shared__ float red[1024];
    const int t = threadIdx.x;
    upd += (size_t)blockIdx.x * n;
    res += (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int j = t; j < n; j += 1024) ss += upd[j] * upd[j];
    red[t] = ss;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(red[0] / (float)n + eps);
    for (int j = t; j < n; j += 1024) res[j] += upd[j] * inv * w[j];
}

// ---------------------------------------------------------------------------
// Attention on tensor cores. Key/value caches are half precision: kc/vc [ring][nk][128], position p in row
// p mod ring. Query heads come in groups of hpg per key/value head (16 for the model, 4 for the drafter).
//
// k_qkv   per input: per-head RMS norm (learned weight) + RoPE of the query and key heads; keys and values
//         go to the cache row, queries to qt[input][kv head][k][16] (half, head index last; unused columns
//         stay zero) so a 16x16 tile of it is a WMMA "B" operand.
// k_att_part   one warp per (input, key/value head, part of `atp` row tiles): scores, softmax weights relative
//         to the running maximum, and the weighted value sum, all in registers:
//           S^T[head][row] = Q^T . K^T (8 products per tile), p = exp((s - max) * scale),
//           acc[head][d] += P[head][row] . V[row][d] (8 products per tile).
//         The score accumulator and the "A" operand of the second product have the same register order,
//         so p goes from one to the other without leaving the lane (checked by k_frag_probe).
//         Writes {acc[16][128], max[16], sum[16]} per part.
// k_att_comb   merges the parts of an input: out = sum_p w_p acc_p / sum_p w_p sum_p, w_p = exp(max_p - max).
//
// Nothing of size rows x inputs is stored. The caller picks atp per cache (from its size, so that a cache
// has at most a few hundred parts: short parts keep a warp's sequential work small, few parts keep the
// records small). Parts are fixed ranges of physical cache rows, and rows an
// input cannot see contribute exact zeros, so the result does not depend on what else is in the pass.
// ---------------------------------------------------------------------------
#define AREC (16 * 128 + 32)  // floats per part record
struct AttnArgs {
    int pos0, nb;   // the inputs sit at positions pos0 .. pos0 + nb - 1
    int swa;        // sliding window (0: all positions)
    int end;        // > 0: non-causal block, every input sees positions < end (the drafter)
    int ring, nk, hpg, tiles;
    int ysz, gate;  // stride of the projection buffer; gate: multiply the output by y[4096 + ...]
    float scale;
    int i0, nparts, atp; // first input of this launch; parts per (input, key/value head); tiles per part
    int floor;           // positions below this are invisible (caches that were not filled there)
    int nl, ig;          // inputs of this launch; inputs (warps) per block
    int h0, h1;          // causal blocks without a window: rows h0 .. h1 - 1 are invisible too
};
__device__ __forceinline__ bool att_valid(const AttnArgs& a, int i, int r) {
    const int p = a.pos0 + i;
    if (a.swa == 0 && a.end == 0) return r <= p && r >= a.floor && (r < a.h0 || r >= a.h1); // global causal: row = position
    const int last = (a.end > 0 ? a.end : a.pos0 + a.nb) - 1;
    if (r > last) return false;
    const int q = last - ((last - r) % a.ring); // position held by row r
    const int lo = max(a.floor, a.swa > 0 ? p + 1 - a.swa : 0);
    const int hi = a.end > 0 ? a.end - 1 : p;
    return q >= lo && q <= hi;
}

// The caches and the queries are stored in the register order of the tensor-core operands they are used
// as ("tile layout"), so a lane loads each operand as one 16-byte word. With lane = 4 * gid + tig and
// element e (3 bits) of the lane's word:
//   keys    [tile][kv head][kk = t / 16][lane][e]: "B" of the score product, K^T[k = t % 16][row];
//           k = 2 tig + e0 + 8 e1, row in tile = gid + 8 e2
//   values  [tile][kv head][dt = d / 16][lane][e]: "B" of the value product, V[row][n = d % 16];
//           row in tile = 2 tig + e0 + 8 e1, n = gid + 8 e2
//   queries [input][kv head][kk][lane][e]: "A" of the score product, Q^T[head][k];
//           head = gid + 8 e1, k = 2 tig + e0 + 8 e2
// (k_frag_probe checks these orders.) Index of one element, in halves:
__device__ __forceinline__ size_t kv_k_idx(int row, int g, int t, int nk) {
    const int rr = row & 15, k = t & 15;
    const int lane = ((rr & 7) << 2) | ((k & 7) >> 1), e = (k & 1) | ((k >> 3) << 1) | ((rr >> 3) << 2);
    return (((((size_t)(row >> 4) * nk + g) * 8 + (t >> 4)) * 32 + lane) << 3) + e;
}
__device__ __forceinline__ size_t kv_v_idx(int row, int g, int d, int nk) {
    const int rr = row & 15, n = d & 15;
    const int lane = ((n & 7) << 2) | ((rr & 7) >> 1), e = (rr & 1) | ((rr >> 3) << 1) | ((n >> 3) << 2);
    return (((((size_t)(row >> 4) * nk + g) * 8 + (d >> 4)) * 32 + lane) << 3) + e;
}
__device__ __forceinline__ size_t kv_q_idx(int i, int g, int t, int h, int nk) {
    const int k = t & 15;
    const int lane = ((h & 7) << 2) | ((k & 7) >> 1), e = (k & 1) | ((h >> 3) << 1) | ((k >> 3) << 2);
    return (((((size_t)i * nk + g) * 8 + (t >> 4)) * 32 + lane) << 3) + e;
}
// 8 halves from memory into elements 0..7 and 8..15 of an operand fragment (the upper half repeats).
template <class F>
__device__ __forceinline__ void frag_load(F& f, const __half* p) {
    const uint4 w = *(const uint4*)p;
    *(uint4*)&f.x[0] = w;
    *(uint4*)&f.x[8] = w;
}

// 8-bit caches (q8 > 0: the cache's rows, a multiple of 16): the same layout with one signed byte per
// element, followed by one float scale per (row, kv head) as [tile][kv head][row in tile]; an element is
// byte * scale, the scale being the row's largest magnitude / 127. Half the memory of the half-precision
// caches; the kernel turns the bytes into half-precision operands as it loads them.
__device__ __forceinline__ const float* kv8_scales(const void* cache, int q8, int nk) { return (const float*)((const int8_t*)cache + (size_t)q8 * nk * 128); }
__device__ __forceinline__ size_t kv8_sidx(int row, int g, int nk) { return ((size_t)(row >> 4) * nk + g) * 16 + (row & 15); }
__device__ __forceinline__ float kv_get(const void* cache, int q8, size_t idx, int row, int g, int nk) {
    if (q8 == 0) return __half2float(((const __half*)cache)[idx]);
    return (float)((const int8_t*)cache)[idx] * kv8_scales(cache, q8, nk)[kv8_sidx(row, g, nk)];
}
// 8 bytes into an operand fragment as they are (integers are exact in half precision); the scales are
// applied to the other side of the products.
template <class F>
__device__ __forceinline__ void frag_load8(F& f, const int8_t* p) {
    const unsigned long long w = *(const unsigned long long*)p;
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const __half h = __int2half_rn((int)(signed char)(w >> (8 * e)));
        f.x[e] = h;
        f.x[e + 8] = h;
    }
}
// The scale of a row of 128 values and the values as bytes (see above).
__device__ __forceinline__ float kv8_scale(float amax) { return amax > 0.0f ? amax / 127.0f : 1.0f; }
__device__ __forceinline__ int8_t kv8_byte(float v, float scale) { return (int8_t)max(-127, min(127, (int)rintf(v / scale))); }

// rope_mode: 0 none, 1 consecutive pairs, 2 pairs (t, t + 64). rope = [cos, sin] x 64 per input.
__global__ void k_qkv(const float* __restrict__ y, int ysz, int nq, int nk, int hpg, int koff, int voff,
                      const float* __restrict__ qw, const float* __restrict__ kw, const float* __restrict__ rope, int rope_mode,
                      void* __restrict__ kc, void* __restrict__ vc, __half* __restrict__ qt, int row0, int ring, float eps, int q8) {
    __shared__ float s[128];
    const int per = nq + 2 * nk;
    const int i = blockIdx.x / per, b = blockIdx.x % per, t = threadIdx.x;
    y += (size_t)i * ysz;
    int row = row0 + i;
    if (row >= ring) row -= ring;
    if (b >= nq + nk) {
        const int g = b - nq - nk;
        const float v = y[voff + g * 128 + t];
        if (q8 == 0) {
            ((__half*)vc)[kv_v_idx(row, g, t, nk)] = __float2half(v);
            return;
        }
        s[t] = fabsf(v);
        __syncthreads();
        for (int o = 64; o > 0; o >>= 1) {
            if (t < o) s[t] = fmaxf(s[t], s[t + o]);
            __syncthreads();
        }
        const float sc = kv8_scale(s[0]);
        ((int8_t*)vc)[kv_v_idx(row, g, t, nk)] = kv8_byte(v, sc);
        if (t == 0) ((float*)kv8_scales(vc, q8, nk))[kv8_sidx(row, g, nk)] = sc;
        return;
    }
    const float* src = b < nq ? y + b * 128 : y + koff + (b - nq) * 128;
    const float* w = b < nq ? qw : kw;
    const float v = src[t];
    s[t] = v * v;
    __syncthreads();
    for (int o = 64; o > 0; o >>= 1) {
        if (t < o) s[t] += s[t + o];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(s[0] / 128.0f + eps);
    __syncthreads();
    s[t] = v * inv * w[t];
    __syncthreads();
    float out = s[t];
    if (rope_mode == 1) {
        const float* r = rope + i * 128;
        const float x0 = s[t & ~1], x1 = s[t | 1], c = r[t & ~1], sn = r[t | 1];
        out = (t & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
    } else if (rope_mode == 2) {
        const float* r = rope + i * 128;
        const int j = t & 63;
        const float x0 = s[j], x1 = s[j + 64], c = r[2 * j], sn = r[2 * j + 1];
        out = t < 64 ? x0 * c - x1 * sn : x0 * sn + x1 * c;
    }
    if (b < nq) qt[kv_q_idx(i, b / hpg, t, b % hpg, nk)] = __float2half(out);
    else if (q8 == 0) ((__half*)kc)[kv_k_idx(row, b - nq, t, nk)] = __float2half(out);
    else {
        __syncthreads();
        s[t] = fabsf(out);
        __syncthreads();
        for (int o = 64; o > 0; o >>= 1) {
            if (t < o) s[t] = fmaxf(s[t], s[t + o]);
            __syncthreads();
        }
        const float sc = kv8_scale(s[0]);
        ((int8_t*)kc)[kv_k_idx(row, b - nq, t, nk)] = kv8_byte(out, sc);
        if (t == 0) ((float*)kv8_scales(kc, q8, nk))[kv8_sidx(row, b - nq, nk)] = sc;
    }
}

typedef nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> AccFrag;
// Scores of one tile: S^T[16 heads][16 rows] = Q^T[heads][128] . K^T[128][rows]. q0 / k0: the lane's
// words of the queries and of the tile's keys.
__device__ __forceinline__ void att_scores(AccFrag& fs, const __half* q0, const __half* k0) {
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fq;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fk;
    wmma::fill_fragment(fs, 0.0f);
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        frag_load(fq, q0 + kk * 256);
        frag_load(fk, k0 + kk * 256);
        wmma::mma_sync(fs, fq, fk, fs);
    }
}
// The same over an 8-bit cache: k8 the lane's bytes, sc the scales of the lane's four key rows.
__device__ __forceinline__ void att_scores8(AccFrag& fs, const __half* q0, const int8_t* k8, const float* sc) {
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fq;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fk;
    wmma::fill_fragment(fs, 0.0f);
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        frag_load(fq, q0 + kk * 256);
        frag_load8(fk, k8 + kk * 256);
        wmma::mma_sync(fs, fq, fk, fs);
    }
    // element e is the score of the lane's key row (e & 1) + 2 * (e >> 2)
#pragma unroll
    for (int e = 0; e < 8; e++) fs.x[e] *= sc[(e & 1) + 2 * (e >> 2)];
}
// Running maximum of the lane's two heads (m) over the tile's visible scores; when it rises, what was
// accumulated so far (weight sums accl, value sums acc) is scaled down to the new reference.
__device__ __forceinline__ void att_raise_max(float* m, AccFrag& accl, AccFrag* acc, const AccFrag& fs, const bool* val, const bool* hv, float scale) {
    float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const int h = (e >> 1) & 1, k = (e & 1) + 2 * (e >> 2);
        if (val[k] && hv[h]) mt[h] = fmaxf(mt[h], fs.x[e]);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], 1));
        mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], 2));
        if (mt[h] > m[h]) {
            const float f = m[h] == -INFINITY ? 0.0f : __expf((m[h] - mt[h]) * scale);
            m[h] = mt[h];
#pragma unroll
            for (int e = 0; e < 8; e++)
                if (((e >> 1) & 1) == h) {
                    accl.x[e] *= f;
#pragma unroll
                    for (int dt = 0; dt < 8; dt++) acc[dt].x[e] *= f;
                }
        }
    }
}
// grid (groups of ig inputs, nparts * nk); a block has one warp per input, all going through the same
// key/value rows at the same pace, so the rows are fetched once per block and the other warps find them
// in the multiprocessor's cache. The weight sums come from one more product, with a matrix of ones.
template <int Q8>
__global__ void k_att_part(const void* __restrict__ kcv, const void* __restrict__ vcv, const __half* __restrict__ qt,
                           float* __restrict__ R, AttnArgs a, int q8) {
    using namespace nvcuda;
    const __half* kc = (const __half*)kcv;
    const __half* vc = (const __half*)vcv;
    const int8_t* kc8 = (const int8_t*)kcv;
    const int8_t* vc8 = (const int8_t*)vcv;
    const float* ksc = kv8_scales(kcv, q8, a.nk);
    const float* vsc = kv8_scales(vcv, q8, a.nk);
    const int lane = threadIdx.x & 31;
    const int part = blockIdx.y / a.nk, g = blockIdx.y % a.nk;
    const int hrow = lane >> 2, c0 = 2 * (lane & 3);
    // this lane holds heads hrow and hrow + 8 (element e: head hrow + 8 * ((e >> 1) & 1)) and, of a tile's
    // 16 rows, rows c0 + (e & 1) + 8 * (e >> 2)
    const bool hv[2] = {hrow < a.hpg, hrow + 8 < a.hpg};
    const bool all[4] = {true, true, true, true};
    const int t_end = min(a.tiles, (part + 1) * a.atp);
    const int il = blockIdx.x * a.ig + (threadIdx.x >> 5);
    if (il >= a.nl) return;
    const int i = a.i0 + il;
    AccFrag fs, acc[8], accl;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fp, fps;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv, fone;
#pragma unroll
    for (int dt = 0; dt < 8; dt++) wmma::fill_fragment(acc[dt], 0.0f);
    wmma::fill_fragment(accl, 0.0f);
    wmma::fill_fragment(fone, __float2half(1.0f));
    float m[2] = {-INFINITY, -INFINITY};
    const __half* q0 = qt + (((size_t)i * a.nk + g) * 256 + lane) * 8;
    // rows 16 tile .. 16 tile + 15 are all visible to a causal input at position p >= 16 tile + 15
    const int p = a.pos0 + i;
    const bool plain = a.swa == 0 && a.end == 0 && a.hpg == 16;
    for (int tile = part * a.atp; tile < t_end; tile++) {
        const size_t base = (((size_t)tile * a.nk + g) * 256 + lane) * 8;
        // 8-bit caches: the scales of the lane's four rows c0, c0 + 1, c0 + 8, c0 + 9. The value scales go
        // into the weights (times 127, taken out again at the end, to keep them away from the small end
        // of half precision); the weight sums use the plain weights.
        float sk[4], sv[4];
        if (Q8) {
            const size_t so = ((size_t)tile * a.nk + g) * 16 + c0;
            const float2 k0 = *(const float2*)(ksc + so), k1 = *(const float2*)(ksc + so + 8);
            const float2 v0 = *(const float2*)(vsc + so), v1 = *(const float2*)(vsc + so + 8);
            sk[0] = k0.x; sk[1] = k0.y; sk[2] = k1.x; sk[3] = k1.y;
            sv[0] = v0.x * 127.0f; sv[1] = v0.y * 127.0f; sv[2] = v1.x * 127.0f; sv[3] = v1.y * 127.0f;
        }
        if (plain && tile * 16 + 15 <= p && tile * 16 >= a.floor && (tile * 16 + 15 < a.h0 || tile * 16 >= a.h1)) {
            if (Q8) att_scores8(fs, q0, kc8 + base, sk);
            else att_scores(fs, q0, kc + base);
            bool up = false;
#pragma unroll
            for (int e = 0; e < 8; e++) up |= fs.x[e] > m[(e >> 1) & 1];
            if (__any_sync(0xffffffffu, up)) att_raise_max(m, accl, acc, fs, all, all, a.scale);
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const float pe = __expf((fs.x[e] - m[(e >> 1) & 1]) * a.scale);
                const __half hp = __float2half(pe);
                fp.x[e] = hp;
                fp.x[e + 8] = hp;
                if (Q8) {
                    const __half hs = __float2half(pe * sv[(e & 1) + 2 * (e >> 2)]);
                    fps.x[e] = hs;
                    fps.x[e + 8] = hs;
                }
            }
        } else {
            bool val[4];
#pragma unroll
            for (int k = 0; k < 4; k++) val[k] = att_valid(a, i, tile * 16 + c0 + (k & 1) + 8 * (k >> 1));
            if (!__any_sync(0xffffffffu, val[0] | val[1] | val[2] | val[3])) continue;
            if (Q8) att_scores8(fs, q0, kc8 + base, sk);
            else att_scores(fs, q0, kc + base);
            att_raise_max(m, accl, acc, fs, val, hv, a.scale);
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const int h = (e >> 1) & 1, k = (e & 1) + 2 * (e >> 2);
                const float pe = (val[k] && hv[h]) ? __expf((fs.x[e] - m[h]) * a.scale) : 0.0f;
                const __half hp = __float2half(pe);
                fp.x[e] = hp;
                fp.x[e + 8] = hp;
                if (Q8) {
                    const __half hs = __float2half(pe * sv[k]);
                    fps.x[e] = hs;
                    fps.x[e + 8] = hs;
                }
            }
        }
#pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            if (Q8) {
                frag_load8(fv, vc8 + base + dt * 256);
                wmma::mma_sync(acc[dt], fps, fv, acc[dt]);
            } else {
                frag_load(fv, vc + base + dt * 256);
                wmma::mma_sync(acc[dt], fp, fv, acc[dt]);
            }
        }
        wmma::mma_sync(accl, fp, fone, accl);
    }
    float* Rr = R + (((size_t)il * a.nk + g) * a.nparts + part) * AREC;
#pragma unroll
    for (int dt = 0; dt < 8; dt++)
#pragma unroll
        for (int e = 0; e < 8; e++)
            Rr[(hrow + 8 * ((e >> 1) & 1)) * 128 + dt * 16 + c0 + (e & 1) + 8 * (e >> 2)] = Q8 ? acc[dt].x[e] * (1.0f / 127.0f) : acc[dt].x[e];
    if ((lane & 3) == 0) {
        // every column of accl holds the head's weight sum
        Rr[2048 + hrow] = m[0];
        Rr[2048 + hrow + 8] = m[1];
        Rr[2064 + hrow] = accl.x[0];
        Rr[2064 + hrow + 8] = accl.x[2];
    }
}

// grid (nk * hpg, inputs of this launch), 128 threads: one per output dimension of a head.
__global__ void k_att_comb(const float* __restrict__ R, const float* __restrict__ y, float* __restrict__ out, AttnArgs a) {
    const int t = threadIdx.x, il = blockIdx.y, i = a.i0 + il;
    const int g = blockIdx.x / a.hpg, h = blockIdx.x % a.hpg;
    const float* Rr = R + ((size_t)il * a.nk + g) * a.nparts * AREC;
    float M = -INFINITY;
    for (int p = 0; p < a.nparts; p++) M = fmaxf(M, Rr[(size_t)p * AREC + 2048 + h]);
    float o = 0.0f, L = 0.0f;
    for (int p = 0; p < a.nparts; p++) {
        const float* r = Rr + (size_t)p * AREC;
        const float mp = r[2048 + h];
        if (mp == -INFINITY) continue;
        const float w = __expf((mp - M) * a.scale);
        o += w * r[h * 128 + t];
        L += w * r[2064 + h];
    }
    float v = o / L;
    const int oi = (g * a.hpg + h) * 128 + t;
    if (a.gate) v *= y[(size_t)i * a.ysz + 4096 + oi];
    out[(size_t)i * a.nk * a.hpg * 128 + oi] = v;
}

// ok[0] stays 1 when the register orders of the 16x16x16 half-precision product are the ones the attention
// kernels and the cache layout assume (CUDA leaves them unspecified): for lane = 4 gid + tig, element e,
//   A and accumulator: row gid + 8 e1, column 2 tig + e0 + 8 e2
//   B:                 row 2 tig + e0 + 8 e1, column gid + 8 e2
// with elements 8..15 of A and B repeating 0..7.
__global__ void k_frag_probe(int* ok) {
    using namespace nvcuda;
    __shared__ __align__(32) __half T[256];
    __shared__ __align__(32) float F[256];
    const int lane = threadIdx.x, gid = lane >> 2, tig = lane & 3;
    for (int i = lane; i < 256; i += 32) {
        T[i] = __float2half((float)i);
        F[i] = (float)i;
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::load_matrix_sync(fa, T, 16);
    wmma::load_matrix_sync(fb, T, 16);
    wmma::load_matrix_sync(fc, F, 16, wmma::mem_row_major);
    bool good = fa.num_elements == 16 && fb.num_elements == 16 && fc.num_elements == 8;
    for (int e = 0; e < 8 && good; e++) {
        const int e0 = e & 1, e1 = (e >> 1) & 1, e2 = e >> 2;
        const int wa = (gid + 8 * e1) * 16 + 2 * tig + e0 + 8 * e2;
        const int wb = (2 * tig + e0 + 8 * e1) * 16 + gid + 8 * e2;
        good = (int)__half2float(fa.x[e]) == wa && (int)__half2float(fa.x[e + 8]) == wa && (int)fc.x[e] == wa &&
               (int)__half2float(fb.x[e]) == wb && (int)__half2float(fb.x[e + 8]) == wb;
    }
    if (!good) ok[0] = 0;
}
// Rows [row0, row0 + n) of a cache between its tile layout and plain rows buf[n][nk * 128]
// (which: 0 keys, 1 values; to_rows: 1 cache -> buf, 0 buf -> cache). For saving and restoring caches.
__global__ void k_kv_rows(void* __restrict__ cachev, __half* __restrict__ buf, int which, int to_rows, int nk, int row0, int q8) {
    const int r = blockIdx.x, w = nk * 128;
    if (q8 > 0) {
        // 8-bit cache, nk * 128 = blockDim.x threads: one per element
        __shared__ float s[256];
        const int j = threadIdx.x, g = j >> 7, t = j & 127;
        const size_t ci = which ? kv_v_idx(row0 + r, g, t, nk) : kv_k_idx(row0 + r, g, t, nk);
        float* sc = (float*)kv8_scales(cachev, q8, nk) + kv8_sidx(row0 + r, g, nk);
        if (to_rows) {
            buf[(size_t)r * w + j] = __float2half((float)((int8_t*)cachev)[ci] * *sc);
            return;
        }
        const float v = __half2float(buf[(size_t)r * w + j]);
        s[j] = fabsf(v);
        __syncthreads();
        for (int o = 64; o > 0; o >>= 1) {
            if (t < o) s[j] = fmaxf(s[j], s[j + o]);
            __syncthreads();
        }
        const float scale = kv8_scale(s[g * 128]);
        ((int8_t*)cachev)[ci] = kv8_byte(v, scale);
        if (t == 0) *sc = scale;
        return;
    }
    __half* cache = (__half*)cachev;
    for (int j = threadIdx.x; j < w; j += blockDim.x) {
        const int g = j >> 7, t = j & 127;
        const size_t ci = which ? kv_v_idx(row0 + r, g, t, nk) : kv_k_idx(row0 + r, g, t, nk);
        if (to_rows) buf[(size_t)r * w + j] = cache[ci];
        else cache[ci] = buf[(size_t)r * w + j];
    }
}

// ---------------------------------------------------------------------------
// Drafter kernels
// ---------------------------------------------------------------------------
// f32 [nb][n] -> half, transposed [n][16] (the input layout of k_h_gemm).
__global__ void k_f2h_t(const float* __restrict__ x, __half* __restrict__ xt, int n) {
    const int tok = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) xt[(size_t)j * 16 + tok] = __float2half(x[(size_t)tok * n + j]);
}

// y[b][rows] = W[rows][cols] x, W in half precision, x as written by k_f2h_t, up to 16 inputs.
// Tensor cores, no unpacking: a block owns 16 rows, its HSEG warps each take a slice of the columns.
// W is stored tile by tile ([rows / 16][cols / 16][16][16], see dev_f16_tiled), so a warp reads one contiguous run.
#define HSEG 8
__global__ void k_h_gemm(const __half* __restrict__ W, const __half* __restrict__ xt, float* __restrict__ y, int rows, int cols, int nb) {
    using namespace nvcuda;
    __shared__ __align__(32) float C[HSEG][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nt = cols >> 4;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    const __half* w0 = W + (size_t)blockIdx.x * 16 * cols;
    const int e = (warp + 1) * nt / HSEG;
    for (int k = warp * nt / HSEG; k < e; k++) {
        wmma::load_matrix_sync(fa, w0 + (size_t)k * 256, 16);
        wmma::load_matrix_sync(fb, xt + (size_t)k * 256, 16);
        wmma::mma_sync(fc, fa, fb, fc);
    }
    wmma::store_matrix_sync(C[warp], fc, 16, wmma::mem_row_major);
    __syncthreads();
    if (warp) return;
    for (int i = lane; i < 256; i += 32) {
        const int r = i >> 4, tok = i & 15;
        if (tok < nb) {
            float v = 0.0f;
#pragma unroll
            for (int ww = 0; ww < HSEG; ww++) v += C[ww][i];
            y[(size_t)tok * rows + blockIdx.x * 16 + r] = v;
        }
    }
}

// DFlash-2 dynamic convolution along the block (kernel 2, left padded):
// out[t][d] = sum_tap (dyn[t][d/gs + G*tap + 2G*side] + base[d + n*(tap + 2*side)]) * in[t - tap][d]
// add = 1 accumulates into out.
__global__ void k_dconv(const float* __restrict__ in, const float* __restrict__ dyn, const float* __restrict__ base,
                        float* __restrict__ out, int side, int add, int n, int gs) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    const int G = n / gs, g = d / gs;
    const float* dy = dyn + (size_t)t * 4 * G + 2 * G * side;
    const float* bs = base + (size_t)n * 2 * side;
    float v = (dy[g] + bs[d]) * in[(size_t)t * n + d];
    if (t > 0) v += (dy[G + g] + bs[n + d]) * in[(size_t)(t - 1) * n + d];
    if (add) out[(size_t)t * n + d] += v;
    else out[(size_t)t * n + d] = v;
}

// Pairwise selector term of the drafter for every pair of candidates of neighbouring positions:
// out[i - 1][a][b] = sum_r succ[ids[i][b]][r] * (pred[p][r] * gate[i][r]), p = ids[i - 1][a] (i == 1: `last`).
// pred, succ: bf16 rows of `rank`. One thread per pair, summed in index order without contraction, so the
// values are the ones the walk used to compute on the CPU from the model file.
__global__ void k_pair(const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, const float* __restrict__ gate,
                       const int* __restrict__ ids, int last, float* __restrict__ out, int k, int rank) {
    const int i = blockIdx.x + 1, a = threadIdx.x / k, b = threadIdx.x % k;
    const uint16_t* pe = pred + (size_t)(i == 1 ? last : ids[(i - 1) * k + a]) * rank;
    const uint16_t* se = succ + (size_t)ids[i * k + b] * rank;
    const float* g = gate + (size_t)i * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; r++)
        acc = __fadd_rn(acc, __fmul_rn(__uint_as_float((uint32_t)se[r] << 16), __fmul_rn(__uint_as_float((uint32_t)pe[r] << 16), g[r])));
    out[((size_t)(i - 1) * k + a) * k + b] = acc;
}
// Top-k of each row of l[nb][nv], descending; ties go to the lower index. Two stages so the scan uses the
// whole GPU: the top k of every chunk of TKC values, then the top k among a row's chunk winners.
// k_topk: block (c, row) scans values [c * chunk, (c + 1) * chunk) of the row's n (k rounds of arg-max
// over T threads) and writes k (id, value) pairs at slot row * gridDim.x + c. idx: ids of the values
// (null: their index).
#define TKC 4096
template <int T>
__global__ void k_topk(const float* __restrict__ v, const int* __restrict__ idx, int* __restrict__ oi, float* __restrict__ ov,
                       int n, int chunk, int k) {
    __shared__ float bv[T];
    __shared__ int bi[T];
    const int t = threadIdx.x, c = blockIdx.x;
    v += (size_t)blockIdx.y * n;
    if (idx) idx += (size_t)blockIdx.y * n;
    const int j0 = c * chunk, j1 = min(n, j0 + chunk);
    const size_t o = ((size_t)blockIdx.y * gridDim.x + c) * k;
    float pv = INFINITY;
    int pid = -1;
    for (int r = 0; r < k; r++) {
        float best = -INFINITY;
        int id = 0x7fffffff;
        for (int j = j0 + t; j < j1; j += T) {
            const float x = v[j];
            const int xi = idx ? idx[j] : j;
            const bool after_prev = x < pv || (x == pv && xi > pid);
            const bool better = x > best || (x == best && xi < id);
            if (after_prev && better) {
                best = x;
                id = xi;
            }
        }
        bv[t] = best;
        bi[t] = id;
        __syncthreads();
        for (int s = T / 2; s > 0; s >>= 1) {
            if (t < s && (bv[t + s] > bv[t] || (bv[t + s] == bv[t] && bi[t + s] < bi[t]))) {
                bv[t] = bv[t + s];
                bi[t] = bi[t + s];
            }
            __syncthreads();
        }
        pv = bv[0];
        pid = bi[0];
        if (t == 0) {
            oi[o + r] = pid;
            ov[o + r] = pv;
        }
        __syncthreads();
    }
}
// feat[i][k][n] = x[i][n]
__global__ void k_feat(const float* __restrict__ x, float* __restrict__ feat, int k, int nk, int n) {
    const int i = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < n) feat[((size_t)i * nk + k) * n + d] = x[(size_t)i * n + d];
}

__global__ void k_copy32(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] = src[j];
}

static int g_qmode = 0; // 0: f32 activations, 1: int8 one scale per vector, 2: int8 scale per 32

extern "C" {

int ms_err() { return g_err; }
int ms_init(size_t* free_b, size_t* total_b) {
    CK(cudaSetDevice(0));
    CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
    CK(cudaMemGetInfo(free_b, total_b));
    return g_err;
}
void ms_mem(size_t* free_b, size_t* total_b) { CK(cudaMemGetInfo(free_b, total_b)); }
void* ms_alloc(size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    return p;
}
void* ms_alloc_host(size_t bytes) {
    void* p = nullptr;
    CK(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
    return p;
}
void ms_zero(void* p, size_t bytes) { CK(cudaMemset(p, 0, bytes)); }
void ms_upload(void* dst, const void* src, size_t bytes) { CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); }
void ms_upload_async(void* dst, const void* src_pinned, size_t bytes) { CK(cudaMemcpyAsync(dst, src_pinned, bytes, cudaMemcpyHostToDevice, 0)); }
void ms_download(void* dst, const void* src, size_t bytes) { CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); }
void ms_copy(void* dst, const void* src, size_t bytes) { CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0)); }
void ms_sync() { CK(cudaDeviceSynchronize()); }
void ms_set_qmode(int m) { g_qmode = m; }

static int g_imma_min = 0; // 0: integer tensor-core kernel off
// Probe the register layout of the integer MMA and enable k_q4k_imma for passes of at least `min_nb`
// inputs (0: off). Returns 1 when it is in use.
int ms_imma_setup(int min_nb) {
    g_imma_min = 0;
    if (min_nb <= 0) return 0;
    int* ok = nullptr;
    CK(cudaMalloc(&ok, sizeof(int)));
    int one = 1, res = 0;
    CK(cudaMemcpy(ok, &one, sizeof(int), cudaMemcpyHostToDevice));
    k_imma_probe<<<1, 32>>>(ok);
    CK(cudaMemcpy(&res, ok, sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaFree(ok));
    if (res && !g_xt) CK(cudaMalloc(&g_xt, (size_t)64 * XT_COLS));
    if (res && !g_xg) CK(cudaMalloc(&g_xg, (size_t)64 * XT_COLS / 8));
    if (res) g_imma_min = min_nb;
    return res;
}
static int g_imma_spw = 0; // 0: by pass size
static int g_q2_nt = 8;
void ms_set_q2_nt(int n) { g_q2_nt = n; }
void ms_set_imma_seg(int n) { g_imma_spw = n == 8 ? 2 : n == 16 ? 1 : 0; }
// Integer tensor-core path; returns 0 when it does not apply.
int ms_igemm(const uint8_t* nib, const uint8_t* meta, const int8_t* xi, const float* xs,
             float* y, int rows, int cols, int act, int nb, int bits) {
    if (g_qmode != 1 || !g_imma_min || nb < g_imma_min || (rows & 15) || (cols & 255) || !g_xt || cols > XT_COLS) return 0;
#define GO(SPW, NT) k_q4k_imma<SPW, NT><<<rows / 16, NSEG / SPW * 32>>>(nib, meta, g_xt, xs, y, rows, cols, act, nb, cols >> 4)
    if (bits == 2) {
        const int spw2 = g_imma_spw ? g_imma_spw : 2;
#define GO2(SPW, NT) k_q2k_imma<SPW, NT><<<rows / 16, NSEG / SPW * 32>>>(nib, meta, g_xt, g_xg, xs, y, rows, cols, act, nb, cols >> 4)
        // one tile at a time is the fastest shape at every size here (1 input 0.086 ms against 0.091)
        if (g_q2_nt == 1 && nb <= 8) {
            if (spw2 == 2) GO2(2, 1);
            else GO2(1, 1);
        } else GO2(2, 8);
#undef GO2
        CK(cudaGetLastError());
        return 1;
    }
    // same sums whatever the shape; these are the fastest measured for each size
    const int spw = g_imma_spw ? g_imma_spw : (nb == 1 ? 1 : 2);
    if (nb <= 8) {
        if (spw == 2) GO(2, 1);
        else GO(1, 1);
    } else {
        // 9..64 inputs: one tile at a time. It streams the activations better than four tiles at once
        // and is also faster than two at once (16-token pass 42.5 -> 39.2 ms)
        GO(2, 8);
    }
#undef GO
    CK(cudaGetLastError());
    return 1;
}
// nb inputs. xi == null: only xf is written (plain normalisation). g: optional SwiGLU gate (x * silu(g)).
void ms_prep(const float* x, const float* g, const float* w, int norm, float eps, float* xf, int8_t* xi, float* sxf, float* sxi,
             float* xs, float* gmax, int n, int nb) {
    k_prep<<<nb, 1024>>>(x, g, w, norm, eps, xf, xi ? gmax : nullptr, n);
    if (!xi) return;
    k_quant<<<dim3(((n >> 5) + 7) / 8, nb), 256>>>(xf, gmax, xi, sxf, sxi, xs, g_qmode ? g_qmode : 2, n, g_qmode == 1 && !(n & 255) && n <= XT_COLS ? g_xt : nullptr,
                                                     g_qmode == 1 && !(n & 255) && n <= XT_COLS ? g_xg : nullptr);
}
// The inputs are the buffers ms_prep wrote (xf/sxf used in f32 mode, xi/sxq/xs in int8 modes).
void ms_gemv(const uint8_t* nib, const uint8_t* meta, const uint8_t* nib2, const uint8_t* meta2,
             const float* xf, const int8_t* xi, const float* sxf, const float* sxi, const float* xs,
             float* y, int rows, int cols, int act, int nb) {
    const int wpb = 4;
    const int blocks = (rows / 2 + wpb - 1) / wpb;
    const int nsx = cols >> 5;
#define GO(I8, NB, X, SX)                                                                                  \
    k_q4k_gemv<I8, NB><<<blocks, wpb * 32>>>(nib, meta, nib2, meta2, X, SX, xs + (size_t)b0 * nsx, y + (size_t)b0 * rows, rows, cols, act, n)
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int n = nb - b0 < 8 ? nb - b0 : 8;
        if (g_qmode) {
            const int8_t* x = xi + (size_t)b0 * cols;
            const float* sx = sxi + (size_t)b0 * nsx;
            if (n == 1) GO(true, 1, x, sx);
            else if (n <= 4) GO(true, 4, x, sx);
            else GO(true, 8, x, sx);
        } else {
            const float* x = xf + (size_t)b0 * cols;
            const float* sx = sxf + (size_t)b0 * nsx;
            if (n == 1) GO(false, 1, x, sx);
            else if (n <= 4) GO(false, 4, x, sx);
            else GO(false, 8, x, sx);
        }
    }
#undef GO
    CK(cudaGetLastError());
}
void ms_postnorm_add(const float* upd, const float* w, float* res, int n, float eps, int nb) { k_postnorm_add<<<nb, 1024>>>(upd, w, res, n, eps); }
// See k_qkv. nb inputs.
void ms_qkv(const float* y, int ysz, int nq, int nk, int hpg, int koff, int voff, const float* qw, const float* kw,
            const float* rope, int rope_mode, void* kc, void* vc, __half* qt, int row0, int ring, float eps, int nb, int q8) {
    k_qkv<<<(nq + 2 * nk) * nb, 128>>>(y, ysz, nq, nk, hpg, koff, voff, qw, kw, rope, rope_mode, kc, vc, qt, row0, ring, eps, q8);
}
static int g_att_h0 = 0, g_att_h1 = 0;
void ms_set_hole(int h0, int h1) {
    g_att_h0 = h0;
    g_att_h1 = h1;
}
static int g_att_ig = 0, g_att_step = 64; // tuning: inputs per block (0: by history length), inputs per launch
void ms_set_att(int ig, int step) {
    g_att_ig = ig;
    if (step > 0) g_att_step = step;
}
// Attention of nb inputs at positions pos0.. over the cache. R: scratch of rcap floats for the part
// records (inputs are processed as many at a time as fit). out: [nb][nk * hpg][128].
void ms_attn(const __half* qt, const void* kc, const void* vc, float* R, size_t rcap, const float* y, float* out,
             int pos0, int nb, int swa, int end, int ring, int nk, int hpg, int ysz, int gate, float scale, int atp, int floor, int q8) {
    const int last = (end > 0 ? end : pos0 + nb) - 1;
    const int rows = last + 1 < ring ? last + 1 : ring;
    const int tiles = (rows + 15) / 16, nparts = (tiles + atp - 1) / atp;
    const size_t per = (size_t)nk * nparts * AREC;
    int step = (int)(rcap / per);
    if (step < 1) {
        if (!g_err) fprintf(stderr, "attention scratch too small\n");
        g_err = 1;
        return;
    }
    if (step > g_att_step) step = g_att_step;
    // eight inputs (warps) per block measured fastest: more of them share each fetched row
    const int ig = g_att_ig > 0 ? g_att_ig : 8;
    for (int i0 = 0; i0 < nb; i0 += step) {
        const int n = nb - i0 < step ? nb - i0 : step;
        AttnArgs a = {pos0, nb, swa, end, ring, nk, hpg, tiles, ysz, gate, scale, i0, nparts, atp, floor, n, ig, g_att_h0, g_att_h1};
        if (q8 > 0) k_att_part<1><<<dim3((n + ig - 1) / ig, nparts * nk), 32 * ig>>>(kc, vc, qt, R, a, q8);
        else k_att_part<0><<<dim3((n + ig - 1) / ig, nparts * nk), 32 * ig>>>(kc, vc, qt, R, a, 0);
        k_att_comb<<<dim3(nk * hpg, n), 128>>>(R, y, out, a);
    }
    CK(cudaGetLastError());
}
// Diagnostic: the scaled scores of input i against rows 0..rows-1, out[head][row] (nk * hpg heads).
__global__ void k_att_dump(const void* __restrict__ kc, const __half* __restrict__ qt, float* __restrict__ out, int i, int nk, int hpg, int rows, float scale, int q8) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int g = 0; g < nk; g++)
        for (int h = 0; h < hpg; h++) {
            float d = 0.0f;
            for (int t = 0; t < 128; t++) d += __half2float(qt[kv_q_idx(i, g, t, h, nk)]) * kv_get(kc, q8, kv_k_idx(row, g, t, nk), row, g, nk);
            out[(size_t)(g * hpg + h) * rows + row] = d * scale;
        }
}
// Diagnostic: attention output of input i from the scores of k_att_dump, in double precision. One block per
// head, one thread per dimension. ref[head][128]; the gate is applied like in k_att_comb.
__global__ void k_att_ref(const float* __restrict__ sc, const void* __restrict__ vc, const float* __restrict__ y, float* __restrict__ ref,
                          int i, int nk, int hpg, int rows, int ysz, int gate, int q8) {
    const int hh = blockIdx.x, g = hh / hpg, t = threadIdx.x;
    const float* s = sc + (size_t)hh * rows;
    float m = -INFINITY;
    for (int r = 0; r < rows; r++) m = fmaxf(m, s[r]);
    double L = 0.0, o = 0.0;
    for (int r = 0; r < rows; r++) {
        const double w = exp((double)s[r] - (double)m);
        L += w;
        o += w * (double)kv_get(vc, q8, kv_v_idx(r, g, t, nk), r, g, nk);
    }
    float v = (float)(o / L);
    if (gate) v *= y[(size_t)i * ysz + 4096 + hh * 128 + t];
    ref[hh * 128 + t] = v;
}
void ms_att_ref(const float* sc, const void* vc, const float* y, float* ref, int i, int nk, int hpg, int rows, int ysz, int gate, int q8) {
    k_att_ref<<<nk * hpg, 128>>>(sc, vc, y, ref, i, nk, hpg, rows, ysz, gate, q8);
    CK(cudaGetLastError());
}
void ms_att_dump(const void* kc, const __half* qt, float* out, int i, int nk, int hpg, int rows, float scale, int q8) {
    k_att_dump<<<(rows + 255) / 256, 256>>>(kc, qt, out, i, nk, hpg, rows, scale, q8);
    CK(cudaGetLastError());
}
void ms_kv_rows(void* cache, __half* buf, int which, int to_rows, int nk, int row0, int n, int q8) {
    if (n > 0) k_kv_rows<<<n, 256>>>(cache, buf, which, to_rows, nk, row0, q8);
    CK(cudaGetLastError());
}
// Benchmark: global attention of nb inputs at the end of a history of `rows` rows over random caches.
__global__ void k_fill_half(__half* p, size_t n, unsigned seed) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = (unsigned)i * 2654435761u + seed;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    p[i] = __float2half(((float)(x & 0xffff) / 32768.0f - 1.0f) * 1.7f);
}
// `--gemmbench`: the integer weight kernel alone on one matrix, with the ablations of k_q4k_imma.
static int g_bench_nt = 0;
void ms_gemm_bench(int rows, int cols, int nb, int reps) {
    g_bench_nt = getenv("MUSE_BENCH_NT") ? atoi(getenv("MUSE_BENCH_NT")) : 0;
    const int nsb = cols >> 8;
    const size_t wn = (size_t)rows / 16 * nsb * 32 * 64, mn = (size_t)rows / 16 * nsb * 320;
    uint8_t *nib, *meta; int8_t* xt; float *xs, *y;
    CK(cudaMalloc(&nib, wn)); CK(cudaMalloc(&meta, mn)); const int pad = getenv("MUSE_BENCH_PAD") ? atoi(getenv("MUSE_BENCH_PAD")) : 0;
    CK(cudaMalloc(&xt, (size_t)64 * (cols + pad)));
    CK(cudaMalloc(&xs, (size_t)64 * (cols >> 5) * 4)); CK(cudaMalloc(&y, (size_t)64 * rows * 4));
    if (g_err) return;
    CK(cudaMemset(nib, 0x35, wn)); CK(cudaMemset(meta, 0x11, mn)); CK(cudaMemset(xt, 3, (size_t)64 * (cols + pad))); CK(cudaMemset(xs, 0, (size_t)64 * (cols >> 5) * 4));
    printf("gemmbench %d x %d, %d inputs (%.0f MB weights+meta):", rows, cols, nb, (wn + mn) * 1e-6);
    for (int abl : {0, 32, 64, 1, 8, 40, 72, 9}) {
        double best = 1e9;
        for (int r = 0; r < reps + 1; r++) {
            CK(cudaDeviceSynchronize());
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
#define GB(SPW, NT, A) k_q4k_imma<SPW, NT, A><<<rows / 16, NSEG / SPW * 32>>>(nib, meta, xt, xs, y, rows, cols, 0, nb, (cols + pad) >> 4)
#define GA(SPW, NT) { switch (abl) { case 0: GB(SPW, NT, 0); break; case 1: GB(SPW, NT, 1); break; case 32: GB(SPW, NT, 32); break; case 64: GB(SPW, NT, 64); break; case 40: GB(SPW, NT, 40); break; \
                case 8: GB(SPW, NT, 8); break; case 9: GB(SPW, NT, 9); break; default: GB(SPW, NT, 72); } }
            if (g_bench_nt == 4) GA(2, 4) else if (g_bench_nt == 8) GA(2, 8) else if (nb == 1) GA(1, 1) else if (nb <= 8) GA(2, 1) else if (nb <= 16) GA(2, 2) else if (nb <= 32) GA(2, 4) else GA(2, 8)
#undef GA
#undef GB
            CK(cudaDeviceSynchronize());
            clock_gettime(CLOCK_MONOTONIC, &t1);
            const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
            if (r > 0 && ms < best) best = ms;
        }
        printf("  %s%s%s%s %.3f", abl == 0 ? "real" : "", abl & 1 ? "act0 " : abl & 32 ? "act1/2 " : abl & 64 ? "act1/4 " : "", "", abl & 8 ? "nomin" : "", best);
    }
    printf("\n");
    {
        // the 2-bit kernel on the same shape (half the weight bytes), in each of its shapes
        int8_t* xg;
        CK(cudaMalloc(&xg, (size_t)64 * cols / 8)); CK(cudaMemset(xg, 1, (size_t)64 * cols / 8));
        printf("  2-bit kernel (%.0f MB):", (wn / 2 + mn) * 1e-6);
        for (int nt : {1, 2, 4, 8}) {
            if (nt * 8 < nb && nt != 8) continue;
            double best = 1e9;
            for (int r = 0; r < reps + 1; r++) {
                CK(cudaDeviceSynchronize());
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
#define G2(SPW, NT) k_q2k_imma<SPW, NT><<<rows / 16, NSEG / SPW * 32>>>(nib, meta, xt, xg, xs, y, rows, cols, 0, nb, cols >> 4)
                if (nt == 1) G2(2, 1); else if (nt == 2) G2(2, 2); else if (nt == 4) G2(2, 4); else G2(2, 8);
#undef G2
                CK(cudaDeviceSynchronize());
                clock_gettime(CLOCK_MONOTONIC, &t1);
                const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
                if (r > 0 && ms < best) best = ms;
            }
            printf("  NT=%d %.3f", nt, best);
        }
        printf("\n");
        cudaFree(xg);
    }
    cudaFree(nib); cudaFree(meta); cudaFree(xt); cudaFree(xs); cudaFree(y);
}
void ms_att_bench(int rows, int nb, int atp, int var, int reps) {
    const int nk = 2, hpg = 16;
    rows = (rows + 15) / 16 * 16;
    const size_t kn = (size_t)rows * nk * 128, qn = (size_t)nb * nk * 2048;
    const int tiles = rows / 16, nparts = (tiles + atp - 1) / atp;
    const size_t rcap = (size_t)64 * nk * nparts * AREC;
    __half *kc, *vc, *qt; float *R, *out;
    CK(cudaMalloc(&kc, kn * 2)); CK(cudaMalloc(&vc, kn * 2)); CK(cudaMalloc(&qt, qn * 2));
    CK(cudaMalloc(&R, rcap * 4)); CK(cudaMalloc(&out, (size_t)nb * 4096 * 4));
    if (g_err) return;
    k_fill_half<<<(unsigned)((kn + 255) / 256), 256>>>(kc, kn, 1);
    k_fill_half<<<(unsigned)((kn + 255) / 256), 256>>>(vc, kn, 2);
    void *k8 = nullptr, *v8 = nullptr;
    const int q8 = var == 1 ? rows : 0;
    if (q8) {
        // the same contents as 8-bit caches, through plain rows
        __half* rb;
        CK(cudaMalloc(&k8, kn + (size_t)rows * nk * 4)); CK(cudaMalloc(&v8, kn + (size_t)rows * nk * 4)); CK(cudaMalloc(&rb, (size_t)4096 * nk * 128 * 2));
        for (int r0 = 0; r0 < rows && !g_err; r0 += 4096) {
            const int n = rows - r0 < 4096 ? rows - r0 : 4096;
            k_kv_rows<<<n, 256>>>(kc, rb, 0, 1, nk, r0, 0); k_kv_rows<<<n, 256>>>(k8, rb, 0, 0, nk, r0, q8);
            k_kv_rows<<<n, 256>>>(vc, rb, 1, 1, nk, r0, 0); k_kv_rows<<<n, 256>>>(v8, rb, 1, 0, nk, r0, q8);
        }
        cudaFree(rb);
    }
    k_fill_half<<<(unsigned)((qn + 255) / 256), 256>>>(qt, qn, 3);
    double best = 1e9;
    for (int r = 0; r < reps + 1; r++) {
        CK(cudaDeviceSynchronize());
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        ms_attn(qt, q8 ? k8 : (void*)kc, q8 ? v8 : (void*)vc, R, rcap, nullptr, out, rows - nb, nb, 0, 0, rows, nk, hpg, 0, 0, 0.0884f, atp, 0, q8);
        CK(cudaDeviceSynchronize());
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        if (r > 0 && ms < best) best = ms;
    }
    float chk[4];
    CK(cudaMemcpy(chk, out + (size_t)(nb - 1) * 4096, 16, cudaMemcpyDeviceToHost));
    const double flops = 2.0 * 2 * (double)rows * nb * 32 * 128;
    printf("attbench rows %d nb %d atp %d var %d: %.2f ms (%.1f TFLOPS) out %.5f %.5f %.5f\n", rows, nb, atp, var, best, flops / best * 1e-9, chk[0], chk[1], chk[2]);
    cudaFree(kc); cudaFree(vc); cudaFree(qt); cudaFree(R); cudaFree(out); cudaFree(k8); cudaFree(v8);
}
// 1 when the tensor-core register order k_att_part relies on holds on this device.
int ms_frag_probe() {
    int* ok = nullptr;
    CK(cudaMalloc(&ok, sizeof(int)));
    int one = 1, res = 0;
    CK(cudaMemcpy(ok, &one, sizeof(int), cudaMemcpyHostToDevice));
    k_frag_probe<<<1, 32>>>(ok);
    CK(cudaMemcpy(&res, ok, sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaFree(ok));
    return res;
}
// W: half [rows][cols], rows and cols multiples of 16; x: f32 [nb][cols]; xt: scratch, cols * 16 halves.
void ms_h_gemm(const __half* W, const float* x, __half* xt, float* y, int rows, int cols, int nb) {
    k_f2h_t<<<dim3((cols + 255) / 256, nb), 256>>>(x, xt, cols);
    k_h_gemm<<<rows / 16, HSEG * 32>>>(W, xt, y, rows, cols, nb);
}
void ms_dconv(const float* in, const float* dyn, const float* base, float* out, int side, int add, int n, int gs, int nb) {
    k_dconv<<<dim3((n + 255) / 256, nb), 256>>>(in, dyn, base, out, side, add, n, gs);
}
void ms_topk(const float* l, int* ids, float* vals, int nv, int k, int nb) {
    static int* ci = nullptr;
    static float* cv = nullptr;
    static size_t cap = 0;
    const int nch = (nv + TKC - 1) / TKC;
    const size_t need = (size_t)nb * nch * k;
    if (need > cap) {
        cudaFree(ci);
        cudaFree(cv);
        cap = need * 2;
        if (cudaMalloc(&ci, cap * 4) != cudaSuccess || cudaMalloc(&cv, cap * 4) != cudaSuccess) { cap = 0; ci = nullptr; cv = nullptr; return; }
    }
    k_topk<256><<<dim3(nch, nb), 256>>>(l, nullptr, ci, cv, nv, TKC, k);
    k_topk<1024><<<dim3(1, nb), 1024>>>(cv, ci, ids, vals, nch * k, nch * k, k);
}
void ms_pair(const uint16_t* pred, const uint16_t* succ, const float* gate, const int* ids, int last, float* out, int k, int rank, int nb) {
    if (nb > 1) k_pair<<<nb - 1, k * k>>>(pred, succ, gate, ids, last, out, k, rank);
}
void ms_feat(const float* x, float* feat, int k, int nk, int n, int nb) { k_feat<<<dim3((n + 255) / 256, nb), 256>>>(x, feat, k, nk, n); }

} // extern "C"

// ---------------------------------------------------------------------------
// Text embedder for chunk retrieval: a BERT encoder (bge-small: 12 layers of 384, 12 heads, f32) run on
// batches of [B windows][T tokens]. Activations are rows x[B * T][d]; products go through cuBLAS, which
// sees a row-major [n][d] array as the column-major d x n matrix X^T.
// ---------------------------------------------------------------------------
#include <cublas_v2.h>

__global__ void k_me_bias(float* __restrict__ y, const float* __restrict__ b, int d, int gelu) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float v = y[i] + b[i % d];
    if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.70710678f));
    y[i] = v;
}
// y = layernorm(y + r) * g + b per row of d (r may be null); one warp per row.
__global__ void k_me_ln(float* __restrict__ y, const float* __restrict__ r, const float* __restrict__ g, const float* __restrict__ b, int d, float eps) {
    float* row = y + (size_t)blockIdx.x * d;
    const float* rr = r ? r + (size_t)blockIdx.x * d : nullptr;
    float s = 0.0f;
    for (int i = threadIdx.x; i < d; i += 32) {
        if (rr) row[i] += rr[i];
        s += row[i];
    }
    const float mean = warp_sum(s) / d;
    float q = 0.0f;
    for (int i = threadIdx.x; i < d; i += 32) q += (row[i] - mean) * (row[i] - mean);
    const float inv = rsqrtf(warp_sum(q) / d + eps);
    for (int i = threadIdx.x; i < d; i += 32) row[i] = (row[i] - mean) * inv * g[i] + b[i];
}
// Softmax over the keys j < len[b] of s[b][i + j * t] (column-major t x t per window), one warp per (b, i).
__global__ void k_me_softmax(float* __restrict__ s, const int* __restrict__ len, int t) {
    const int b = blockIdx.x / t, i = blockIdx.x % t, n = len[b];
    float* p = s + (size_t)b * t * t + i;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += 32) m = fmaxf(m, p[(size_t)j * t]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.0f;
    for (int j = threadIdx.x; j < t; j += 32) {
        const float e = j < n ? expf(p[(size_t)j * t] - m) : 0.0f;
        p[(size_t)j * t] = e;
        sum += e;
    }
    const float inv = 1.0f / warp_sum(sum);
    for (int j = threadIdx.x; j < n; j += 32) p[(size_t)j * t] *= inv;
}

struct MeState {
    cublasHandle_t h = nullptr;
    float *w = nullptr, *x = nullptr, *a = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ff = nullptr, *s = nullptr;
    int* len = nullptr;
    int d = 0, heads = 0, nff = 0;
};
static MeState g_me;
#define CB(x)                                                                 \
    do {                                                                      \
        if ((x) != CUBLAS_STATUS_SUCCESS && !g_err) {                         \
            g_err = 9000;                                                     \
            fprintf(stderr, "cuBLAS error at %s:%d\n", __FILE__, __LINE__);   \
        }                                                                     \
    } while (0)

// y[n][out] = x[n][in] . W^T + b (W as [out][in] rows), optional GELU.
static void me_linear(const float* W, const float* b, const float* x, float* y, int n, int in, int out, int gelu) {
    const float one = 1.0f, zero = 0.0f;
    CB(cublasSgemm(g_me.h, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &one, W, in, x, in, &zero, y, out));
    const size_t tot = (size_t)n * out;
    k_me_bias<<<(unsigned)((tot + 255) / 256), 256>>>(y, b, out, gelu);
}

extern "C" {

// weights: every tensor as f32 in one array; max_n = B * T and max_s = B * T * T of the largest batch.
int me_open(const float* weights, size_t nfloats, int d, int heads, int nff, size_t max_n, size_t max_s, int max_b) {
    MeState& m = g_me;
    m.d = d, m.heads = heads, m.nff = nff;
    CB(cublasCreate(&m.h));
    auto al = [](size_t n) {
        void* p = nullptr;
        CK(cudaMalloc(&p, n * 4));
        return (float*)p;
    };
    m.w = al(nfloats);
    m.x = al(max_n * d), m.a = al(max_n * d), m.q = al(max_n * d), m.k = al(max_n * d), m.v = al(max_n * d);
    m.ff = al(max_n * nff), m.s = al(max_s), m.len = (int*)al(max_b);
    if (!g_err) CK(cudaMemcpy(m.w, weights, nfloats * 4, cudaMemcpyHostToDevice));
    return g_err;
}
void me_close() {
    MeState& m = g_me;
    for (void* p : {(void*)m.w, (void*)m.x, (void*)m.a, (void*)m.q, (void*)m.k, (void*)m.v, (void*)m.ff, (void*)m.s, (void*)m.len}) cudaFree(p);
    if (m.h) cublasDestroy(m.h);
    m = MeState();
}
// x_host[b][t][d]: summed token, position and type embeddings. offs: [ln_g, ln_b] of the embeddings, then
// per layer [qW qb kW kb vW vb oW ob ln1g ln1b iW ib dW db ln2g ln2b] (float offsets into the weights).
// out_host[b][d]: the first token's final state of every window.
int me_run(const size_t* offs, int nl, const float* x_host, const int* lens, int b, int t, float* out_host) {
    MeState& m = g_me;
    const int d = m.d, n = b * t, hd = d / m.heads;
    const float one = 1.0f, zero = 0.0f, sc = 1.0f / sqrtf((float)hd);
    CK(cudaMemcpy(m.x, x_host, (size_t)n * d * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m.len, lens, (size_t)b * 4, cudaMemcpyHostToDevice));
    auto W = [&](size_t i) { return m.w + offs[i]; };
    k_me_ln<<<n, 32>>>(m.x, nullptr, W(0), W(1), d, 1e-12f);
    for (int l = 0; l < nl && !g_err; l++) {
        const size_t o = 2 + (size_t)l * 16;
        me_linear(W(o), W(o + 1), m.x, m.q, n, d, d, 0);
        me_linear(W(o + 2), W(o + 3), m.x, m.k, n, d, d, 0);
        me_linear(W(o + 4), W(o + 5), m.x, m.v, n, d, d, 0);
        for (int h = 0; h < m.heads; h++) {
            // scores[i + j t] = q_i . k_j / sqrt(hd); then out^T = V^T . P^T, written into head h of a
            CB(cublasSgemmStridedBatched(m.h, CUBLAS_OP_T, CUBLAS_OP_N, t, t, hd, &sc, m.q + h * hd, d, (long long)t * d, m.k + h * hd, d, (long long)t * d, &zero, m.s, t, (long long)t * t, b));
            k_me_softmax<<<b * t, 32>>>(m.s, m.len, t);
            CB(cublasSgemmStridedBatched(m.h, CUBLAS_OP_N, CUBLAS_OP_T, hd, t, t, &one, m.v + h * hd, d, (long long)t * d, m.s, t, (long long)t * t, &zero, m.a + h * hd, d, (long long)t * d, b));
        }
        me_linear(W(o + 6), W(o + 7), m.a, m.q, n, d, d, 0);
        k_me_ln<<<n, 32>>>(m.q, m.x, W(o + 8), W(o + 9), d, 1e-12f);
        me_linear(W(o + 10), W(o + 11), m.q, m.ff, n, d, m.nff, 1);
        me_linear(W(o + 12), W(o + 13), m.ff, m.x, n, m.nff, d, 0);
        k_me_ln<<<n, 32>>>(m.x, m.q, W(o + 14), W(o + 15), d, 1e-12f);
    }
    CK(cudaGetLastError());
    for (int i = 0; i < b && !g_err; i++) CK(cudaMemcpy(out_host + (size_t)i * d, m.x + (size_t)i * t * d, (size_t)d * 4, cudaMemcpyDeviceToHost));
    return g_err;
}

} // extern "C"
