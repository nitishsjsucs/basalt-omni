// src/models/minicpmo/kernels/attn.cu - the attention's preparation, the rotary tables and the decode attention's merge
// (basalt/models/minicpmo/kernels.hpp; the chunks in attn_mma.cu).
//
// A warp holds one head row: lane L the dims [4 L, 4 L + 4), so dim i and its rotary partner i + 64 sit in lanes L and
// L + 16. A rotation's cos and sin come from the rotary tables (RopeTab).
#include "basalt/models/minicpmo/kernels.hpp"

#include "attn_split.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::minicpmo {
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim;
constexpr int D = HD / 32;   // a lane's dims of a head row

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("minicpmo ") + what + ": " + cudaGetErrorString(e));
}

void check_shape(const LayerShape& sh) {
    if (!shape_runs(sh)) throw std::invalid_argument("minicpmo attention: unsupported shape");
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ const SegKv& seg_kv(const KvSegs& kv, int row) {
    return kv.c[kv.at.n > 0 ? bk::seg_of(kv.at, row) : 0];
}

// The rotation of a head row held across the warp: lanes 0..15 hold the first half's dims, 16..31 their partners. Dim i
// becomes x_i cos - x_{i+64} sin, its partner x_{i+64} cos + x_i sin, the angle's cos and sin from the tables.
__device__ __forceinline__ void rotate(float (&x)[D], int lane, int pos, const RopeTab& t) {
    float other[D];
#pragma unroll
    for (int i = 0; i < D; ++i) other[i] = __shfl_xor_sync(0xffffffffu, x[i], 16);
    const bool hi = lane >= 16;
    const float2* lo_row = reinterpret_cast<const float2*>(t.lo) + (size_t) (pos & 255) * (HD / 2);
    const float2* hi_row = reinterpret_cast<const float2*>(t.hi) + (size_t) (pos >> 8) * (HD / 2);
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const int d = (lane & 15) * D + i;   // the pair's first dim
        const float2 a = hi_row[d], b = lo_row[d];
        const float c = a.x * b.x - a.y * b.y, s = a.y * b.x + a.x * b.y;
        x[i] = hi ? x[i] * c + other[i] * s : x[i] * c - other[i] * s;
    }
}

// ---- preparation: one warp per (row, item); items are the q heads, then the k heads, then the v heads. A q or k head is
// normed by its weights and rotated; a v head goes to its cell as projected.
__global__ void __launch_bounds__(128) prep_kernel(Prep p, int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * 4 + (threadIdx.x >> 5), r = blockIdx.y;
    const LayerShape& sh = p.sh;
    if (item >= sh.n_head + 2 * sh.n_kv || r >= rows) return;
    const int pos = p.pos[r];
    const SegKv& c = seg_kv(p.kv, r);
    float x[D];
    const float* src;
    const float* w = nullptr;
    int kind;   // 0 q, 1 k, 2 v
    int head;
    if (item < sh.n_head) {
        kind = 0, head = item, src = p.q + (size_t) r * p.ldq + (size_t) head * HD, w = p.q_norm;
    } else if (item < sh.n_head + sh.n_kv) {
        kind = 1, head = item - sh.n_head, src = p.k + (size_t) r * p.ldk + (size_t) head * HD, w = p.k_norm;
    } else {
        kind = 2, head = item - sh.n_head - sh.n_kv, src = p.v + (size_t) r * p.ldv + (size_t) head * HD;
    }
#pragma unroll
    for (int i = 0; i < D; ++i) x[i] = src[lane * D + i];
    if (kind != 2) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) HD + p.eps);
#pragma unroll
        for (int i = 0; i < D; ++i) x[i] = x[i] * inv * w[lane * D + i];
        rotate(x, lane, pos, p.rope);
    }
    if (kind == 0) {
        float* o = p.q_out + ((size_t) r * sh.n_head + head) * HD + lane * D;
#pragma unroll
        for (int i = 0; i < D; ++i) o[i] = x[i];
        return;
    }
    __half* cell = static_cast<__half*>(kind == 1 ? c.k : c.v) + kv_elem(c.cs, pos, sh.n_kv, head) + lane * D;
#pragma unroll
    for (int i = 0; i < D; ++i) cell[i] = __float2half_rn(x[i]);
}

// ---- a dropped range: grid (cell, key head), one warp a head row. Cell src + i goes to dst + i; the key turned by -shift
// positions (the pair (x_i, x_{i+64}) by the angle's cos and sin: x_i c + x_{i+64} s, x_{i+64} c - x_i s), the value as it is.
// A launch's sources and destinations do not overlap (kv_rebase moves at most `shift` cells a launch).
__global__ void __launch_bounds__(32) rebase_kernel(SegKv c, RopeTab t, int n_kv, int64_t src, int64_t dst, int shift) {
    const int lane = threadIdx.x, head = blockIdx.y;
    const int64_t i = blockIdx.x;
    const size_t from = (size_t) kv_elem(c.cs, src + i, n_kv, head) + lane * D, to = (size_t) kv_elem(c.cs, dst + i, n_kv, head) + lane * D;
    const __half* k = static_cast<const __half*>(c.k) + from;
    const __half* v = static_cast<const __half*>(c.v) + from;
    float x[D], other[D];
    __half keep[D];
#pragma unroll
    for (int j = 0; j < D; ++j) x[j] = __half2float(k[j]), keep[j] = v[j];
#pragma unroll
    for (int j = 0; j < D; ++j) other[j] = __shfl_xor_sync(0xffffffffu, x[j], 16);
    const bool hi = lane >= 16;
    const float2* lo_row = reinterpret_cast<const float2*>(t.lo) + (size_t) (shift & 255) * (HD / 2);
    const float2* hi_row = reinterpret_cast<const float2*>(t.hi) + (size_t) (shift >> 8) * (HD / 2);
    __half* ko = static_cast<__half*>(c.k) + to;
    __half* vo = static_cast<__half*>(c.v) + to;
#pragma unroll
    for (int j = 0; j < D; ++j) {
        const int d = (lane & 15) * D + j;
        const float2 a = hi_row[d], b = lo_row[d];
        const float co = a.x * b.x - a.y * b.y, si = a.y * b.x + a.x * b.y;
        ko[j] = __float2half_rn(hi ? x[j] * co - other[j] * si : x[j] * co + other[j] * si);
        vo[j] = keep[j];
    }
}

// ---- decode attention: the chunks on the tensor cores (attn_mma.cu), then their merge

// grid (row * n_head): the row's chunks merged in chunk order, each chunk's weight exp(max - M) computed once.
__global__ void __launch_bounds__(HD) attn_merge_kernel(Attn a, int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ float wt[kMaxChunks];
    __shared__ float inv_l;
    const LayerShape& sh = a.sh;
    const int r = blockIdx.x / sh.n_head, head = blockIdx.x % sh.n_head;
    if (r >= rows) return;
    const Split sp = split_of(a.pos[r]);
    const float* part = a.scratch + ((size_t) r * sh.n_head + head) * kMaxChunks * (HD + 2);
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < sp.chunks; ++c) M = fmaxf(M, part[(size_t) c * (HD + 2)]);
        float L = 0.f;
        for (int c = 0; c < sp.chunks; ++c) {
            wt[c] = expf(part[(size_t) c * (HD + 2)] - M);
            L += part[(size_t) c * (HD + 2) + 1] * wt[c];
        }
        inv_l = 1.0f / L;
    }
    __syncthreads();
    const int d = threadIdx.x;
    float A = 0.f;
    for (int c = 0; c < sp.chunks; ++c) A += part[(size_t) c * (HD + 2) + 2 + d] * wt[c];
    const size_t at = ((size_t) r * sh.n_head + head) * HD + d;
    if (a.act) static_cast<uint16_t*>(a.act)[at] = bk::bf16_from_f32(A * inv_l);
    else a.out[at] = A * inv_l;
}

}  // namespace

void attn_prep(const Prep& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    const int items = p.sh.n_head + 2 * p.sh.n_kv;
    bk::launch_pdl(prep_kernel, dim3((unsigned) ((items + 3) / 4), (unsigned) rows), dim3(128), 0, (cudaStream_t) stream, p, rows);
    check("attn_prep");
}

void rope_tables(double base, int64_t positions, float* lo, float* hi) {
    const int h = HD / 2;
    for (int i = 0; i < h; ++i) {
        const double f = std::pow(base, -2.0 * i / HD);
        for (int b = 0; b < 256; ++b) {
            lo[((size_t) b * h + i) * 2] = (float) std::cos(b * f);
            lo[((size_t) b * h + i) * 2 + 1] = (float) std::sin(b * f);
        }
        for (int64_t a = 0; a < (positions + 255) / 256; ++a) {
            hi[((size_t) a * h + i) * 2] = (float) std::cos((double) (a * 256) * f);
            hi[((size_t) a * h + i) * 2 + 1] = (float) std::sin((double) (a * 256) * f);
        }
    }
}

void kv_rebase(const SegKv& kv, const LayerShape& sh, RopeTab rope, int64_t first, int64_t count, int64_t n, void* stream) {
    if (n <= 0) return;
    check_shape(sh);
    if (count < 1 || first < 0) throw std::invalid_argument("minicpmo kv_rebase: an empty or negative range");
    // at most `count` cells a launch, in ascending order: a launch reads cells no launch before it wrote and writes none it reads
    for (int64_t at = 0; at < n; at += count) {
        const int64_t m = std::min(count, n - at);
        rebase_kernel<<<dim3((unsigned) m, (unsigned) sh.n_kv), 32, 0, (cudaStream_t) stream>>>(kv, rope, sh.n_kv, first + count + at, first + at,
                                                                                                 (int) count);
    }
    check("kv_rebase");
}

size_t attn_scratch_floats(int rows, int n_head) { return (size_t) rows * n_head * kMaxChunks * (HD + 2); }

void attn_decode(const Attn& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(a.sh);
    cudaStream_t st = (cudaStream_t) stream;
    attn_chunks(a, rows, st);
    bk::launch_pdl(attn_merge_kernel, dim3((unsigned) (rows * a.sh.n_head)), dim3(HD), 0, st, a, rows);
    check("attn_merge");
}

}  // namespace basalt::models::minicpmo
