// src/models/minicpmo/kernels/attn_split.cuh - how the decode attention splits a row's keys (attn.cu, attn_mma.cu): in
// chunks by the row's own key count, so a row's bits do not depend on the other rows of its call; each chunk's
// (max, sum, unnormalized output) per query head goes to the scratch [row][head][chunk][kHeadDim + 2], merged by attn.cu.
#pragma once

#include "basalt/models/minicpmo/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::minicpmo {

constexpr int kMaxChunks = 64;     // chunks a row's keys split into at most: the launch's grid, whatever the position
constexpr int kMinChunk = 16;      // keys a chunk holds at least

// A row's split: its key count (keys 0 .. n - 1), its chunk length (a multiple of a key tile) and count, from its own
// position only.
struct Split {
    int64_t n;
    int64_t len;
    int chunks;
};
__host__ __device__ __forceinline__ int64_t chunk_len(int64_t n) {
    const int64_t len = (n + kMaxChunks - 1) / kMaxChunks;
    return len < kMinChunk ? kMinChunk : (len + 31) / 32 * 32;
}
__device__ __forceinline__ Split split_of(int pos) {
    Split s;
    s.n = (int64_t) pos + 1;
    s.len = chunk_len(s.n);
    s.chunks = (int) ((s.n + s.len - 1) / s.len);
    return s;
}

// The chunks of every row into a.scratch, on the tensor cores (attn_mma.cu).
void attn_chunks(const Attn& a, int rows, cudaStream_t st);

}  // namespace basalt::models::minicpmo
