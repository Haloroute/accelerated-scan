#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#define CHECK_STRIDE(x) TORCH_CHECK(x.stride(-1) == 1 || x.size(-1) <= 1);

template <typename T>
__device__ __forceinline__ float to_float(T x) {
    return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <typename T>
__device__ __forceinline__ T from_float(float x) {
    return static_cast<T>(x);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

template <typename weight_t>
struct VecTraits {
    static constexpr int kVecElems = 16 / static_cast<int>(sizeof(weight_t));
};

template <typename weight_t, bool kStreamCS = false>
__device__ __forceinline__ void load_128(const weight_t* __restrict__ ptr, float* out);

template <>
__device__ __forceinline__ void load_128<float, false>(const float* __restrict__ ptr, float* out) {
    const float4 v = *reinterpret_cast<const float4*>(ptr);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

template <>
__device__ __forceinline__ void load_128<float, true>(const float* __restrict__ ptr, float* out) {
    const float4 v = __ldcs(reinterpret_cast<const float4*>(ptr));
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

template <>
__device__ __forceinline__ void load_128<__half, false>(const __half* __restrict__ ptr, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    __half2 h2[4];
    std::memcpy(h2, &raw, sizeof(raw));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __half22float2(h2[i]);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

template <>
__device__ __forceinline__ void load_128<__half, true>(const __half* __restrict__ ptr, float* out) {
    const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(ptr));
    __half2 h2[4];
    std::memcpy(h2, &raw, sizeof(raw));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __half22float2(h2[i]);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

template <>
__device__ __forceinline__ void load_128<__nv_bfloat16, false>(const __nv_bfloat16* __restrict__ ptr, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    __nv_bfloat162 bf2[4];
    std::memcpy(bf2, &raw, sizeof(raw));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __bfloat1622float2(bf2[i]);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

template <>
__device__ __forceinline__ void load_128<__nv_bfloat16, true>(const __nv_bfloat16* __restrict__ ptr, float* out) {
    const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(ptr));
    __nv_bfloat162 bf2[4];
    std::memcpy(bf2, &raw, sizeof(raw));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __bfloat1622float2(bf2[i]);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

template <typename weight_t, bool kStreamCS = false>
__device__ __forceinline__ void store_128(weight_t* __restrict__ ptr, const float* vals);

template <>
__device__ __forceinline__ void store_128<float, false>(float* __restrict__ ptr, const float* vals) {
    float4 v;
    v.x = vals[0];
    v.y = vals[1];
    v.z = vals[2];
    v.w = vals[3];
    *reinterpret_cast<float4*>(ptr) = v;
}

template <>
__device__ __forceinline__ void store_128<float, true>(float* __restrict__ ptr, const float* vals) {
    float4 v;
    v.x = vals[0];
    v.y = vals[1];
    v.z = vals[2];
    v.w = vals[3];
    __stcs(reinterpret_cast<float4*>(ptr), v);
}

template <>
__device__ __forceinline__ void store_128<__half, false>(__half* __restrict__ ptr, const float* vals) {
    __half2 h2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        h2[i] = __floats2half2_rn(vals[2 * i], vals[2 * i + 1]);
    }
    uint4 raw;
    std::memcpy(&raw, h2, sizeof(raw));
    *reinterpret_cast<uint4*>(ptr) = raw;
}

template <>
__device__ __forceinline__ void store_128<__half, true>(__half* __restrict__ ptr, const float* vals) {
    __half2 h2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        h2[i] = __floats2half2_rn(vals[2 * i], vals[2 * i + 1]);
    }
    uint4 raw;
    std::memcpy(&raw, h2, sizeof(raw));
    __stcs(reinterpret_cast<uint4*>(ptr), raw);
}

template <>
__device__ __forceinline__ void store_128<__nv_bfloat16, false>(__nv_bfloat16* __restrict__ ptr, const float* vals) {
    __nv_bfloat162 bf2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bf2[i] = __floats2bfloat162_rn(vals[2 * i], vals[2 * i + 1]);
    }
    uint4 raw;
    std::memcpy(&raw, bf2, sizeof(raw));
    *reinterpret_cast<uint4*>(ptr) = raw;
}

template <>
__device__ __forceinline__ void store_128<__nv_bfloat16, true>(__nv_bfloat16* __restrict__ ptr, const float* vals) {
    __nv_bfloat162 bf2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bf2[i] = __floats2bfloat162_rn(vals[2 * i], vals[2 * i + 1]);
    }
    uint4 raw;
    std::memcpy(&raw, bf2, sizeof(raw));
    __stcs(reinterpret_cast<uint4*>(ptr), raw);
}

template <typename weight_t, int kNSteps, bool kAligned16, bool kExactVec = false, bool kStreamCS = false>
__device__ __forceinline__ void load_vec(
    const weight_t* __restrict__ seqPtr,
    int elemIdx,
    int seqlen,
    float padVal,
    float vals[kNSteps],
    bool fullChunk = false
) {
    constexpr int kVecElems = VecTraits<weight_t>::kVecElems;
    if constexpr (kAligned16 && (kNSteps == kVecElems)) {
        if (fullChunk) {
            load_128<weight_t, kStreamCS>(seqPtr + elemIdx, vals);
            return;
        }
    }
    if constexpr (kExactVec && (kNSteps % kVecElems == 0)) {
        if (fullChunk) {
            #pragma unroll
            for (int v = 0; v < kNSteps / kVecElems; ++v) {
                load_128<weight_t, kStreamCS>(seqPtr + elemIdx + v * kVecElems, vals + v * kVecElems);
            }
            return;
        }
        #pragma unroll
        for (int v = 0; v < kNSteps / kVecElems; ++v) {
            const int subIdx = elemIdx + v * kVecElems;
            if (subIdx >= 0 && subIdx < seqlen) {
                load_128<weight_t, kStreamCS>(seqPtr + subIdx, vals + v * kVecElems);
            } else {
                #pragma unroll
                for (int i = 0; i < kVecElems; ++i) {
                    vals[v * kVecElems + i] = padVal;
                }
            }
        }
        return;
    }
    if constexpr (kAligned16 && (kNSteps % kVecElems == 0)) {
        #pragma unroll
        for (int v = 0; v < kNSteps / kVecElems; ++v) {
            const int subIdx = elemIdx + v * kVecElems;
            if (subIdx >= 0 && subIdx + kVecElems <= seqlen) {
                load_128<weight_t, kStreamCS>(seqPtr + subIdx, vals + v * kVecElems);
            } else if (subIdx >= seqlen || subIdx + kVecElems <= 0) {
                #pragma unroll
                for (int i = 0; i < kVecElems; ++i) {
                    vals[v * kVecElems + i] = padVal;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < kVecElems; ++i) {
                    const int idx = subIdx + i;
                    vals[v * kVecElems + i] = (idx >= 0 && idx < seqlen) ? to_float(seqPtr[idx]) : padVal;
                }
            }
        }
    } else {
        if (elemIdx >= seqlen || elemIdx + kNSteps <= 0) {
            #pragma unroll
            for (int i = 0; i < kNSteps; ++i) {
                vals[i] = padVal;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < kNSteps; ++i) {
                const int idx = elemIdx + i;
                vals[i] = (idx >= 0 && idx < seqlen) ? to_float(seqPtr[idx]) : padVal;
            }
        }
    }
}

template <typename weight_t, int kNSteps, bool kAligned16, bool kExactVec = false, bool kStreamCS = false>
__device__ __forceinline__ void store_vec(
    weight_t* __restrict__ seqPtr,
    int elemIdx,
    int seqlen,
    const float vals[kNSteps],
    bool fullChunk = false
) {
    constexpr int kVecElems = VecTraits<weight_t>::kVecElems;
    if constexpr (kAligned16 && (kNSteps == kVecElems)) {
        if (fullChunk) {
            store_128<weight_t, kStreamCS>(seqPtr + elemIdx, vals);
            return;
        }
    }
    if constexpr (kExactVec && (kNSteps % kVecElems == 0)) {
        if (fullChunk) {
            #pragma unroll
            for (int v = 0; v < kNSteps / kVecElems; ++v) {
                store_128<weight_t, kStreamCS>(seqPtr + elemIdx + v * kVecElems, vals + v * kVecElems);
            }
            return;
        }
        #pragma unroll
        for (int v = 0; v < kNSteps / kVecElems; ++v) {
            const int subIdx = elemIdx + v * kVecElems;
            if (subIdx >= 0 && subIdx < seqlen) {
                store_128<weight_t, kStreamCS>(seqPtr + subIdx, vals + v * kVecElems);
            }
        }
        return;
    }
    if constexpr (kAligned16 && (kNSteps % kVecElems == 0)) {
        #pragma unroll
        for (int v = 0; v < kNSteps / kVecElems; ++v) {
            const int subIdx = elemIdx + v * kVecElems;
            if (subIdx >= 0 && subIdx + kVecElems <= seqlen) {
                store_128<weight_t, kStreamCS>(seqPtr + subIdx, vals + v * kVecElems);
            } else if (subIdx < seqlen && subIdx + kVecElems > 0) {
                #pragma unroll
                for (int i = 0; i < kVecElems; ++i) {
                    const int idx = subIdx + i;
                    if (idx >= 0 && idx < seqlen) {
                        seqPtr[idx] = from_float<weight_t>(vals[v * kVecElems + i]);
                    }
                }
            }
        }
    } else {
        if (elemIdx < seqlen && elemIdx + kNSteps > 0) {
            #pragma unroll
            for (int i = 0; i < kNSteps; ++i) {
                const int idx = elemIdx + i;
                if (idx >= 0 && idx < seqlen) {
                    seqPtr[idx] = from_float<weight_t>(vals[i]);
                }
            }
        }
    }
}

struct alignas(16) TileState {
    int status;
    float aggGate;
    float aggToken;
    float inclToken;
};
static_assert(sizeof(TileState) == 16, "TileState must be 16 bytes");

__device__ __forceinline__ int ld_acquire_gpu(const int* addr) {
    int val;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
#else
    val = *reinterpret_cast<const volatile int*>(addr);
    __threadfence();
#endif
    return val;
}

__device__ __forceinline__ void st_release_gpu(int* addr, int val) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile int*>(addr) = val;
#endif
}

template <typename weight_t, int kNSteps, int kSubWarpWidth, int kWarpsPerBlock, bool kAligned16, bool kExactVec, bool kBackward, bool kReverse>
__global__ void scan_short(
    const weight_t* __restrict__ gates,
    const weight_t* __restrict__ tokens,
    weight_t* __restrict__ result,
    const weight_t* __restrict__ output,
    weight_t* __restrict__ gateGradOut,
    const int64_t dim_stride,
    const int64_t num_seqs,
    const int seqlen
) {
    constexpr int kVecElems = VecTraits<weight_t>::kVecElems;
    constexpr int kSeqsPerWarp = 32 / kSubWarpWidth;
    constexpr int kSeqsPerBlock = kWarpsPerBlock * kSeqsPerWarp;

    const int warpId = threadIdx.x / 32;
    const int laneId = threadIdx.x % 32;
    const int subSeqInWarp = laneId / kSubWarpWidth;
    const int subLaneId = laneId % kSubWarpWidth;

    const int64_t seqId = static_cast<int64_t>(blockIdx.x) * kSeqsPerBlock + warpId * kSeqsPerWarp + subSeqInWarp;
    const bool validSeq = (seqId < num_seqs);

    if constexpr (kSubWarpWidth == 32) {
        if (!validSeq) {
            return;
        }
    }

    const int64_t seqoffset = (kSubWarpWidth == 32 || validSeq) ? (seqId * dim_stride) : 0;
    const weight_t* __restrict__ seqGates = gates + seqoffset;
    const weight_t* __restrict__ seqTokens = tokens + seqoffset;
    weight_t* __restrict__ seqResult = result + seqoffset;
    const weight_t* __restrict__ seqOutput = kBackward ? (output + seqoffset) : nullptr;
    weight_t* __restrict__ seqGateGradOut = kBackward ? (gateGradOut + seqoffset) : nullptr;

    int elemIdx = 0;
    if constexpr (kExactVec) {
        elemIdx = kReverse
            ? (seqlen - (subLaneId + 1) * kNSteps)
            : (subLaneId * kNSteps);
    } else if constexpr (kSubWarpWidth == 32) {
        const int headPad = kAligned16 ? static_cast<int>(seqoffset & (kVecElems - 1)) : 0;
        const int totalElems = headPad + seqlen;
        const int paddedTotal = kAligned16
            ? (((totalElems + kVecElems - 1) / kVecElems) * kVecElems)
            : seqlen;
        elemIdx = kReverse
            ? ((paddedTotal - headPad) - (subLaneId + 1) * kNSteps)
            : (-headPad + subLaneId * kNSteps);
    } else if (validSeq) {
        const int headPad = kAligned16 ? static_cast<int>(seqoffset & (kVecElems - 1)) : 0;
        const int totalElems = headPad + seqlen;
        const int paddedTotal = kAligned16
            ? (((totalElems + kVecElems - 1) / kVecElems) * kVecElems)
            : seqlen;
        elemIdx = kReverse
            ? ((paddedTotal - headPad) - (subLaneId + 1) * kNSteps)
            : (-headPad + subLaneId * kNSteps);
    }

    const bool fullChunk = kExactVec && (seqlen == kSubWarpWidth * kNSteps);

    float g[kNSteps];
    float t[kNSteps];
    float o[kNSteps];
    if (kSubWarpWidth == 32 || validSeq) {
        load_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqGates, elemIdx, seqlen, 1.0f, g, fullChunk);
        load_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqTokens, elemIdx, seqlen, 0.0f, t, fullChunk);
        if constexpr (kBackward) {
            load_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqOutput, elemIdx, seqlen, 0.0f, o, fullChunk);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kNSteps; ++i) {
            g[i] = 1.0f;
            t[i] = 0.0f;
            if constexpr (kBackward) {
                o[i] = 0.0f;
            }
        }
    }

    float scanGate[kNSteps];
    if constexpr (kBackward) {
        const float gUp = __shfl_up_sync(0xffffffff, g[0], 1, kSubWarpWidth);
        const float gNext = (subLaneId > 0) ? gUp : 1.0f;
        #pragma unroll
        for (int i = 0; i < kNSteps - 1; ++i) {
            scanGate[i] = g[i + 1];
        }
        scanGate[kNSteps - 1] = gNext;
    } else {
        #pragma unroll
        for (int i = 0; i < kNSteps; ++i) {
            scanGate[i] = g[i];
        }
    }

    float localGate[kNSteps];
    float localToken[kNSteps];
    if constexpr (kReverse) {
        localGate[kNSteps - 1] = scanGate[kNSteps - 1];
        localToken[kNSteps - 1] = t[kNSteps - 1];
        #pragma unroll
        for (int i = kNSteps - 2; i >= 0; --i) {
            localGate[i] = localGate[i + 1] * scanGate[i];
            localToken[i] = localToken[i + 1] * scanGate[i] + t[i];
        }
    } else {
        localGate[0] = scanGate[0];
        localToken[0] = t[0];
        #pragma unroll
        for (int i = 1; i < kNSteps; ++i) {
            localGate[i] = localGate[i - 1] * scanGate[i];
            localToken[i] = localToken[i - 1] * scanGate[i] + t[i];
        }
    }

    float incG = kReverse ? localGate[0] : localGate[kNSteps - 1];
    float incT = kReverse ? localToken[0] : localToken[kNSteps - 1];

    #pragma unroll
    for (int delta = 1; delta < kSubWarpWidth; delta *= 2) {
        const float prevG = __shfl_up_sync(0xffffffff, incG, delta, kSubWarpWidth);
        const float prevT = __shfl_up_sync(0xffffffff, incT, delta, kSubWarpWidth);
        if (subLaneId >= delta) {
            incT = prevT * incG + incT;
            incG = prevG * incG;
        }
    }

    float exT = __shfl_up_sync(0xffffffff, incT, 1, kSubWarpWidth);
    if (subLaneId == 0) {
        exT = 0.0f;
    }

    float outVals[kNSteps];
    #pragma unroll
    for (int i = 0; i < kNSteps; ++i) {
        outVals[i] = exT * localGate[i] + localToken[i];
    }
    if (kSubWarpWidth == 32 || validSeq) {
        store_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqResult, elemIdx, seqlen, outVals, fullChunk);
    }

    if constexpr (kBackward) {
        const float oDn = __shfl_down_sync(0xffffffff, o[kNSteps - 1], 1, kSubWarpWidth);
        if (kSubWarpWidth == 32 || validSeq) {
            const float oPrev = (subLaneId < kSubWarpWidth - 1) ? oDn : 0.0f;
            float gateGrad[kNSteps];
            gateGrad[0] = oPrev * outVals[0];
            #pragma unroll
            for (int i = 1; i < kNSteps; ++i) {
                gateGrad[i] = o[i - 1] * outVals[i];
            }
            store_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqGateGradOut, elemIdx, seqlen, gateGrad, fullChunk);
        }
    }
}

template <typename weight_t, int kNSteps, int kNWarpsPerBlock, bool kAligned16, bool kExactVec, bool kBackward, bool kReverse, bool kSingleChunk = false>
__device__ __forceinline__ void process_chunk(
    const weight_t* __restrict__ seqGates,
    const weight_t* __restrict__ seqTokens,
    weight_t* __restrict__ seqResult,
    const weight_t* __restrict__ seqOutput,
    weight_t* __restrict__ seqGateGradOut,
    int elemIdx,
    int seqlen,
    int warpId,
    int laneId,
    int nChunks,
    bool isFirstChunk,
    bool isLastChunk,
    bool fullChunk,
    float& h0,
    float& prevChunkGate,
    float* warpLastGate,
    float* warpLastToken,
    float* warpPrefixToken,
    float* warpEdgeOutput,
    float* s_nextChunkGate
) {
    float g[kNSteps];
    float t[kNSteps];
    load_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqGates, elemIdx, seqlen, 1.0f, g, fullChunk);
    load_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqTokens, elemIdx, seqlen, 0.0f, t, fullChunk);

    float scanGate[kNSteps];
    if constexpr (kBackward) {
        const float gUp = __shfl_up_sync(0xffffffff, g[0], 1);
        float gNext;
        if (laneId > 0) {
            gNext = gUp;
        } else if (warpId == 0) {
            gNext = isFirstChunk ? 1.0f : prevChunkGate;
        } else {
            const int nextIdx = elemIdx + kNSteps;
            gNext = (nextIdx >= 0 && nextIdx < seqlen) ? to_float(seqGates[nextIdx]) : 1.0f;
        }
        #pragma unroll
        for (int i = 0; i < kNSteps - 1; ++i) {
            scanGate[i] = g[i + 1];
        }
        scanGate[kNSteps - 1] = gNext;
        if constexpr (!kSingleChunk && (kNWarpsPerBlock > 1)) {
            if (warpId == kNWarpsPerBlock - 1 && laneId == 31) {
                *s_nextChunkGate = g[0];
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kNSteps; ++i) {
            scanGate[i] = g[i];
        }
    }

    float localGate[kNSteps];
    float localToken[kNSteps];

    if constexpr (kReverse) {
        localGate[kNSteps - 1] = scanGate[kNSteps - 1];
        localToken[kNSteps - 1] = t[kNSteps - 1];
        #pragma unroll
        for (int i = kNSteps - 2; i >= 0; --i) {
            localGate[i] = localGate[i + 1] * scanGate[i];
            localToken[i] = localToken[i + 1] * scanGate[i] + t[i];
        }
    } else {
        localGate[0] = scanGate[0];
        localToken[0] = t[0];
        #pragma unroll
        for (int i = 1; i < kNSteps; ++i) {
            localGate[i] = localGate[i - 1] * scanGate[i];
            localToken[i] = localToken[i - 1] * scanGate[i] + t[i];
        }
    }

    const float wGate = kReverse ? localGate[0] : localGate[kNSteps - 1];
    const float wToken = kReverse ? localToken[0] : localToken[kNSteps - 1];

    float incG = wGate;
    float incT = wToken;
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const float prevG = __shfl_up_sync(0xffffffff, incG, delta);
        const float prevT = __shfl_up_sync(0xffffffff, incT, delta);
        if (laneId >= delta) {
            incT = prevT * incG + incT;
            incG = prevG * incG;
        }
    }

    float exG = __shfl_up_sync(0xffffffff, incG, 1);
    float exT = __shfl_up_sync(0xffffffff, incT, 1);
    if (laneId == 0) {
        exG = 1.0f;
        exT = 0.0f;
    }

    constexpr bool kEarlyO = (kNSteps <= 4);
    float o[kNSteps];
    if constexpr (kBackward && kEarlyO) {
        load_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqOutput, elemIdx, seqlen, 0.0f, o, fullChunk);
        if constexpr (kNWarpsPerBlock > 1) {
            if (laneId == 0) {
                warpEdgeOutput[warpId] = o[kNSteps - 1];
            }
        }
    }

    float prevWarpToken;
    if constexpr (kNWarpsPerBlock == 1) {
        prevWarpToken = h0;
        if (nChunks > 1) {
            const float chunkG = __shfl_sync(0xffffffff, incG, 31);
            const float chunkT = __shfl_sync(0xffffffff, incT, 31);
            h0 = h0 * chunkG + chunkT;
        }
    } else {
        if (laneId == 31) {
            warpLastGate[warpId] = incG;
            warpLastToken[warpId] = incT;
        }
        __syncthreads();

        if (warpId == 0) {
            float bg = (laneId < kNWarpsPerBlock) ? warpLastGate[laneId] : 1.0f;
            float bt = (laneId < kNWarpsPerBlock) ? warpLastToken[laneId] : 0.0f;

            #pragma unroll
            for (int delta = 1; delta < kNWarpsPerBlock; delta *= 2) {
                const float pg = __shfl_up_sync(0xffffffff, bg, delta);
                const float pt = __shfl_up_sync(0xffffffff, bt, delta);
                if (laneId >= delta) {
                    bt = pt * bg + bt;
                    bg = pg * bg;
                }
            }

            if (laneId == 0) {
                warpPrefixToken[0] = h0;
            }
            if (laneId < kNWarpsPerBlock) {
                warpPrefixToken[laneId + 1] = h0 * bg + bt;
            }

            if (nChunks > 1) {
                const float chunkG = __shfl_sync(0xffffffff, bg, kNWarpsPerBlock - 1);
                const float chunkT = __shfl_sync(0xffffffff, bt, kNWarpsPerBlock - 1);
                h0 = h0 * chunkG + chunkT;
            }
            if constexpr (kBackward && !kSingleChunk) {
                if (laneId == 0 && nChunks > 1) {
                    prevChunkGate = *s_nextChunkGate;
                }
            }
        }
        __syncthreads();
        prevWarpToken = warpPrefixToken[warpId];
    }

    const float h_in = prevWarpToken * exG + exT;

    float outVals[kNSteps];
    #pragma unroll
    for (int i = 0; i < kNSteps; ++i) {
        outVals[i] = h_in * localGate[i] + localToken[i];
    }
    store_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqResult, elemIdx, seqlen, outVals, fullChunk);

    if constexpr (kBackward) {
        if constexpr (!kEarlyO) {
            load_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqOutput, elemIdx, seqlen, 0.0f, o, fullChunk);
        }
        const float oDn = __shfl_down_sync(0xffffffff, o[kNSteps - 1], 1);
        float oPrev;
        if (laneId < 31) {
            oPrev = oDn;
        } else if (kEarlyO && warpId < kNWarpsPerBlock - 1) {
            oPrev = warpEdgeOutput[warpId + 1];
        } else if (isLastChunk && warpId == kNWarpsPerBlock - 1) {
            oPrev = 0.0f;
        } else {
            const int prevIdx = elemIdx - 1;
            oPrev = (prevIdx >= 0 && prevIdx < seqlen) ? to_float(seqOutput[prevIdx]) : 0.0f;
        }
        float gateGrad[kNSteps];
        gateGrad[0] = oPrev * outVals[0];
        #pragma unroll
        for (int i = 1; i < kNSteps; ++i) {
            gateGrad[i] = o[i - 1] * outVals[i];
        }
        store_vec<weight_t, kNSteps, kAligned16, kExactVec>(seqGateGradOut, elemIdx, seqlen, gateGrad, fullChunk);
    }
}

template <typename weight_t, int kNSteps, int kNWarpsPerBlock, bool kAligned16, bool kExactVec, bool kBackward, bool kReverse, bool kSingleChunk>
__global__ void scan(
    const weight_t* __restrict__ gates,
    const weight_t* __restrict__ tokens,
    weight_t* __restrict__ result,
    const weight_t* __restrict__ output,
    weight_t* __restrict__ gateGradOut,
    const int64_t dim_stride,
    const int seqlen
) {
    constexpr int kVecElems = VecTraits<weight_t>::kVecElems;
    constexpr int kChunkLen = kNWarpsPerBlock * 32 * kNSteps;

    __shared__ float warpLastGate[kNWarpsPerBlock];
    __shared__ float warpLastToken[kNWarpsPerBlock];
    __shared__ float warpPrefixToken[kNWarpsPerBlock + 1];
    __shared__ float warpEdgeOutput[kNWarpsPerBlock];
    __shared__ float s_nextChunkGate;

    const int64_t seqoffset = static_cast<int64_t>(blockIdx.x) * dim_stride;
    const weight_t* __restrict__ seqGates = gates + seqoffset;
    const weight_t* __restrict__ seqTokens = tokens + seqoffset;
    weight_t* __restrict__ seqResult = result + seqoffset;
    const weight_t* __restrict__ seqOutput = kBackward ? (output + seqoffset) : nullptr;
    weight_t* __restrict__ seqGateGradOut = kBackward ? (gateGradOut + seqoffset) : nullptr;

    const int warpId = threadIdx.x / 32;
    const int laneId = threadIdx.x % 32;

    const int headPad = (kAligned16 && !kExactVec) ? static_cast<int>(seqoffset & (kVecElems - 1)) : 0;
    const int totalElems = headPad + seqlen;
    const int paddedTotal = (kAligned16 && !kExactVec)
        ? (((totalElems + kVecElems - 1) / kVecElems) * kVecElems)
        : seqlen;

    const int nChunks = kSingleChunk
        ? 1
        : (((kReverse ? paddedTotal : totalElems) + kChunkLen - 1) / kChunkLen);

    float h0 = 0.0f;
    float prevChunkGate = 1.0f;

    for (int chunk = 0; chunk < nChunks; ++chunk) {
        if constexpr (!kSingleChunk && (kNWarpsPerBlock > 1)) {
            const int rem = (kReverse ? paddedTotal : totalElems) - chunk * kChunkLen;
            if (rem <= 32 * kNSteps) {
                if (warpId == 0) {
                    const int elemIdx = kReverse
                        ? ((paddedTotal - headPad - chunk * kChunkLen) - (laneId + 1) * kNSteps)
                        : (-headPad + chunk * kChunkLen + laneId * kNSteps);
                    process_chunk<weight_t, kNSteps, 1, kAligned16, kExactVec, kBackward, kReverse, false>(
                        seqGates, seqTokens, seqResult, seqOutput, seqGateGradOut,
                        elemIdx, seqlen, 0, laneId, 1, chunk == 0, true, false, h0, prevChunkGate,
                        warpLastGate, warpLastToken, warpPrefixToken, warpEdgeOutput, &s_nextChunkGate
                    );
                }
                return;
            }
        }

        bool fullChunk;
        int elemIdx;
        if constexpr (kReverse) {
            const int hi = paddedTotal - headPad - chunk * kChunkLen;
            fullChunk = kAligned16 && (hi - kChunkLen >= 0) && (hi <= seqlen);
            elemIdx = hi - (static_cast<int>(threadIdx.x) + 1) * kNSteps;
        } else {
            const int chunkStart = -headPad + chunk * kChunkLen;
            fullChunk = kAligned16 && (chunkStart >= 0) && (chunkStart + kChunkLen <= seqlen);
            elemIdx = chunkStart + static_cast<int>(threadIdx.x) * kNSteps;
        }

        const bool isFirstChunk = kSingleChunk || (chunk == 0);
        const bool isLastChunk = kSingleChunk || (chunk == nChunks - 1);
        process_chunk<weight_t, kNSteps, kNWarpsPerBlock, kAligned16, kExactVec, kBackward, kReverse, kSingleChunk>(
            seqGates, seqTokens, seqResult, seqOutput, seqGateGradOut,
            elemIdx, seqlen, warpId, laneId, nChunks, isFirstChunk, isLastChunk, fullChunk, h0, prevChunkGate,
            warpLastGate, warpLastToken, warpPrefixToken, warpEdgeOutput, &s_nextChunkGate
        );
    }
}

template <typename weight_t, int kNSteps, int kNWarpsPerBlock, bool kAligned16, bool kExactVec, bool kBackward, bool kReverse>
__global__ void __launch_bounds__(kNWarpsPerBlock * 32, (kNWarpsPerBlock == 16) ? 2 : 1)
scan_decoupled(
    const weight_t* __restrict__ gates,
    const weight_t* __restrict__ tokens,
    weight_t* __restrict__ result,
    const weight_t* __restrict__ output,
    weight_t* __restrict__ gateGradOut,
    TileState* __restrict__ allStates,
    int* __restrict__ tileCounters,
    const int64_t dim_stride,
    const int seqlen,
    const int stateStride,
    const int genReady1
) {
    constexpr int kVecElems = VecTraits<weight_t>::kVecElems;
    constexpr int kTileLen = kNWarpsPerBlock * 32 * kNSteps;
    constexpr bool kStreamCS = kExactVec && !kBackward;
    constexpr bool kEarlyO = kExactVec && (kNSteps <= 4);

    __shared__ float warpLastGate[kNWarpsPerBlock];
    __shared__ float warpLastToken[kNWarpsPerBlock];
    __shared__ float warpExclGate[kNWarpsPerBlock];
    __shared__ float warpExclToken[kNWarpsPerBlock];
    __shared__ float warpEdgeOutput[kEarlyO ? kNWarpsPerBlock : 1];
    __shared__ float s_tileCarry;
    __shared__ int s_tileIdx;

    const int64_t seqId = static_cast<int64_t>(blockIdx.y);
    if (threadIdx.x == 0) {
        const int t = atomicAdd(&tileCounters[seqId], 1);
        if (t == static_cast<int>(gridDim.x) - 1) {
            atomicExch(&tileCounters[seqId], 0);
        }
        s_tileIdx = t;
    }
    __syncthreads();
    const int tileIdx = s_tileIdx;

    const int64_t seqoffset = seqId * dim_stride;
    const int headPad = (kAligned16 && !kExactVec) ? static_cast<int>(seqoffset & (kVecElems - 1)) : 0;
    const int totalElems = headPad + seqlen;
    const int paddedTotal = (kAligned16 && !kExactVec)
        ? (((totalElems + kVecElems - 1) / kVecElems) * kVecElems)
        : seqlen;

    const int myTiles = ((kReverse ? paddedTotal : totalElems) + kTileLen - 1) / kTileLen;
    if (tileIdx >= myTiles) {
        return;
    }

    const weight_t* __restrict__ seqGates = gates + seqoffset;
    const weight_t* __restrict__ seqTokens = tokens + seqoffset;

    const int warpId = threadIdx.x / 32;
    const int laneId = threadIdx.x % 32;

    bool fullChunk;
    int elemIdx;
    if constexpr (kReverse) {
        const int hi = paddedTotal - headPad - tileIdx * kTileLen;
        fullChunk = kAligned16 && (hi - kTileLen >= 0) && (hi <= seqlen);
        elemIdx = hi - (static_cast<int>(threadIdx.x) + 1) * kNSteps;
    } else {
        const int chunkStart = -headPad + tileIdx * kTileLen;
        fullChunk = kAligned16 && (chunkStart >= 0) && (chunkStart + kTileLen <= seqlen);
        elemIdx = chunkStart + static_cast<int>(threadIdx.x) * kNSteps;
    }

    float g[kNSteps];
    float t[kNSteps];
    load_vec<weight_t, kNSteps, kAligned16, kExactVec, kStreamCS>(seqGates, elemIdx, seqlen, 1.0f, g, fullChunk);
    load_vec<weight_t, kNSteps, kAligned16, kExactVec, kStreamCS>(seqTokens, elemIdx, seqlen, 0.0f, t, fullChunk);

    float scanGate[kNSteps];
    if constexpr (kBackward) {
        const float gUp = __shfl_up_sync(0xffffffff, g[0], 1);
        float gNext;
        if (laneId > 0) {
            gNext = gUp;
        } else if (warpId == 0 && tileIdx == 0) {
            gNext = 1.0f;
        } else {
            const int nextIdx = elemIdx + kNSteps;
            gNext = (nextIdx >= 0 && nextIdx < seqlen) ? to_float(seqGates[nextIdx]) : 1.0f;
        }
        #pragma unroll
        for (int i = 0; i < kNSteps - 1; ++i) {
            scanGate[i] = g[i + 1];
        }
        scanGate[kNSteps - 1] = gNext;
    } else {
        #pragma unroll
        for (int i = 0; i < kNSteps; ++i) {
            scanGate[i] = g[i];
        }
    }

    float localGate[kNSteps];
    float localToken[kNSteps];
    if constexpr (kReverse) {
        localGate[kNSteps - 1] = scanGate[kNSteps - 1];
        localToken[kNSteps - 1] = t[kNSteps - 1];
        #pragma unroll
        for (int i = kNSteps - 2; i >= 0; --i) {
            localGate[i] = localGate[i + 1] * scanGate[i];
            localToken[i] = localToken[i + 1] * scanGate[i] + t[i];
        }
    } else {
        localGate[0] = scanGate[0];
        localToken[0] = t[0];
        #pragma unroll
        for (int i = 1; i < kNSteps; ++i) {
            localGate[i] = localGate[i - 1] * scanGate[i];
            localToken[i] = localToken[i - 1] * scanGate[i] + t[i];
        }
    }

    float incG = kReverse ? localGate[0] : localGate[kNSteps - 1];
    float incT = kReverse ? localToken[0] : localToken[kNSteps - 1];

    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const float prevG = __shfl_up_sync(0xffffffff, incG, delta);
        const float prevT = __shfl_up_sync(0xffffffff, incT, delta);
        if (laneId >= delta) {
            incT = prevT * incG + incT;
            incG = prevG * incG;
        }
    }

    float exG = __shfl_up_sync(0xffffffff, incG, 1);
    float exT = __shfl_up_sync(0xffffffff, incT, 1);
    if (laneId == 0) {
        exG = 1.0f;
        exT = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < kNSteps; ++i) {
        localToken[i] = exT * localGate[i] + localToken[i];
        localGate[i] = exG * localGate[i];
    }

    float o[kNSteps];
    if constexpr (kBackward && kEarlyO) {
        const weight_t* __restrict__ seqOutputEarly = output + seqoffset;
        load_vec<weight_t, kNSteps, kAligned16, kExactVec, kStreamCS>(seqOutputEarly, elemIdx, seqlen, 0.0f, o, fullChunk);
        if (laneId == 0) {
            warpEdgeOutput[warpId] = o[kNSteps - 1];
        }
    }

    if (laneId == 31) {
        warpLastGate[warpId] = incG;
        warpLastToken[warpId] = incT;
    }
    __syncthreads();

    if (warpId == 0) {
        TileState* seqStates = allStates + static_cast<int64_t>(blockIdx.y) * stateStride;
        const int ready2 = genReady1 + 1;
        float bg = (laneId < kNWarpsPerBlock) ? warpLastGate[laneId] : 1.0f;
        float bt = (laneId < kNWarpsPerBlock) ? warpLastToken[laneId] : 0.0f;
        constexpr int kWarpScanLim = (kNWarpsPerBlock <= 16) ? kNWarpsPerBlock : 32;

        #pragma unroll
        for (int delta = 1; delta < kWarpScanLim; delta *= 2) {
            const float pg = __shfl_up_sync(0xffffffff, bg, delta);
            const float pt = __shfl_up_sync(0xffffffff, bt, delta);
            if (laneId >= delta) {
                bt = pt * bg + bt;
                bg = pg * bg;
            }
        }

        float wExG = __shfl_up_sync(0xffffffff, bg, 1);
        float wExT = __shfl_up_sync(0xffffffff, bt, 1);
        if (laneId == 0) {
            wExG = 1.0f;
            wExT = 0.0f;
        }
        if (laneId < kNWarpsPerBlock) {
            warpExclGate[laneId] = wExG;
            warpExclToken[laneId] = wExT;
        }

        const float aggG = __shfl_sync(0xffffffff, bg, kNWarpsPerBlock - 1);
        const float aggT = __shfl_sync(0xffffffff, bt, kNWarpsPerBlock - 1);

        if (tileIdx == 0) {
            if (laneId == 0) {
                seqStates[0].inclToken = aggT;
                st_release_gpu(&seqStates[0].status, ready2);
                s_tileCarry = 0.0f;
            }
        } else {
            if (laneId == 0) {
                seqStates[tileIdx].aggGate = aggG;
                seqStates[tileIdx].aggToken = aggT;
                st_release_gpu(&seqStates[tileIdx].status, genReady1);
            }

            float lbG = 1.0f;
            float lbT = 0.0f;
            int base = tileIdx - 1;
            while (base >= 0) {
                const int j = base - (31 - laneId);
                int st = 0;
                unsigned readyMask = 0;
                unsigned inclMask = 0;
                while (true) {
                    if (j >= 0 && st != genReady1 && st != ready2) {
                        st = ld_acquire_gpu(&seqStates[j].status);
                    }
                    const bool isReady = (j < 0 || st == genReady1 || st == ready2);
                    const bool isIncl = (j >= 0 && st == ready2);
                    readyMask = __ballot_sync(0xffffffff, isReady);
                    inclMask = __ballot_sync(0xffffffff, isIncl);
                    if (inclMask != 0) {
                        const int bestLane = 31 - __clz(inclMask);
                        const unsigned needMask = 0xffffffffu << bestLane;
                        if ((readyMask & needMask) == needMask) {
                            break;
                        }
                    }
                    if (readyMask == 0xffffffffu) {
                        break;
                    }
                    #if __CUDA_ARCH__ >= 700
                    __nanosleep(16);
                    #endif
                }

                int bestLane = -1;
                bool foundIncl = false;
                if (inclMask != 0) {
                    bestLane = 31 - __clz(inclMask);
                    const unsigned needMask = 0xffffffffu << bestLane;
                    foundIncl = ((readyMask & needMask) == needMask);
                }

                if (foundIncl && bestLane == 31) {
                    if (laneId == 31) {
                        const float predIncl = __ldcg(&seqStates[j].inclToken);
                        const float tileCarry = predIncl * lbG + lbT;
                        seqStates[tileIdx].inclToken = tileCarry * aggG + aggT;
                        st_release_gpu(&seqStates[tileIdx].status, ready2);
                        s_tileCarry = tileCarry;
                    }
                    break;
                }

                float wg = 1.0f;
                float wt = 0.0f;
                if (foundIncl) {
                    if (laneId == bestLane) {
                        wt = __ldcg(&seqStates[j].inclToken);
                    } else if (laneId > bestLane) {
                        wg = __ldcg(&seqStates[j].aggGate);
                        wt = __ldcg(&seqStates[j].aggToken);
                    }
                } else if (j >= 0) {
                    wg = __ldcg(&seqStates[j].aggGate);
                    wt = __ldcg(&seqStates[j].aggToken);
                }

                #pragma unroll
                for (int delta = 1; delta < 32; delta *= 2) {
                    const float pg = __shfl_up_sync(0xffffffff, wg, delta);
                    const float pt = __shfl_up_sync(0xffffffff, wt, delta);
                    if (laneId >= delta) {
                        wt = pt * wg + wt;
                        wg = pg * wg;
                    }
                }

                if (laneId == 31) {
                    if (foundIncl) {
                        const float tileCarry = wt * lbG + lbT;
                        seqStates[tileIdx].inclToken = tileCarry * aggG + aggT;
                        st_release_gpu(&seqStates[tileIdx].status, ready2);
                        s_tileCarry = tileCarry;
                    } else {
                        lbT = wt * lbG + lbT;
                        lbG = wg * lbG;
                    }
                }
                if (foundIncl) {
                    break;
                }
                base -= 32;
            }
        }
    }
    __syncthreads();

    const int64_t postSeqOffset = static_cast<int64_t>(blockIdx.y) * dim_stride;
    weight_t* __restrict__ seqResult = result + postSeqOffset;

    const float tileCarry = s_tileCarry;
    const float prevWarpToken = tileCarry * warpExclGate[warpId] + warpExclToken[warpId];

    float outVals[kNSteps];
    #pragma unroll
    for (int i = 0; i < kNSteps; ++i) {
        outVals[i] = prevWarpToken * localGate[i] + localToken[i];
    }
    store_vec<weight_t, kNSteps, kAligned16, kExactVec, kStreamCS>(seqResult, elemIdx, seqlen, outVals, fullChunk);

    if constexpr (kBackward) {
        const weight_t* __restrict__ seqOutput = output + postSeqOffset;
        weight_t* __restrict__ seqGateGradOut = gateGradOut + postSeqOffset;
        if constexpr (!kEarlyO) {
            load_vec<weight_t, kNSteps, kAligned16, kExactVec, kStreamCS>(seqOutput, elemIdx, seqlen, 0.0f, o, fullChunk);
        }
        const float oDn = __shfl_down_sync(0xffffffff, o[kNSteps - 1], 1);
        float oPrev;
        if (laneId < 31) {
            oPrev = oDn;
        } else if constexpr (kEarlyO) {
            if (warpId < kNWarpsPerBlock - 1) {
                oPrev = warpEdgeOutput[warpId + 1];
            } else if (tileIdx == myTiles - 1) {
                oPrev = 0.0f;
            } else {
                const int prevIdx = elemIdx - 1;
                oPrev = (prevIdx >= 0 && prevIdx < seqlen) ? to_float(seqOutput[prevIdx]) : 0.0f;
            }
        } else if (tileIdx == myTiles - 1 && warpId == kNWarpsPerBlock - 1) {
            oPrev = 0.0f;
        } else {
            const int prevIdx = elemIdx - 1;
            oPrev = (prevIdx >= 0 && prevIdx < seqlen) ? to_float(seqOutput[prevIdx]) : 0.0f;
        }
        float gateGrad[kNSteps];
        gateGrad[0] = oPrev * outVals[0];
        #pragma unroll
        for (int i = 1; i < kNSteps; ++i) {
            gateGrad[i] = o[i - 1] * outVals[i];
        }
        store_vec<weight_t, kNSteps, kAligned16, kExactVec, kStreamCS>(seqGateGradOut, elemIdx, seqlen, gateGrad, fullChunk);
    }
}

#define DISPATCH_SHORT_FLAGS(weight_t, kNSteps, kSubWarpWidth, kWarps, kAligned16, kExactVec, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse) \
    do { \
        constexpr int kSeqsPerBlock = kWarps * (32 / kSubWarpWidth); \
        dim3 shortGrid(static_cast<unsigned int>((num_seqs + kSeqsPerBlock - 1) / kSeqsPerBlock)); \
        constexpr int shortThreads = kWarps * 32; \
        if (output) { \
            scan_short<weight_t, kNSteps, kSubWarpWidth, kWarps, kAligned16, kExactVec, true, true><<<shortGrid, shortThreads, 0, stream>>>( \
                reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
                reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
                reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
                reinterpret_cast<const weight_t*>(output), \
                reinterpret_cast<weight_t*>(gateGradOut), \
                dim_stride, num_seqs, seqlen \
            ); \
        } else if (reverse) { \
            scan_short<weight_t, kNSteps, kSubWarpWidth, kWarps, kAligned16, kExactVec, false, true><<<shortGrid, shortThreads, 0, stream>>>( \
                reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
                reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
                reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
                nullptr, nullptr, \
                dim_stride, num_seqs, seqlen \
            ); \
        } else { \
            scan_short<weight_t, kNSteps, kSubWarpWidth, kWarps, kAligned16, kExactVec, false, false><<<shortGrid, shortThreads, 0, stream>>>( \
                reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
                reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
                reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
                nullptr, nullptr, \
                dim_stride, num_seqs, seqlen \
            ); \
        } \
    } while (0)

#define DISPATCH_SHORT_ALIGN(weight_t, kNSteps, kSubWarpWidth, kWarps, aligned16, exactVec, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse) \
    if (exactVec) { \
        DISPATCH_SHORT_FLAGS(weight_t, kNSteps, kSubWarpWidth, kWarps, true, true, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse); \
    } else if (aligned16) { \
        DISPATCH_SHORT_FLAGS(weight_t, kNSteps, kSubWarpWidth, kWarps, true, false, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse); \
    } else { \
        DISPATCH_SHORT_FLAGS(weight_t, kNSteps, kSubWarpWidth, kWarps, false, false, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse); \
    }

#define DISPATCH_SCAN_FLAGS(weight_t, kNSteps, kNWarps, kAligned16, kExactVec, kSingleChunk, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse) \
    if (output) { \
        scan<weight_t, kNSteps, kNWarps, kAligned16, kExactVec, true, true, kSingleChunk><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(output), \
            reinterpret_cast<weight_t*>(gateGradOut), \
            dim_stride, seqlen \
        ); \
    } else if (reverse) { \
        scan<weight_t, kNSteps, kNWarps, kAligned16, kExactVec, false, true, kSingleChunk><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            nullptr, nullptr, \
            dim_stride, seqlen \
        ); \
    } else { \
        scan<weight_t, kNSteps, kNWarps, kAligned16, kExactVec, false, false, kSingleChunk><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            nullptr, nullptr, \
            dim_stride, seqlen \
        ); \
    }

#define DISPATCH_SCAN_ALIGN(weight_t, kNSteps, kNWarps, kSingleChunk, aligned16, exactVec, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse) \
    if (exactVec) { \
        DISPATCH_SCAN_FLAGS(weight_t, kNSteps, kNWarps, true, true, kSingleChunk, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse); \
    } else if (aligned16) { \
        DISPATCH_SCAN_FLAGS(weight_t, kNSteps, kNWarps, true, false, kSingleChunk, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse); \
    } else { \
        DISPATCH_SCAN_FLAGS(weight_t, kNSteps, kNWarps, false, false, kSingleChunk, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse); \
    }

struct DecoupledScratchEntry {
    int device = -1;
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    size_t capBytes = 0;
    int* counterPtr = nullptr;
    size_t counterCapBytes = 0;
    int gen = 1;
};

static inline TileState* get_decoupled_scratch(
    int device,
    cudaStream_t stream,
    size_t needStateBytes,
    size_t needCounterBytes,
    at::Tensor& fallbackStateHolder,
    at::Tensor& fallbackCounterHolder,
    const at::TensorOptions& opts,
    int& genReady1,
    int*& outCounters
) {
    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    if (cudaStreamGetCaptureInfo(stream, &capStatus, nullptr) != cudaSuccess ||
        capStatus != cudaStreamCaptureStatusNone ||
        needStateBytes > (16ULL << 20)) {
        genReady1 = 1;
        fallbackStateHolder = at::empty({static_cast<int64_t>((needStateBytes + 3) / 4)}, opts);
        fallbackCounterHolder = at::empty({static_cast<int64_t>((needCounterBytes + 3) / 4)}, opts);
        AT_CUDA_CHECK(cudaMemsetAsync(fallbackStateHolder.data_ptr(), 0, needStateBytes, stream));
        AT_CUDA_CHECK(cudaMemsetAsync(fallbackCounterHolder.data_ptr(), 0, needCounterBytes, stream));
        outCounters = reinterpret_cast<int*>(fallbackCounterHolder.data_ptr());
        return reinterpret_cast<TileState*>(fallbackStateHolder.data_ptr());
    }

    static std::mutex mu;
    static std::vector<DecoupledScratchEntry> entries;
    std::lock_guard<std::mutex> lock(mu);

    DecoupledScratchEntry* found = nullptr;
    for (auto& e : entries) {
        if (e.device == device && e.stream == stream) {
            found = &e;
            break;
        }
    }
    if (!found && entries.size() < 32) {
        entries.push_back(DecoupledScratchEntry{device, stream, nullptr, 0, nullptr, 0, 1});
        found = &entries.back();
    } else if (!found) {
        for (auto& e : entries) {
            if (e.device == device && cudaStreamQuery(e.stream) == cudaSuccess) {
                e.stream = stream;
                found = &e;
                break;
            }
        }
    }
    if (!found) {
        genReady1 = 1;
        fallbackStateHolder = at::empty({static_cast<int64_t>((needStateBytes + 3) / 4)}, opts);
        fallbackCounterHolder = at::empty({static_cast<int64_t>((needCounterBytes + 3) / 4)}, opts);
        AT_CUDA_CHECK(cudaMemsetAsync(fallbackStateHolder.data_ptr(), 0, needStateBytes, stream));
        AT_CUDA_CHECK(cudaMemsetAsync(fallbackCounterHolder.data_ptr(), 0, needCounterBytes, stream));
        outCounters = reinterpret_cast<int*>(fallbackCounterHolder.data_ptr());
        return reinterpret_cast<TileState*>(fallbackStateHolder.data_ptr());
    }

    if (found->capBytes < needStateBytes) {
        if (found->ptr != nullptr) {
            AT_CUDA_CHECK(cudaStreamSynchronize(stream));
            AT_CUDA_CHECK(cudaFree(found->ptr));
            found->ptr = nullptr;
            found->capBytes = 0;
        }
        size_t allocBytes = (needStateBytes + 4095) & ~size_t(4095);
        AT_CUDA_CHECK(cudaMalloc(&found->ptr, allocBytes));
        AT_CUDA_CHECK(cudaMemsetAsync(found->ptr, 0, allocBytes, stream));
        found->capBytes = allocBytes;
        found->gen = 1;
    } else if (found->gen >= 500000000) {
        AT_CUDA_CHECK(cudaMemsetAsync(found->ptr, 0, found->capBytes, stream));
        found->gen = 1;
    }

    if (found->counterCapBytes < needCounterBytes) {
        if (found->counterPtr != nullptr) {
            AT_CUDA_CHECK(cudaStreamSynchronize(stream));
            AT_CUDA_CHECK(cudaFree(found->counterPtr));
            found->counterPtr = nullptr;
            found->counterCapBytes = 0;
        }
        size_t allocCounterBytes = (needCounterBytes + 4095) & ~size_t(4095);
        AT_CUDA_CHECK(cudaMalloc(&found->counterPtr, allocCounterBytes));
        AT_CUDA_CHECK(cudaMemsetAsync(found->counterPtr, 0, allocCounterBytes, stream));
        found->counterCapBytes = allocCounterBytes;
    }

    genReady1 = found->gen * 2 + 1;
    found->gen += 1;
    outCounters = found->counterPtr;
    return reinterpret_cast<TileState*>(found->ptr);
}

template <typename weight_t, int kNSteps, bool kAligned16, bool kExactVec, bool kBackward, bool kReverse>
static inline int select_decoupled_warps(int device) {
    constexpr int kMaxCachedDevices = 64;
    static std::atomic<int> cache[kMaxCachedDevices];
    if (device >= 0 && device < kMaxCachedDevices) {
        const int cached = cache[device].load(std::memory_order_relaxed);
        if (cached != 0) {
            return cached;
        }
    }

    int bestWarps = 16;
    int bestActiveThreads = -1;
    int bestBlocksPerSM = 0;

    auto evaluate = [&](auto warpsTag) {
        constexpr int kW = decltype(warpsTag)::value;
        int blocksPerSM = 0;
        const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocksPerSM,
            scan_decoupled<weight_t, kNSteps, kW, kAligned16, kExactVec, kBackward, kReverse>,
            kW * 32,
            0
        );
        if (err == cudaSuccess && blocksPerSM > 0) {
            const int activeThreads = blocksPerSM * kW * 32;
            const bool candMultiBlock = (blocksPerSM >= 2);
            const bool bestMultiBlock = (bestBlocksPerSM >= 2);
            const bool better =
                (activeThreads > bestActiveThreads) ||
                (activeThreads == bestActiveThreads && candMultiBlock != bestMultiBlock && candMultiBlock) ||
                (activeThreads == bestActiveThreads && candMultiBlock == bestMultiBlock && kW > bestWarps);
            if (better) {
                bestActiveThreads = activeThreads;
                bestBlocksPerSM = blocksPerSM;
                bestWarps = kW;
            }
        } else {
            cudaGetLastError();
        }
    };

    evaluate(std::integral_constant<int, 16>{});
    evaluate(std::integral_constant<int, 24>{});
    evaluate(std::integral_constant<int, 32>{});

    if (device >= 0 && device < kMaxCachedDevices) {
        cache[device].store(bestWarps, std::memory_order_relaxed);
    }
    return bestWarps;
}

template <typename weight_t, int kNSteps, int kNWarpsPerBlock, bool kAligned16, bool kExactVec, bool kBackward, bool kReverse, bool kSingleChunk>
static inline int get_scan_active_blocks_per_sm(int device) {
    constexpr int kMaxCachedDevices = 64;
    static std::atomic<int> cache[kMaxCachedDevices];
    if (device >= 0 && device < kMaxCachedDevices) {
        const int cached = cache[device].load(std::memory_order_relaxed);
        if (cached != 0) {
            return cached;
        }
    }

    int blocksPerSM = 0;
    const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocksPerSM,
        scan<weight_t, kNSteps, kNWarpsPerBlock, kAligned16, kExactVec, kBackward, kReverse, kSingleChunk>,
        kNWarpsPerBlock * 32,
        0
    );
    if (err != cudaSuccess || blocksPerSM <= 0) {
        cudaGetLastError();
        blocksPerSM = 2;
    }

    if (device >= 0 && device < kMaxCachedDevices) {
        cache[device].store(blocksPerSM, std::memory_order_relaxed);
    }
    return blocksPerSM;
}

template <typename weight_t, typename torch_weight_t, int kTileSteps, bool kAligned16, bool kExactVec, bool kBackward, bool kReverse>
static inline bool try_dispatch_decoupled_typed(
    int device,
    int sm_count,
    cudaStream_t stream,
    const at::Tensor& gates,
    const at::Tensor& tokens,
    const at::Tensor& out,
    const void* output,
    void* gateGradOut,
    int64_t dim_stride,
    int64_t num_seqs,
    int seqlen,
    int maxPaddedLen,
    int scanActiveBlocksPerSM
) {
    const int kTileWarps = select_decoupled_warps<weight_t, kTileSteps, kAligned16, kExactVec, kBackward, kReverse>(device);
    const int tileLen = kTileWarps * 32 * kTileSteps;
    const int nTiles = (maxPaddedLen + tileLen - 1) / tileLen;

    const int satBlocksPerSM = std::min(scanActiveBlocksPerSM, 2);
    const int satWaveBlocks = std::max(1, sm_count * satBlocksPerSM);
    const int64_t waves = (num_seqs + satWaveBlocks - 1) / satWaveBlocks;
    const bool lowWaveUtil = (waves <= 2) && (num_seqs * 4 < waves * satWaveBlocks * 3);
    const bool useDecoupled =
        (nTiles >= 4) &&
        (num_seqs <= 65535) &&
        (num_seqs < satWaveBlocks || (lowWaveUtil && nTiles >= 8));

    if (!useDecoupled) {
        return false;
    }

    const size_t needStateBytes = static_cast<size_t>(num_seqs) * static_cast<size_t>(nTiles) * sizeof(TileState);
    const size_t needCounterBytes = static_cast<size_t>(num_seqs) * sizeof(int);
    at::Tensor fallbackStateHolder;
    at::Tensor fallbackCounterHolder;
    int genReady1 = 1;
    int* tileCounters = nullptr;
    TileState* allStates = get_decoupled_scratch(
        device, stream, needStateBytes, needCounterBytes,
        fallbackStateHolder, fallbackCounterHolder,
        gates.options().dtype(at::kInt), genReady1, tileCounters
    );

    dim3 grid(static_cast<unsigned int>(nTiles), static_cast<unsigned int>(num_seqs));
    const auto* gatesPtr = reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>());
    const auto* tokensPtr = reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>());
    auto* outPtr = reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>());
    const auto* outputPtr = kBackward ? reinterpret_cast<const weight_t*>(output) : nullptr;
    auto* gateGradPtr = kBackward ? reinterpret_cast<weight_t*>(gateGradOut) : nullptr;

    if (kTileWarps == 32) {
        scan_decoupled<weight_t, kTileSteps, 32, kAligned16, kExactVec, kBackward, kReverse><<<grid, 32 * 32, 0, stream>>>(
            gatesPtr, tokensPtr, outPtr, outputPtr, gateGradPtr,
            allStates, tileCounters, dim_stride, seqlen, nTiles, genReady1
        );
    } else if (kTileWarps == 24) {
        scan_decoupled<weight_t, kTileSteps, 24, kAligned16, kExactVec, kBackward, kReverse><<<grid, 24 * 32, 0, stream>>>(
            gatesPtr, tokensPtr, outPtr, outputPtr, gateGradPtr,
            allStates, tileCounters, dim_stride, seqlen, nTiles, genReady1
        );
    } else {
        scan_decoupled<weight_t, kTileSteps, 16, kAligned16, kExactVec, kBackward, kReverse><<<grid, 16 * 32, 0, stream>>>(
            gatesPtr, tokensPtr, outPtr, outputPtr, gateGradPtr,
            allStates, tileCounters, dim_stride, seqlen, nTiles, genReady1
        );
    }
    return true;
}

template <typename weight_t, typename torch_weight_t, int kTileSteps, bool kAligned16, bool kExactVec>
static inline bool try_dispatch_decoupled_dir(
    int device,
    int sm_count,
    cudaStream_t stream,
    const at::Tensor& gates,
    const at::Tensor& tokens,
    const at::Tensor& out,
    const void* output,
    void* gateGradOut,
    int64_t dim_stride,
    int64_t num_seqs,
    int seqlen,
    int maxPaddedLen,
    bool reverse,
    int& outFullWaveBlocks
) {
    constexpr int kVecElems = VecTraits<weight_t>::kVecElems;
    auto queryFallbackBlocks = [&]() -> int {
        if (maxPaddedLen <= 512 * kVecElems) {
            if (output) {
                return get_scan_active_blocks_per_sm<weight_t, kVecElems, 16, kAligned16, kExactVec, true, true, true>(device);
            } else if (reverse) {
                return get_scan_active_blocks_per_sm<weight_t, kVecElems, 16, kAligned16, kExactVec, false, true, true>(device);
            } else {
                return get_scan_active_blocks_per_sm<weight_t, kVecElems, 16, kAligned16, kExactVec, false, false, true>(device);
            }
        } else if constexpr (sizeof(weight_t) == 4) {
            if (output) {
                return get_scan_active_blocks_per_sm<weight_t, 2 * kVecElems, 8, kAligned16, kExactVec, true, true, false>(device);
            } else if (reverse) {
                return get_scan_active_blocks_per_sm<weight_t, 2 * kVecElems, 8, kAligned16, kExactVec, false, true, false>(device);
            } else {
                return get_scan_active_blocks_per_sm<weight_t, 2 * kVecElems, 8, kAligned16, kExactVec, false, false, false>(device);
            }
        } else if (output) {
            return get_scan_active_blocks_per_sm<weight_t, 2 * kVecElems, 8, kAligned16, kExactVec, true, true, false>(device);
        } else if (reverse) {
            return get_scan_active_blocks_per_sm<weight_t, kVecElems, 16, kAligned16, kExactVec, false, true, false>(device);
        } else {
            return get_scan_active_blocks_per_sm<weight_t, kVecElems, 16, kAligned16, kExactVec, false, false, false>(device);
        }
    };

    const int scanActiveBlocksPerSM = queryFallbackBlocks();
    outFullWaveBlocks = std::max(1, sm_count * scanActiveBlocksPerSM);

    if (output) {
        return try_dispatch_decoupled_typed<weight_t, torch_weight_t, kTileSteps, kAligned16, kExactVec, true, true>(
            device, sm_count, stream, gates, tokens, out, output, gateGradOut,
            dim_stride, num_seqs, seqlen, maxPaddedLen, scanActiveBlocksPerSM
        );
    } else if (reverse) {
        return try_dispatch_decoupled_typed<weight_t, torch_weight_t, kTileSteps, kAligned16, kExactVec, false, true>(
            device, sm_count, stream, gates, tokens, out, nullptr, nullptr,
            dim_stride, num_seqs, seqlen, maxPaddedLen, scanActiveBlocksPerSM
        );
    } else {
        return try_dispatch_decoupled_typed<weight_t, torch_weight_t, kTileSteps, kAligned16, kExactVec, false, false>(
            device, sm_count, stream, gates, tokens, out, nullptr, nullptr,
            dim_stride, num_seqs, seqlen, maxPaddedLen, scanActiveBlocksPerSM
        );
    }
}

template <typename weight_t, typename torch_weight_t>
void
warpscan(
    const at::Tensor &gates,
    const at::Tensor &tokens,
    const at::Tensor &out,
    const void *output,
    void *gateGradOut,
    const bool reverse
) {
    const auto strides = tokens.strides();
    const int64_t dim_stride = strides[1];
    CHECK_STRIDE(tokens);
    CHECK_STRIDE(gates);

    const auto sizes = tokens.sizes();
    const int64_t batch_size = sizes[0];
    const int64_t dim = sizes[1];
    const int seqlen = static_cast<int>(sizes[2]);

    if (batch_size == 0 || dim == 0 || seqlen == 0) {
        return;
    }

    constexpr int kVecElems = VecTraits<weight_t>::kVecElems;
    const bool aligned16 =
        (reinterpret_cast<uintptr_t>(gates.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(tokens.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) &&
        (!output || (
            (reinterpret_cast<uintptr_t>(output) % 16 == 0) &&
            (reinterpret_cast<uintptr_t>(gateGradOut) % 16 == 0)));
    const bool exactVec = aligned16 && (dim_stride % kVecElems == 0) && (seqlen % kVecElems == 0);

    const int headPadPossible = (aligned16 && (dim_stride % kVecElems != 0)) ? (kVecElems - 1) : 0;
    const int maxPaddedLen = seqlen + headPadPossible;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t num_seqs = batch_size * dim;

    if (maxPaddedLen <= 4 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, kVecElems, 4, 8, aligned16, exactVec, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 8 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, kVecElems, 8, 8, aligned16, exactVec, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 16 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, 2 * kVecElems, 8, 8, aligned16, exactVec, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 32 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, 2 * kVecElems, 16, 4, aligned16, exactVec, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 64 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, 2 * kVecElems, 32, 4, aligned16, exactVec, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 128 * kVecElems) {
        dim3 grid(static_cast<unsigned int>(num_seqs));
        DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 4, true, aligned16, exactVec, grid, 128, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
    } else if (maxPaddedLen <= 256 * kVecElems) {
        dim3 grid(static_cast<unsigned int>(num_seqs));
        DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 8, true, aligned16, exactVec, grid, 256, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
    } else {
        const int device = gates.get_device();
        const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        constexpr int kTileSteps = kVecElems;
        int fullWaveBlocks = 2 * sm_count;

        bool launchedDecoupled = false;
        if (exactVec) {
            launchedDecoupled = try_dispatch_decoupled_dir<weight_t, torch_weight_t, kTileSteps, true, true>(
                device, sm_count, stream, gates, tokens, out, output, gateGradOut,
                dim_stride, num_seqs, seqlen, maxPaddedLen, reverse, fullWaveBlocks
            );
        } else if (aligned16) {
            launchedDecoupled = try_dispatch_decoupled_dir<weight_t, torch_weight_t, kTileSteps, true, false>(
                device, sm_count, stream, gates, tokens, out, output, gateGradOut,
                dim_stride, num_seqs, seqlen, maxPaddedLen, reverse, fullWaveBlocks
            );
        } else {
            launchedDecoupled = try_dispatch_decoupled_dir<weight_t, torch_weight_t, kTileSteps, false, false>(
                device, sm_count, stream, gates, tokens, out, output, gateGradOut,
                dim_stride, num_seqs, seqlen, maxPaddedLen, reverse, fullWaveBlocks
            );
        }

        if (launchedDecoupled) {
            return;
        } else if (maxPaddedLen <= 512 * kVecElems) {
            dim3 grid(static_cast<unsigned int>(num_seqs));
            DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 16, true, aligned16, exactVec, grid, 512, stream,
                gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
        } else if ((maxPaddedLen <= 1024 * kVecElems) && (num_seqs < fullWaveBlocks)) {
            dim3 grid(static_cast<unsigned int>(num_seqs));
            DISPATCH_SCAN_ALIGN(weight_t, 2 * kVecElems, 16, true, aligned16, exactVec, grid, 512, stream,
                gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
        } else if constexpr (sizeof(weight_t) == 4) {
            dim3 grid(static_cast<unsigned int>(num_seqs));
            DISPATCH_SCAN_ALIGN(weight_t, 2 * kVecElems, 8, false, aligned16, exactVec, grid, 256, stream,
                gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
        } else if (output != nullptr) {
            dim3 grid(static_cast<unsigned int>(num_seqs));
            DISPATCH_SCAN_ALIGN(weight_t, 2 * kVecElems, 8, false, aligned16, exactVec, grid, 256, stream,
                gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
        } else {
            dim3 grid(static_cast<unsigned int>(num_seqs));
            DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 16, false, aligned16, exactVec, grid, 512, stream,
                gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
        }
    }
}

#define DISPATCH_WARPSCAN(gates, ...) \
    if (gates.scalar_type() == at::ScalarType::BFloat16) { \
        warpscan<__nv_bfloat16, at::BFloat16>(gates, __VA_ARGS__); \
    } else if (gates.scalar_type() == at::ScalarType::Half) { \
        warpscan<__half, at::Half>(gates, __VA_ARGS__); \
    } else if (gates.scalar_type() == at::ScalarType::Float) { \
        warpscan<float, float>(gates, __VA_ARGS__); \
    } else { \
        TORCH_CHECK(false && "Unsupported tensor dtype: expecting bfloat16, float16 or float32"); \
    }

at::Tensor
warpscan_forward(const at::Tensor &gates, const at::Tensor &tokens, const at::Tensor &out, const bool reverse) {
    TORCH_CHECK(tokens.is_cuda());
    TORCH_CHECK(gates.is_cuda());
    TORCH_CHECK(out.is_cuda());
    TORCH_CHECK(tokens.is_contiguous());
    TORCH_CHECK(gates.is_contiguous());
    TORCH_CHECK(out.is_contiguous());
    TORCH_CHECK(tokens.scalar_type() == gates.scalar_type());
    TORCH_CHECK(tokens.scalar_type() == out.scalar_type());
    TORCH_CHECK(tokens.sizes() == gates.sizes());
    TORCH_CHECK(tokens.sizes() == out.sizes());

    DISPATCH_WARPSCAN(gates, tokens, out, nullptr, nullptr, reverse);
    return out;
}

void
warpscan_backward(const at::Tensor &gates, const at::Tensor &output, const at::Tensor &outGrad, const at::Tensor& gateGradOut, const at::Tensor& tokenGradOut) {
    TORCH_CHECK(gates.is_cuda());
    TORCH_CHECK(output.is_cuda());
    TORCH_CHECK(outGrad.is_cuda());
    TORCH_CHECK(gateGradOut.is_cuda());
    TORCH_CHECK(tokenGradOut.is_cuda());
    TORCH_CHECK(gates.is_contiguous());
    TORCH_CHECK(output.is_contiguous());
    TORCH_CHECK(outGrad.is_contiguous());
    TORCH_CHECK(gateGradOut.is_contiguous());
    TORCH_CHECK(tokenGradOut.is_contiguous());
    TORCH_CHECK(gates.scalar_type() == output.scalar_type());
    TORCH_CHECK(gates.scalar_type() == outGrad.scalar_type());
    TORCH_CHECK(gates.scalar_type() == gateGradOut.scalar_type());
    TORCH_CHECK(gates.scalar_type() == tokenGradOut.scalar_type());
    TORCH_CHECK(gates.sizes() == output.sizes());
    TORCH_CHECK(gates.sizes() == outGrad.sizes());
    TORCH_CHECK(gates.sizes() == gateGradOut.sizes());
    TORCH_CHECK(gates.sizes() == tokenGradOut.sizes());

    DISPATCH_WARPSCAN(gates, outGrad, tokenGradOut, output.data_ptr(), gateGradOut.data_ptr(), true);
}
