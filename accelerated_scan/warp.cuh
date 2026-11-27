#include <cstdint>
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

template <typename weight_t>
__device__ __forceinline__ void load_128(const weight_t* __restrict__ ptr, float* out);

template <>
__device__ __forceinline__ void load_128<float>(const float* __restrict__ ptr, float* out) {
    const float4 v = *reinterpret_cast<const float4*>(ptr);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

template <>
__device__ __forceinline__ void load_128<__half>(const __half* __restrict__ ptr, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f2 = __half22float2(h2[i]);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

template <>
__device__ __forceinline__ void load_128<__nv_bfloat16>(const __nv_bfloat16* __restrict__ ptr, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = __bfloat162float(bf[i]);
    }
}

template <typename weight_t>
__device__ __forceinline__ void store_128(weight_t* __restrict__ ptr, const float* vals);

template <>
__device__ __forceinline__ void store_128<float>(float* __restrict__ ptr, const float* vals) {
    float4 v;
    v.x = vals[0];
    v.y = vals[1];
    v.z = vals[2];
    v.w = vals[3];
    *reinterpret_cast<float4*>(ptr) = v;
}

template <>
__device__ __forceinline__ void store_128<__half>(__half* __restrict__ ptr, const float* vals) {
    uint4 raw;
    __half2* h2 = reinterpret_cast<__half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        h2[i] = __floats2half2_rn(vals[2 * i], vals[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(ptr) = raw;
}

template <>
__device__ __forceinline__ void store_128<__nv_bfloat16>(__nv_bfloat16* __restrict__ ptr, const float* vals) {
    uint4 raw;
    __nv_bfloat16* bf = reinterpret_cast<__nv_bfloat16*>(&raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bf[i] = __float2bfloat16_rn(vals[i]);
    }
    *reinterpret_cast<uint4*>(ptr) = raw;
}

template <typename weight_t, int kNSteps, bool kAligned16>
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
            load_128<weight_t>(seqPtr + elemIdx, vals);
            return;
        }
    }
    if constexpr (kAligned16 && (kNSteps % kVecElems == 0)) {
        #pragma unroll
        for (int v = 0; v < kNSteps / kVecElems; ++v) {
            const int subIdx = elemIdx + v * kVecElems;
            if (subIdx >= 0 && subIdx + kVecElems <= seqlen) {
                load_128<weight_t>(seqPtr + subIdx, vals + v * kVecElems);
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

template <typename weight_t, int kNSteps, bool kAligned16>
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
            store_128<weight_t>(seqPtr + elemIdx, vals);
            return;
        }
    }
    if constexpr (kAligned16 && (kNSteps % kVecElems == 0)) {
        #pragma unroll
        for (int v = 0; v < kNSteps / kVecElems; ++v) {
            const int subIdx = elemIdx + v * kVecElems;
            if (subIdx >= 0 && subIdx + kVecElems <= seqlen) {
                store_128<weight_t>(seqPtr + subIdx, vals + v * kVecElems);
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

template <typename weight_t, int kNSteps, int kSubWarpWidth, int kWarpsPerBlock, bool kAligned16, bool kBackward, bool kReverse>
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
    if constexpr (kSubWarpWidth == 32) {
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

    float g[kNSteps];
    float t[kNSteps];
    if (kSubWarpWidth == 32 || validSeq) {
        load_vec<weight_t, kNSteps, kAligned16>(seqGates, elemIdx, seqlen, 1.0f, g);
        load_vec<weight_t, kNSteps, kAligned16>(seqTokens, elemIdx, seqlen, 0.0f, t);
    } else {
        #pragma unroll
        for (int i = 0; i < kNSteps; ++i) {
            g[i] = 1.0f;
            t[i] = 0.0f;
        }
    }

    float scanGate[kNSteps];
    if constexpr (kBackward) {
        const float gUp = __shfl_up_sync(0xffffffff, g[0], 1, kSubWarpWidth);
        float gNext = 1.0f;
        if (kSubWarpWidth == 32 || validSeq) {
            if (subLaneId > 0) {
                gNext = gUp;
            } else {
                const int nextIdx = elemIdx + kNSteps;
                gNext = (nextIdx >= 0 && nextIdx < seqlen) ? to_float(seqGates[nextIdx]) : 1.0f;
            }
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
        store_vec<weight_t, kNSteps, kAligned16>(seqResult, elemIdx, seqlen, outVals);
    }

    if constexpr (kBackward) {
        float o[kNSteps];
        if (kSubWarpWidth == 32 || validSeq) {
            load_vec<weight_t, kNSteps, kAligned16>(seqOutput, elemIdx, seqlen, 0.0f, o);
        } else {
            #pragma unroll
            for (int i = 0; i < kNSteps; ++i) {
                o[i] = 0.0f;
            }
        }
        const float oDn = __shfl_down_sync(0xffffffff, o[kNSteps - 1], 1, kSubWarpWidth);
        if (kSubWarpWidth == 32 || validSeq) {
            float oPrev;
            if (subLaneId < kSubWarpWidth - 1) {
                oPrev = oDn;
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
            store_vec<weight_t, kNSteps, kAligned16>(seqGateGradOut, elemIdx, seqlen, gateGrad);
        }
    }
}

template <typename weight_t, int kNSteps, int kNWarpsPerBlock, bool kAligned16, bool kBackward, bool kReverse>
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
    bool fullChunk,
    float& h0,
    float* warpLastGate,
    float* warpLastToken,
    float* warpPrefixToken
) {
    float g[kNSteps];
    float t[kNSteps];
    load_vec<weight_t, kNSteps, kAligned16>(seqGates, elemIdx, seqlen, 1.0f, g, fullChunk);
    load_vec<weight_t, kNSteps, kAligned16>(seqTokens, elemIdx, seqlen, 0.0f, t, fullChunk);

    float scanGate[kNSteps];
    if constexpr (kBackward) {
        const float gUp = __shfl_up_sync(0xffffffff, g[0], 1);
        float gNext;
        if (laneId > 0) {
            gNext = gUp;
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
    store_vec<weight_t, kNSteps, kAligned16>(seqResult, elemIdx, seqlen, outVals, fullChunk);

    if constexpr (kBackward) {
        float o[kNSteps];
        load_vec<weight_t, kNSteps, kAligned16>(seqOutput, elemIdx, seqlen, 0.0f, o, fullChunk);
        const float oDn = __shfl_down_sync(0xffffffff, o[kNSteps - 1], 1);
        float oPrev;
        if (laneId < 31) {
            oPrev = oDn;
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
        store_vec<weight_t, kNSteps, kAligned16>(seqGateGradOut, elemIdx, seqlen, gateGrad, fullChunk);
    }
}

template <typename weight_t, int kNSteps, int kNWarpsPerBlock, bool kAligned16, bool kBackward, bool kReverse, bool kSingleChunk>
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

    const int64_t seqoffset = static_cast<int64_t>(blockIdx.x) * dim_stride;
    const weight_t* __restrict__ seqGates = gates + seqoffset;
    const weight_t* __restrict__ seqTokens = tokens + seqoffset;
    weight_t* __restrict__ seqResult = result + seqoffset;
    const weight_t* __restrict__ seqOutput = kBackward ? (output + seqoffset) : nullptr;
    weight_t* __restrict__ seqGateGradOut = kBackward ? (gateGradOut + seqoffset) : nullptr;

    const int warpId = threadIdx.x / 32;
    const int laneId = threadIdx.x % 32;

    const int headPad = kAligned16 ? static_cast<int>(seqoffset & (kVecElems - 1)) : 0;
    const int totalElems = headPad + seqlen;
    const int paddedTotal = kAligned16
        ? (((totalElems + kVecElems - 1) / kVecElems) * kVecElems)
        : seqlen;

    const int nChunks = kSingleChunk
        ? 1
        : (((kReverse ? paddedTotal : totalElems) + kChunkLen - 1) / kChunkLen);

    float h0 = 0.0f;

    for (int chunk = 0; chunk < nChunks; ++chunk) {
        if constexpr (!kSingleChunk && (kNWarpsPerBlock > 1)) {
            const int rem = (kReverse ? paddedTotal : totalElems) - chunk * kChunkLen;
            if (rem <= 32 * kNSteps) {
                if (warpId == 0) {
                    const int elemIdx = kReverse
                        ? ((paddedTotal - headPad - chunk * kChunkLen) - (laneId + 1) * kNSteps)
                        : (-headPad + chunk * kChunkLen + laneId * kNSteps);
                    process_chunk<weight_t, kNSteps, 1, kAligned16, kBackward, kReverse>(
                        seqGates, seqTokens, seqResult, seqOutput, seqGateGradOut,
                        elemIdx, seqlen, 0, laneId, 1, false, h0,
                        warpLastGate, warpLastToken, warpPrefixToken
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

        process_chunk<weight_t, kNSteps, kNWarpsPerBlock, kAligned16, kBackward, kReverse>(
            seqGates, seqTokens, seqResult, seqOutput, seqGateGradOut,
            elemIdx, seqlen, warpId, laneId, nChunks, fullChunk, h0,
            warpLastGate, warpLastToken, warpPrefixToken
        );
    }
}

template <typename weight_t, int kNSteps, int kNWarpsPerBlock, bool kAligned16, bool kBackward, bool kReverse>
__global__ void scan_decoupled(
    const weight_t* __restrict__ gates,
    const weight_t* __restrict__ tokens,
    weight_t* __restrict__ result,
    const weight_t* __restrict__ output,
    weight_t* __restrict__ gateGradOut,
    int* __restrict__ counters,
    TileState* __restrict__ allStates,
    const int64_t dim_stride,
    const int seqlen,
    const int stateStride
) {
    constexpr int kVecElems = VecTraits<weight_t>::kVecElems;
    constexpr int kTileLen = kNWarpsPerBlock * 32 * kNSteps;

    __shared__ int s_tileIdx;
    __shared__ float warpLastGate[kNWarpsPerBlock];
    __shared__ float warpLastToken[kNWarpsPerBlock];
    __shared__ float warpExclGate[kNWarpsPerBlock];
    __shared__ float warpExclToken[kNWarpsPerBlock];
    __shared__ float s_tileCarry;

    const int64_t seqId = static_cast<int64_t>(blockIdx.y);
    if (threadIdx.x == 0) {
        s_tileIdx = atomicAdd(&counters[seqId], 1);
    }
    __syncthreads();

    const int tileIdx = s_tileIdx;
    const int64_t seqoffset = seqId * dim_stride;
    const int headPad = kAligned16 ? static_cast<int>(seqoffset & (kVecElems - 1)) : 0;
    const int totalElems = headPad + seqlen;
    const int paddedTotal = kAligned16
        ? (((totalElems + kVecElems - 1) / kVecElems) * kVecElems)
        : seqlen;

    const int myTiles = ((kReverse ? paddedTotal : totalElems) + kTileLen - 1) / kTileLen;
    if (tileIdx >= myTiles) {
        return;
    }

    const weight_t* __restrict__ seqGates = gates + seqoffset;
    const weight_t* __restrict__ seqTokens = tokens + seqoffset;
    weight_t* __restrict__ seqResult = result + seqoffset;
    const weight_t* __restrict__ seqOutput = kBackward ? (output + seqoffset) : nullptr;
    weight_t* __restrict__ seqGateGradOut = kBackward ? (gateGradOut + seqoffset) : nullptr;
    TileState* seqStates = allStates + seqId * stateStride;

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
    load_vec<weight_t, kNSteps, kAligned16>(seqGates, elemIdx, seqlen, 1.0f, g, fullChunk);
    load_vec<weight_t, kNSteps, kAligned16>(seqTokens, elemIdx, seqlen, 0.0f, t, fullChunk);

    float scanGate[kNSteps];
    if constexpr (kBackward) {
        const float gUp = __shfl_up_sync(0xffffffff, g[0], 1);
        float gNext;
        if (laneId > 0) {
            gNext = gUp;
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

        if (laneId == kNWarpsPerBlock - 1) {
            const float aggG = bg;
            const float aggT = bt;
            if (tileIdx == 0) {
                seqStates[0].inclToken = aggT;
                st_release_gpu(&seqStates[0].status, 2);
                s_tileCarry = 0.0f;
            } else {
                seqStates[tileIdx].aggGate = aggG;
                seqStates[tileIdx].aggToken = aggT;
                st_release_gpu(&seqStates[tileIdx].status, 1);

                float lbG = 1.0f;
                float lbT = 0.0f;
                for (int j = tileIdx - 1; j >= 0; --j) {
                    int st = ld_acquire_gpu(&seqStates[j].status);
                    while (st == 0) {
                    #if __CUDA_ARCH__ >= 700
                        __nanosleep(32);
                    #endif
                        st = ld_acquire_gpu(&seqStates[j].status);
                    }
                    if (st == 2) {
                        const float predIncl = __ldcg(&seqStates[j].inclToken);
                        const float tileCarry = predIncl * lbG + lbT;
                        seqStates[tileIdx].inclToken = tileCarry * aggG + aggT;
                        st_release_gpu(&seqStates[tileIdx].status, 2);
                        s_tileCarry = tileCarry;
                        break;
                    } else {
                        const float pG = __ldcg(&seqStates[j].aggGate);
                        const float pT = __ldcg(&seqStates[j].aggToken);
                        lbT = pT * lbG + lbT;
                        lbG = pG * lbG;
                    }
                }
            }
        }
    }
    __syncthreads();

    const float tileCarry = s_tileCarry;
    const float prevWarpToken = tileCarry * warpExclGate[warpId] + warpExclToken[warpId];
    const float h_in = prevWarpToken * exG + exT;

    float outVals[kNSteps];
    #pragma unroll
    for (int i = 0; i < kNSteps; ++i) {
        outVals[i] = h_in * localGate[i] + localToken[i];
    }
    store_vec<weight_t, kNSteps, kAligned16>(seqResult, elemIdx, seqlen, outVals, fullChunk);

    if constexpr (kBackward) {
        float o[kNSteps];
        load_vec<weight_t, kNSteps, kAligned16>(seqOutput, elemIdx, seqlen, 0.0f, o, fullChunk);
        const float oDn = __shfl_down_sync(0xffffffff, o[kNSteps - 1], 1);
        float oPrev;
        if (laneId < 31) {
            oPrev = oDn;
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
        store_vec<weight_t, kNSteps, kAligned16>(seqGateGradOut, elemIdx, seqlen, gateGrad, fullChunk);
    }
}

#define DISPATCH_SHORT_FLAGS(weight_t, kNSteps, kSubWarpWidth, kWarps, kAligned16, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse) \
    do { \
        constexpr int kSeqsPerBlock = kWarps * (32 / kSubWarpWidth); \
        dim3 shortGrid(static_cast<unsigned int>((num_seqs + kSeqsPerBlock - 1) / kSeqsPerBlock)); \
        constexpr int shortThreads = kWarps * 32; \
        if (output) { \
            scan_short<weight_t, kNSteps, kSubWarpWidth, kWarps, kAligned16, true, true><<<shortGrid, shortThreads, 0, stream>>>( \
                reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
                reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
                reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
                reinterpret_cast<const weight_t*>(output), \
                reinterpret_cast<weight_t*>(gateGradOut), \
                dim_stride, num_seqs, seqlen \
            ); \
        } else if (reverse) { \
            scan_short<weight_t, kNSteps, kSubWarpWidth, kWarps, kAligned16, false, true><<<shortGrid, shortThreads, 0, stream>>>( \
                reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
                reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
                reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
                nullptr, nullptr, \
                dim_stride, num_seqs, seqlen \
            ); \
        } else { \
            scan_short<weight_t, kNSteps, kSubWarpWidth, kWarps, kAligned16, false, false><<<shortGrid, shortThreads, 0, stream>>>( \
                reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
                reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
                reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
                nullptr, nullptr, \
                dim_stride, num_seqs, seqlen \
            ); \
        } \
    } while (0)

#define DISPATCH_SHORT_ALIGN(weight_t, kNSteps, kSubWarpWidth, kWarps, aligned16, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse) \
    if (aligned16) { \
        DISPATCH_SHORT_FLAGS(weight_t, kNSteps, kSubWarpWidth, kWarps, true, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse); \
    } else { \
        DISPATCH_SHORT_FLAGS(weight_t, kNSteps, kSubWarpWidth, kWarps, false, stream, gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse); \
    }

#define DISPATCH_SCAN_FLAGS(weight_t, kNSteps, kNWarps, kAligned16, kSingleChunk, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse) \
    if (output) { \
        scan<weight_t, kNSteps, kNWarps, kAligned16, true, true, kSingleChunk><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(output), \
            reinterpret_cast<weight_t*>(gateGradOut), \
            dim_stride, seqlen \
        ); \
    } else if (reverse) { \
        scan<weight_t, kNSteps, kNWarps, kAligned16, false, true, kSingleChunk><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            nullptr, nullptr, \
            dim_stride, seqlen \
        ); \
    } else { \
        scan<weight_t, kNSteps, kNWarps, kAligned16, false, false, kSingleChunk><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            nullptr, nullptr, \
            dim_stride, seqlen \
        ); \
    }

#define DISPATCH_SCAN_ALIGN(weight_t, kNSteps, kNWarps, kSingleChunk, aligned16, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse) \
    if (aligned16) { \
        DISPATCH_SCAN_FLAGS(weight_t, kNSteps, kNWarps, true, kSingleChunk, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse); \
    } else { \
        DISPATCH_SCAN_FLAGS(weight_t, kNSteps, kNWarps, false, kSingleChunk, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse); \
    }

#define DISPATCH_DECOUPLED_FLAGS(weight_t, kNSteps, kNWarps, kAligned16, grid, kNThreads, stream, gates, tokens, out, output, gateGradOut, counters, allStates, dim_stride, seqlen, nTiles, reverse) \
    if (output) { \
        scan_decoupled<weight_t, kNSteps, kNWarps, kAligned16, true, true><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(output), \
            reinterpret_cast<weight_t*>(gateGradOut), \
            counters, allStates, dim_stride, seqlen, nTiles \
        ); \
    } else if (reverse) { \
        scan_decoupled<weight_t, kNSteps, kNWarps, kAligned16, false, true><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            nullptr, nullptr, \
            counters, allStates, dim_stride, seqlen, nTiles \
        ); \
    } else { \
        scan_decoupled<weight_t, kNSteps, kNWarps, kAligned16, false, false><<<grid, kNThreads, 0, stream>>>( \
            reinterpret_cast<const weight_t*>(gates.data_ptr<torch_weight_t>()), \
            reinterpret_cast<const weight_t*>(tokens.data_ptr<torch_weight_t>()), \
            reinterpret_cast<weight_t*>(out.data_ptr<torch_weight_t>()), \
            nullptr, nullptr, \
            counters, allStates, dim_stride, seqlen, nTiles \
        ); \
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

    const int headPadPossible = (aligned16 && (dim_stride % kVecElems != 0)) ? (kVecElems - 1) : 0;
    const int maxPaddedLen = seqlen + headPadPossible;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t num_seqs = batch_size * dim;

    if (maxPaddedLen <= 4 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, kVecElems, 4, 8, aligned16, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 8 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, kVecElems, 8, 8, aligned16, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 16 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, kVecElems, 16, 4, aligned16, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 32 * kVecElems) {
        DISPATCH_SHORT_ALIGN(weight_t, kVecElems, 32, 4, aligned16, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, num_seqs, seqlen, reverse);
    } else if (maxPaddedLen <= 64 * kVecElems) {
        dim3 grid(static_cast<unsigned int>(num_seqs));
        DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 2, true, aligned16, grid, 64, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
    } else if (maxPaddedLen <= 128 * kVecElems) {
        dim3 grid(static_cast<unsigned int>(num_seqs));
        DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 4, true, aligned16, grid, 128, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
    } else if (maxPaddedLen <= 256 * kVecElems) {
        dim3 grid(static_cast<unsigned int>(num_seqs));
        DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 8, true, aligned16, grid, 256, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
    } else if (maxPaddedLen <= 512 * kVecElems) {
        dim3 grid(static_cast<unsigned int>(num_seqs));
        DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 16, true, aligned16, grid, 512, stream,
            gates, tokens, out, output, gateGradOut, dim_stride, seqlen, reverse);
    } else {
        constexpr int kTileWarps = 32;
        constexpr int kTileLen = kTileWarps * 32 * kVecElems;
        const int nTiles = (maxPaddedLen + kTileLen - 1) / kTileLen;
        const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

        if (num_seqs < 2 * sm_count && nTiles >= 4) {
            const int64_t counterInts = ((num_seqs + 3) / 4) * 4;
            auto scratch = at::empty({counterInts + num_seqs * static_cast<int64_t>(nTiles) * 4},
                                     gates.options().dtype(at::kInt));
            AT_CUDA_CHECK(cudaMemsetAsync(scratch.data_ptr(), 0, scratch.nbytes(), stream));
            int* counters = scratch.data_ptr<int>();
            TileState* allStates = reinterpret_cast<TileState*>(counters + counterInts);
            dim3 grid(static_cast<unsigned int>(nTiles), static_cast<unsigned int>(num_seqs));
            if (aligned16) {
                DISPATCH_DECOUPLED_FLAGS(weight_t, kVecElems, kTileWarps, true, grid, 1024, stream,
                    gates, tokens, out, output, gateGradOut, counters, allStates, dim_stride, seqlen, nTiles, reverse);
            } else {
                DISPATCH_DECOUPLED_FLAGS(weight_t, kVecElems, kTileWarps, false, grid, 1024, stream,
                    gates, tokens, out, output, gateGradOut, counters, allStates, dim_stride, seqlen, nTiles, reverse);
            }
        } else {
            dim3 grid(static_cast<unsigned int>(num_seqs));
            DISPATCH_SCAN_ALIGN(weight_t, kVecElems, 16, false, aligned16, grid, 512, stream,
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
