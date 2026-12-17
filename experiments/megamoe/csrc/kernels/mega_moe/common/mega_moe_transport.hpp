// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace MegaMoeTransport {
enum Stage : uint32_t {
    ForwardDispatch = 1U,
    ForwardCombine = 2U,
    BackwardRedispatch = 4U,
    BackwardDispatch = 8U,
    BackwardCombine = 16U
};
#ifdef DEEPEP_MEGAMOE_UDMA
constexpr uint32_t kTrainingDefault = ForwardDispatch | ForwardCombine | BackwardRedispatch |
                                     BackwardDispatch | BackwardCombine;
#else
constexpr uint32_t kTrainingDefault = 0;
#endif
constexpr uint32_t kBF16Default = kTrainingDefault;
constexpr uint32_t kW8A8Default = kTrainingDefault;
// Internal launch flags. Public transport masks use only the five stage bits.
constexpr uint32_t kW8A8UdmaTuning = 1U << 5;
constexpr uint32_t kW8A8PhasedDispatch = 1U << 6;
constexpr uint32_t kW8A8UdmaSchedule = 1U << 7;
// Opt-in runtime contention guards (carried in MegaMoeTilingData::runtimeFlags and TrainParams::udmaStages).
constexpr uint32_t kContentionPaceComm = 1U << 8;
constexpr uint32_t kContentionSharedL2 = 1U << 9;
constexpr uint32_t kLegacyDispatchWindowRows = 24U;
constexpr uint32_t kMaxDispatchRows = 128U;
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseConcurrentCommPacing(uint32_t flags)
{
    return (flags & kContentionPaceComm) != 0U;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseSharedL2Guard(uint32_t flags)
{
    return (flags & kContentionSharedL2) != 0U;
}

// Full-mesh single-node EP (e.g. EP=8 intra-node) is compute-bound, so coarser Forward UDMA
// Combine/Dispatch turns and 8-WQE Combine doorbells keep AIV1 ahead of Cube waves.
// Low-peer (EP<8) and multi-node (worldSize > ranksPerNode, e.g. EP=16/32) are wire-bound:
// keep fine-grained RX/TX interleaving and 4-WQE PutForwardRows to avoid mid-Dispatch flush
// stalls and burst congestion.
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseCoarseForwardCommTurns(uint32_t worldSize, uint32_t ranksPerNode, uint32_t runtimeFlags = 0U)
{
    if (UseConcurrentCommPacing(runtimeFlags)) return false;
    if (worldSize < 8U) return false;
    return ranksPerNode > 0U ? (worldSize <= ranksPerNode) : (worldSize == 8U);
}
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8UdmaTuning(uint32_t stages)
{
    return (stages & kW8A8UdmaTuning) != 0;
}

inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseW8A8UdmaSchedule(uint32_t stages)
{
    return UseW8A8UdmaTuning(stages) && (stages & kW8A8UdmaSchedule);
}

template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UseTunedDispatchWindow(const T& t)
{
    return t.topkWeightsPrefetch && (t.udmaStages & ForwardDispatch) &&
           UseW8A8UdmaTuning(t.udmaStages);
}

// A naturally wide plan is still fixed-width. Only the training launch can opt in.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
bool UsePhasedDispatch(const T& t)
{
    return UseW8A8UdmaSchedule(t.udmaStages) && (t.udmaStages & kW8A8PhasedDispatch) && t.mGroupsPerWave >= 4U &&
           t.scratchWaveSlots == 0U && UseTunedDispatchWindow(t);
}

// Host staging, receive ring and turn share one upper bound, including both edge Waves.
template <class T>
inline __attribute__((always_inline))
#if defined(__NPU_DEVICE__)
__aicore__
#endif
uint32_t TunedDispatchWindowRows(const T& t)
{
    if (!UseW8A8UdmaSchedule(t.udmaStages)) return kLegacyDispatchWindowRows;
    if (UsePhasedDispatch(t)) {
        return (t.mGroupsPerWave * 256U + t.aicNum - 1U) / t.aicNum;
    }
    return t.mGroupsPerWave == 8U ? 64U : 48U;
}
}  // namespace MegaMoeTransport
