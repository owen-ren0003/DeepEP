#pragma once

#include <cstdlib>
#include <string_view>

#include <c10/util/Exception.h>

#include "kernels/mega_moe/common/mega_moe_transport.hpp"

namespace deepep::megamoe {

inline uint32_t W8A8TrainingTransport(uint32_t stages)
{
    stages &= ~(MegaMoeTransport::kW8A8UdmaTuning | MegaMoeTransport::kW8A8PhasedDispatch |
                MegaMoeTransport::kW8A8UdmaSchedule);
#ifdef DEEPEP_MEGAMOE_UDMA
    const char* env = std::getenv("DEEPEP_MEGAMOE_W8A8_UDMA_TUNING");
    const std::string_view mode = env ? env : "auto";
    TORCH_CHECK(mode == "auto" || mode == "0" || mode == "1",
                "DEEPEP_MEGAMOE_W8A8_UDMA_TUNING must be auto, 0 or 1");
    const char* scheduleEnv = std::getenv("DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE");
    const std::string_view schedule = scheduleEnv ? scheduleEnv : "1";
    TORCH_CHECK(schedule == "0" || schedule == "1", "DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE must be 0 or 1");
    if (mode != "0") {
        stages |= MegaMoeTransport::kW8A8UdmaTuning;
        if (schedule == "1") stages |= MegaMoeTransport::kW8A8UdmaSchedule;
    }
#endif
    return stages;
}

inline uint32_t W8A8RuntimeContentionFlags(uint32_t epWorldSize = 0U)
{
    uint32_t flags = 0U;
    const char* commEnv = std::getenv("DEEPEP_MEGAMOE_CONCURRENT_COMM");
    if (commEnv != nullptr) {
        const std::string_view mode = commEnv;
        TORCH_CHECK(mode == "0" || mode == "1", "DEEPEP_MEGAMOE_CONCURRENT_COMM must be 0 or 1");
        // EP=2 has only a single remote peer; throttling UDMA GET/PUT windows starves single-link
        // Backward dY Dispatch without relieving multi-peer fabric contention.
        if (mode == "1" && (epWorldSize == 0U || epWorldSize > 2U)) {
            flags |= MegaMoeTransport::kContentionPaceComm;
        }
    }
    const char* l2Env = std::getenv("DEEPEP_MEGAMOE_SHARED_L2");
    if (l2Env != nullptr) {
        const std::string_view mode = l2Env;
        TORCH_CHECK(mode == "0" || mode == "1", "DEEPEP_MEGAMOE_SHARED_L2 must be 0 or 1");
        if (mode == "1") flags |= MegaMoeTransport::kContentionSharedL2;
    }
    return flags;
}

// L60 (L2-Resident Expert-Aligned m4 Wave Sizing): keep large-batch W8A8 training waves at
// 4 M-groups (24-26 MiB active scratch << 128 MiB L2) across B7, Flash, Pro, and EP=4/8.
// Suppressed when DEEPEP_MEGAMOE_SHARED_L2=1 or spatially shared AICores (< 32).
template <class T>
inline bool ApplyW8A8L60WavePolicy(T& t)
{
    const bool sharedL2 = MegaMoeTransport::UseSharedL2Guard(t.runtimeFlags) || (t.aicNum < 32U);
    if (sharedL2 || t.sharedExpertNum != 0U || t.bs < 2048U || t.moeExpertPerRank == 0U ||
        t.moeExpertPerRank > 16U || t.epWorldSize <= 2U || t.mGroupsPerWave >= 4U) {
        return false;
    }
    const uint32_t estRowsPerExp = (t.bs * t.topK) / t.moeExpertPerRank;
    const uint32_t estExpMg = (estRowsPerExp + 255U) / 256U;
    if (estExpMg < 4U) return false;
    t.mGroupsPerWave = 4U;
    return true;
}

// A Gate/Up pair is one job. Grow a Wave only within its current GMM1
// round budget, looking for an exact divisor of the nominal expert load.
// A dense workspace may join two interior Waves if this saves an AIC round.
template <class T>
inline void ConfigureW8A8Dispatch(T& t)
{
    const uint32_t groups = t.mGroupsPerWave;
    if (groups < 2U || groups % 2U || !t.aicNum || !t.moeExpertPerRank || t.scratchWaveSlots ||
        !MegaMoeTransport::UseW8A8UdmaSchedule(t.udmaStages) || !MegaMoeTransport::UseTunedDispatchWindow(t)) return;
    const uint64_t jobs = (uint64_t(t.hiddenDim) / 2U + 255U) / 256U;
    const uint64_t down = (uint64_t(t.h) + 255U) / 256U;
    const uint64_t rows = uint64_t(t.bs) * t.topK;
    const uint64_t unit = uint64_t(t.moeExpertPerRank) * 256U;
    const auto rounds = [&](uint64_t n) { return (n + t.aicNum - 1U) / t.aicNum; };
    const uint64_t budget = rounds(groups * jobs) * t.aicNum;
    const uint32_t limit = MegaMoeTransport::kMaxDispatchRows * t.aicNum / 256U;
    if (!rows || !jobs || !down) return;
    for (uint32_t edge = groups; edge <= limit && edge * jobs <= budget; edge += 2U) {
        if (rows % (unit * edge)) continue;
        t.mGroupsPerWave = edge;
        const uint32_t steady = 2U * edge;
        if (steady <= limit && rows % (unit * steady) == 0U &&
            (rounds(steady * jobs) < 2U * rounds(edge * jobs) || rounds(steady * down) < 2U * rounds(edge * down))) {
            t.mGroupsPerWave = steady;
            t.udmaStages |= MegaMoeTransport::kW8A8PhasedDispatch;
        }
        return;
    }
}

}  // namespace deepep::megamoe
