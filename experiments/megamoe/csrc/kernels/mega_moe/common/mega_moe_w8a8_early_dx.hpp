// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_EARLY_DX_HD __host_aicore__
#else
#define MEGAMOE_EARLY_DX_HD
#endif

namespace MegaMoeTrainW8A8 {

constexpr uint32_t kEarlyDxRow = 256;
constexpr uint32_t kEarlyDxDzWord = 3;

MEGAMOE_EARLY_DX_HD constexpr bool EarlyDxAliasFree(uint32_t rows, uint32_t hidden, uint32_t rowGroup)
{
    const uint64_t firstRow = uint64_t(rowGroup) * kEarlyDxRow;
    // The expert's H-axis dY bytes and scale both precede this output span.
    const uint64_t dq = uint64_t(rows) * hidden;
    return firstRow < rows && firstRow * hidden * 2 >= dq + dq / 32;
}

MEGAMOE_EARLY_DX_HD constexpr uint32_t EarlyDxDzRequired(uint32_t validRows, uint32_t stripes)
{
    return validRows * stripes;
}

struct EarlyDxCursor {
    uint32_t next = 0;

    template <typename Eligible>
    MEGAMOE_EARLY_DX_HD constexpr void Seek(uint32_t end, uint32_t step, Eligible eligible)
    {
        while (next < end && !eligible(next)) next += step;
    }

    MEGAMOE_EARLY_DX_HD constexpr bool Finished(uint32_t job, bool eligible) const
    {
        // Seek never steps over an eligible job. The caller only advances
        // that job after its FIX store and ready publication retire.
        return eligible && job < next;
    }
};

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_EARLY_DX_HD
