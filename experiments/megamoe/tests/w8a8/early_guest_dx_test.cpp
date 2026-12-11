// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_w8a8_early_dx.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

void CheckAliasing(uint32_t rows, uint32_t hidden)
{
    const uint64_t base = uint64_t(hidden) * 2 * 121;
    const uint64_t qEnd = base + uint64_t(rows) * hidden;
    const uint64_t scaleEnd = qEnd + uint64_t(rows) * (hidden / 32);
    const uint64_t nextBase = base + uint64_t(rows) * 2 * hidden;
    const auto groups = (rows + 255) / 256;
    for (uint32_t group = 0; group < groups; ++group) {
        const uint64_t begin = base + uint64_t(group) * 256 * 2 * hidden;
        const uint64_t end = base + uint64_t(std::min(rows, (group + 1) * 256)) * 2 * hidden;
        const bool intersectsQ = begin < qEnd && end > base;
        const bool intersectsScale = begin < scaleEnd && end > qEnd;
        assert(EarlyDxAliasFree(rows, hidden, group) == (!intersectsQ && !intersectsScale));
        assert(end <= nextBase && begin >= base);
    }
    assert(!EarlyDxAliasFree(rows, hidden, groups));
}

void CheckCursor(uint32_t groups, uint32_t workers)
{
    const uint32_t jobs = groups * 14;
    // Alternate physical row order between column bands to exercise eligible
    // jobs interspersed with normal jobs in each worker's stream.
    const auto eligible = [&](uint32_t job) {
        const auto column = job / groups;
        const auto ordinal = job % groups;
        const auto group = (column % 2) ? groups - ordinal - 1 : ordinal;
        return EarlyDxAliasFree(groups * 256, 3584, group);
    };
    std::vector<uint32_t> hits(jobs, 0);
    for (uint32_t owner = 0; owner < workers; ++owner) {
        EarlyDxCursor cursor{owner};
        for (uint32_t attempt = 0; attempt < owner % 11; ++attempt) {
            cursor.Seek(jobs, workers, eligible);
            if (cursor.next >= jobs) break;
            assert(eligible(cursor.next) && cursor.next % workers == owner);
            // Re-enter while the first eligible job is not retired. More
            // Seek calls cannot pass it or allow the normal phase to skip it.
            const auto waiting = cursor.next;
            cursor.Seek(jobs, workers, eligible);
            assert(cursor.next == waiting && !cursor.Finished(waiting, eligible(waiting)));
            ++hits[waiting];
            cursor.next += workers;
            assert(cursor.Finished(waiting, eligible(waiting)));
        }
        for (uint32_t job = owner; job < jobs; job += workers) {
            if (!cursor.Finished(job, eligible(job))) ++hits[job];
        }
    }
    for (auto hit : hits) assert(hit == 1);
}

void CheckRowPublication(uint32_t rows, uint32_t stripes)
{
    std::array<uint32_t, 16> flags{};
    flags[0] = rows;
    const auto first = std::min(rows, 128U);
    const auto second = rows - first;
    const auto target = EarlyDxDzRequired(rows, stripes);
    for (uint32_t col = 0; col < stripes; ++col) {
        flags[kEarlyDxDzWord] += first;
        if (second || col + 1 < stripes) assert(flags[kEarlyDxDzWord] < target);
    }
    for (uint32_t col = 0; col < stripes && second; ++col) {
        flags[kEarlyDxDzWord] += second;
        if (col + 1 < stripes) assert(flags[kEarlyDxDzWord] < target);
    }
    assert(flags[kEarlyDxDzWord] == target && flags[0] == rows && flags[1] == 0 && flags[2] == 0);
    // The whole-row sender only sees the fourteen column completions after FIX.
    for (uint32_t col = 0; col < 14U; ++col) {
        assert(flags[1] < 14U);
        ++flags[1];
    }
    assert(flags[1] == 14U && flags[2] == 0);
    flags.fill(0);
    assert(flags[kEarlyDxDzWord] < target && flags[1] == 0);
}

}  // namespace

int main()
{
    for (uint32_t rows : {0U, 1U, 255U, 256U, 257U, 769U, 22'867U, 25'749U, 40'000U}) {
        for (uint32_t hidden : {256U, 3584U, 7168U}) CheckAliasing(rows, hidden);
        for (uint32_t workers : {1U, 28U, 32U, 36U}) CheckCursor((rows + 255) / 256, workers);
    }
    for (uint32_t rows : {1U, 83U, 128U, 149U, 256U}) {
        for (uint32_t stripes : {1U, 6U, 7U, 10U}) CheckRowPublication(rows, stripes);
    }
    std::cout << "Early dX aliasing, ownership, restart and row readiness passed\n";
}
