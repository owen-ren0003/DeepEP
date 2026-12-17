"""Exercise the training transport policy without an NPU or a PyTorch installation."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("udma", [False, True])
def test_training_udma_policy(tmp_path, udma):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    # Substitute just the exception macro. The policy and device-side predicates are real headers.
    check = tmp_path / "c10/util/Exception.h"
    check.parent.mkdir(parents=True)
    check.write_text(
        "#include <stdexcept>\n"
        "#define TORCH_CHECK(ok, msg) do { if (!(ok)) throw std::runtime_error(msg); } while (false)\n"
    )
    source = tmp_path / "policy.cpp"
    source.write_text(
        r'''
#include "w8a8_udma_policy.hpp"
#include <cassert>

int main(int, char** argv) {
    using namespace MegaMoeTransport;
    const std::string_view expected = argv[1];
    struct Tiling {
        uint8_t udmaStages;
        bool topkWeightsPrefetch;
        uint32_t mGroupsPerWave = 6, scratchWaveSlots = 0;
        uint32_t bs = 4096, topK = 8, moeExpertPerRank = 8, hiddenDim = 2 * 1792, aicNum = 32, h = 3584;
    };
    auto configure = [](Tiling t) {
        deepep::megamoe::ConfigureW8A8Dispatch(t);
        return t;
    };
    for (uint32_t mask = 0; mask < 256; ++mask) {
        uint8_t stages;
        try {
            stages = deepep::megamoe::W8A8TrainingTransport(mask);
        } catch (const std::runtime_error&) {
            return expected == "error" ? 0 : 1;
        }
        assert(expected != "error");
        const bool tuned = expected != "off";
        const bool scheduled = expected == "on";
        assert(stages == ((mask & 31U) | (tuned ? kW8A8UdmaTuning : 0U) | (scheduled ? kW8A8UdmaSchedule : 0U)));
        assert(UseW8A8UdmaTuning(stages) == tuned);
        assert(UseW8A8UdmaSchedule(stages) == scheduled);
        assert(UseTunedDispatchWindow(Tiling{stages, true}) == (tuned && (mask & ForwardDispatch)));
        assert(!UseTunedDispatchWindow(Tiling{stages, false}));
        const bool wide = scheduled && (mask & ForwardDispatch);
        const uint32_t fixed = scheduled ? 48U : 24U;
        for (uint32_t ep : {16U, 32U, 64U, 128U}) {
            const auto p2 = configure({stages, true, 6, 0, 4096, 8, 256U / ep});
            const auto p1 = configure({stages, true, 4, 0, 4096, 6, 384U / ep, 2 * 2304, 32, 7168});
            const bool join = wide && ep >= 32;
            assert(UsePhasedDispatch(p1) == join && UsePhasedDispatch(p2) == join);
            assert(p2.mGroupsPerWave == (join ? 16U : wide ? 8U : 6U));
            assert(p1.mGroupsPerWave == (join ? 8U : 4U));
            assert(TunedDispatchWindowRows(p2) == (join ? 128U : wide ? 64U : fixed));
            assert(TunedDispatchWindowRows(p1) == (join ? 64U : fixed));
        }
        assert(configure({stages, false}).mGroupsPerWave == 6);
        assert(configure({stages, true, 6, 3}).mGroupsPerWave == 6);  // ring stride fixed at plan time
        assert(configure({stages, true, 6, 0, 4095}).mGroupsPerWave == 6);
        const auto regular = configure({stages, true, 6, 0, 6144});
        assert(regular.mGroupsPerWave == (wide ? 12U : 6U));
        assert(TunedDispatchWindowRows(regular) == (wide ? 96U : fixed));
        const auto eight = configure({stages, true, 8, 3});
        assert(!UsePhasedDispatch(eight) && TunedDispatchWindowRows(eight) == (scheduled ? 64U : 24U));
        const auto natural = configure({stages, true, 16});
        assert(!UsePhasedDispatch(natural));
        assert(TunedDispatchWindowRows(natural) == fixed);
        Tiling extra_round{stages, true};
        extra_round.aicNum = 24;
        assert(configure(extra_round).mGroupsPerWave == 6);
        assert(configure({stages, true, 0}).mGroupsPerWave == 0);
    }
}
'''
    )
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    output = tmp_path / ("policy.exe" if os.name == "nt" else "policy")
    flags = ["-DDEEPEP_MEGAMOE_UDMA"] if udma else []
    subprocess.run(
        [compiler, "-std=c++17", *flags, f"-I{tmp_path}", f"-I{csrc}", str(source), "-o", str(output)],
        check=True,
        timeout=90,
    )
    tuning = "DEEPEP_MEGAMOE_W8A8_UDMA_TUNING"
    schedule = "DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE"
    for mode in (None, "auto", "1", "0", "bad"):
        for policy in (None, "1", "0", "bad"):
            env = os.environ.copy()
            for key, value in ((tuning, mode), (schedule, policy)):
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            if not udma:
                expected = "off"
            elif "bad" in (mode, policy):
                expected = "error"
            elif mode == "0":
                expected = "off"
            else:
                expected = "legacy" if policy == "0" else "on"
            subprocess.run([str(output), expected], env=env, check=True, timeout=10)


def test_runtime_contention_flags(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    check = tmp_path / "c10/util/Exception.h"
    check.parent.mkdir(parents=True)
    check.write_text(
        "#include <stdexcept>\n"
        "#define TORCH_CHECK(ok, msg) do { if (!(ok)) throw std::runtime_error(msg); } while (false)\n"
    )
    source = tmp_path / "contention.cpp"
    source.write_text(
        r'''
#include "w8a8_udma_policy.hpp"
#include <cassert>

int main(int, char** argv) {
    using namespace MegaMoeTransport;
    const std::string_view expected = argv[1];
    uint32_t flags = 0U;
    try {
        flags = deepep::megamoe::W8A8RuntimeContentionFlags();
    } catch (const std::runtime_error&) {
        return expected == "error" ? 0 : 1;
    }
    assert(expected != "error");
    const bool wantComm = (expected == "comm" || expected == "both");
    const bool wantL2 = (expected == "l2" || expected == "both");
    assert(UseConcurrentCommPacing(flags) == wantComm);
    assert(UseSharedL2Guard(flags) == wantL2);
    assert((flags & 0xffU) == 0U);
    return 0;
}
'''
    )
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    output = tmp_path / ("contention.exe" if os.name == "nt" else "contention")
    subprocess.run(
        [compiler, "-std=c++17", f"-I{tmp_path}", f"-I{csrc}", str(source), "-o", str(output)],
        check=True,
        timeout=90,
    )
    for comm in (None, "0", "1", "bad"):
        for l2 in (None, "0", "1", "bad"):
            env = os.environ.copy()
            for key, value in (("DEEPEP_MEGAMOE_CONCURRENT_COMM", comm), ("DEEPEP_MEGAMOE_SHARED_L2", l2)):
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            if "bad" in (comm, l2):
                expected = "error"
            elif comm == "1" and l2 == "1":
                expected = "both"
            elif comm == "1":
                expected = "comm"
            elif l2 == "1":
                expected = "l2"
            else:
                expected = "none"
            subprocess.run([str(output), expected], env=env, check=True, timeout=10)


def test_l60_wave_policy_shared_l2_and_ep2_guards(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    check = tmp_path / "c10/util/Exception.h"
    check.parent.mkdir(parents=True)
    check.write_text(
        "#include <stdexcept>\n"
        "#define TORCH_CHECK(ok, msg) do { if (!(ok)) throw std::runtime_error(msg); } while (false)\n"
    )
    source = tmp_path / "l60_policy.cpp"
    source.write_text(
        r'''
#include "w8a8_udma_policy.hpp"
#include <cassert>

struct MockTiling {
    uint32_t bs = 4096;
    uint32_t topK = 8;
    uint32_t moeExpertPerRank = 8;
    uint32_t sharedExpertNum = 0;
    uint32_t epWorldSize = 8;
    uint32_t aicNum = 32;
    uint32_t mGroupsPerWave = 2;
    uint32_t runtimeFlags = 0;
};

int main(int, char** argv) {
    using namespace MegaMoeTransport;
    const std::string_view mode = argv[1];
    const MockTiling base{};

    // Verify per-call copy semantics (reused Plan does not mutate base tiling).
    MockTiling call = base;
    call.runtimeFlags = deepep::megamoe::W8A8RuntimeContentionFlags(call.epWorldSize);
    const bool upgraded = deepep::megamoe::ApplyW8A8L60WavePolicy(call);
    assert(base.mGroupsPerWave == 2U);

    if (mode == "shared_l2_on") {
        assert(UseSharedL2Guard(call.runtimeFlags));
        assert(!upgraded);
        assert(call.mGroupsPerWave == 2U);
    } else if (mode == "shared_l2_off") {
        assert(!UseSharedL2Guard(call.runtimeFlags));
        assert(upgraded);
        assert(call.mGroupsPerWave == 4U);
    } else if (mode == "ep2_comm_gate") {
        const uint32_t ep2Flags = deepep::megamoe::W8A8RuntimeContentionFlags(2U);
        const uint32_t ep4Flags = deepep::megamoe::W8A8RuntimeContentionFlags(4U);
        const uint32_t ep8Flags = deepep::megamoe::W8A8RuntimeContentionFlags(8U);
        assert(!UseConcurrentCommPacing(ep2Flags));
        assert(UseSharedL2Guard(ep2Flags));
        assert(UseConcurrentCommPacing(ep4Flags));
        assert(UseConcurrentCommPacing(ep8Flags));
    } else {
        // Spatial core sharing (<32 AICs), EP<=2, shared experts, small batch must not upgrade.
        MockTiling splitCores = base;
        splitCores.aicNum = 16U;
        assert(!deepep::megamoe::ApplyW8A8L60WavePolicy(splitCores));
        assert(splitCores.mGroupsPerWave == 2U);

        MockTiling ep2 = base;
        ep2.epWorldSize = 2U;
        assert(!deepep::megamoe::ApplyW8A8L60WavePolicy(ep2));
        assert(ep2.mGroupsPerWave == 2U);

        MockTiling withShared = base;
        withShared.sharedExpertNum = 1U;
        assert(!deepep::megamoe::ApplyW8A8L60WavePolicy(withShared));
        assert(withShared.mGroupsPerWave == 2U);

        MockTiling smallBs = base;
        smallBs.bs = 1024U;
        assert(!deepep::megamoe::ApplyW8A8L60WavePolicy(smallBs));
        assert(smallBs.mGroupsPerWave == 2U);
    }
    return 0;
}
'''
    )
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    output = tmp_path / ("l60_policy.exe" if os.name == "nt" else "l60_policy")
    subprocess.run(
        [compiler, "-std=c++17", f"-I{tmp_path}", f"-I{csrc}", str(source), "-o", str(output)],
        check=True,
        timeout=90,
    )
    # Reused-plan sequence: SHARED_L2=0 -> 1 -> 0
    for l2_val, mode in (("0", "shared_l2_off"), ("1", "shared_l2_on"), (None, "shared_l2_off")):
        env = os.environ.copy()
        env.pop("DEEPEP_MEGAMOE_CONCURRENT_COMM", None)
        if l2_val is None:
            env.pop("DEEPEP_MEGAMOE_SHARED_L2", None)
        else:
            env["DEEPEP_MEGAMOE_SHARED_L2"] = l2_val
        subprocess.run([str(output), mode], env=env, check=True, timeout=10)
    # Structural guards (aicNum < 32, EP=2, sharedExpertNum > 0, bs < 2048)
    env = os.environ.copy()
    env.pop("DEEPEP_MEGAMOE_SHARED_L2", None)
    env.pop("DEEPEP_MEGAMOE_CONCURRENT_COMM", None)
    subprocess.run([str(output), "guards"], env=env, check=True, timeout=10)
    # CONCURRENT_COMM=1 gated off on EP=2 while SHARED_L2=1 stays active
    env["DEEPEP_MEGAMOE_CONCURRENT_COMM"] = "1"
    env["DEEPEP_MEGAMOE_SHARED_L2"] = "1"
    subprocess.run([str(output), "ep2_comm_gate"], env=env, check=True, timeout=10)


def test_coarse_forward_comm_turns_policy(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    source = tmp_path / "coarse_fwd_comm.cpp"
    source.write_text(
        r'''
#include "kernels/mega_moe/common/mega_moe_transport.hpp"
#include <cassert>

int main() {
    using namespace MegaMoeTransport;
    // Wire-bound low-peer EP<8 always uses fine-grained turns.
    assert(!UseCoarseForwardCommTurns(2U, 2U, 0U));
    assert(!UseCoarseForwardCommTurns(2U, 0U, 0U));
    assert(!UseCoarseForwardCommTurns(4U, 4U, 0U));
    assert(!UseCoarseForwardCommTurns(4U, 8U, 0U));
    assert(!UseCoarseForwardCommTurns(4U, 0U, 0U));

    // Full-mesh single-node EP=8 (or 16-card single-node pod) uses coarse turns unless paced.
    assert(UseCoarseForwardCommTurns(8U, 8U, 0U));
    assert(UseCoarseForwardCommTurns(8U, 0U, 0U));
    assert(UseCoarseForwardCommTurns(16U, 16U, 0U));
    assert(!UseCoarseForwardCommTurns(8U, 8U, kContentionPaceComm));
    assert(UseCoarseForwardCommTurns(8U, 8U, kContentionSharedL2));

    // Multi-node EP>=16 (EP=16, EP=32, EP=64) is wire-bound and always uses fine-grained turns.
    assert(!UseCoarseForwardCommTurns(16U, 8U, 0U));
    assert(!UseCoarseForwardCommTurns(16U, 0U, 0U));
    assert(!UseCoarseForwardCommTurns(32U, 8U, 0U));
    assert(!UseCoarseForwardCommTurns(32U, 0U, 0U));
    assert(!UseCoarseForwardCommTurns(64U, 8U, 0U));
    return 0;
}
'''
    )
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    output = tmp_path / ("coarse_fwd_comm.exe" if os.name == "nt" else "coarse_fwd_comm")
    subprocess.run(
        [compiler, "-std=c++17", f"-I{csrc}", str(source), "-o", str(output)],
        check=True,
        timeout=90,
    )
    subprocess.run([str(output)], check=True, timeout=10)
