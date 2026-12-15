// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ordinary W8A8 tile policy: no BF16 adaptive/slow-group specialization.
#pragma once
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/kernel/mx_matmul_tla.hpp"
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_QK_SPLIT_ROW_TLA_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_PV_SPLIT_ROW_TLA_HPP
#include "catlass/gemm/block/block_mmad.hpp"
#undef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_PV_SPLIT_ROW_TLA_HPP
#undef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_QK_SPLIT_ROW_TLA_HPP
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "block_mmad_mx.hpp"
#include "w8a8_tuning.hpp"
#include "../common/mega_moe_weight_swizzle.hpp"

namespace MegaMoeTrainW8A8 {
using Arch = Catlass::Arch::Ascend950;
using Data = float8_e4m3_t;
using Scale = float8_e8m0_t;
using Output = bfloat16_t;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using ScaleA = decltype(tla::MakeMxScaleLayout<Scale, Row, false>(uint32_t{}, uint32_t{}));
using ScaleB = decltype(tla::MakeMxScaleLayout<Scale, Col, true>(uint32_t{}, uint32_t{}));
using L1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
using Policy = Catlass::Gemm::MmadMx<Arch, true>;
using BaseCopy =
    Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, Data, Row, Data, Col, Scale, ScaleA, Scale, ScaleB, Output, Row>;
// Scale writers/readers bypass L2, including reinterpreted E8M0 pairs.
// Locally received/quantized FP8 data use NORMAL on both MTE3 and MTE2;
// repeated A/B tile reads can reuse L2 without retaining stale generations.
template <class Delegate>
struct TrainingGmRead {
    template <class TensorDst, class TensorSrc>
    __aicore__ inline void operator()(const TensorDst& dst, const TensorSrc& src)
    {
        auto fresh = src;
        fresh.data().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        Delegate copy;
        copy(dst, fresh);
    }
};
template <class Delegate>
struct TrainingGmWrite {
    template <class TensorDst, class TensorSrc>
    __aicore__ inline void operator()(const TensorDst& dst, const TensorSrc& src, uint8_t flag = 0)
    {
        auto fresh = dst;
        fresh.data().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        Delegate copy;
        copy(fresh, src, flag);
    }
};
struct Copy : BaseCopy {
    template <class T>
    using CopyL0CToDst = TrainingGmWrite<typename BaseCopy::template CopyL0CToDst<T>>;
};
using Mmad = Catlass::Gemm::Block::BlockMmadTla<Policy, L1, L0, Data, Data, Output, void, Copy>;
using Scheduler = Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;
using Gemm = Catlass::Gemm::Kernel::MxMatmulTla<Mmad, void, Scheduler>;

__aicore__ inline Catlass::GemmCoord WeightBlockCoord(const Catlass::GemmCoord& shape, uint32_t job)
{
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER
    constexpr uint32_t variant = DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER - 1;
    const auto coord = SwizzleWeightTile(job, (shape.m() + 255) / 256, (shape.n() + 255) / 256,
                                         variant < 4 ? 4 : 8, bool(variant & 1), bool(variant & 2));
    return {coord.m, coord.n, 0};
#else
    return Scheduler(shape, Catlass::MatrixCoord{256U, 256U}).GetBlockCoord(job);
#endif
}

// One resource/TPipe and MMAD instance for the lifetime of the MIX kernel.
// Constructing/destroying a TPipe after cross-core publication resets shared
// execution state; ordinary W8A8 constructs its resources before routing.
struct PendingDxRetire {
    uint32_t expert = 0U;
    uint32_t tiles[8] = {};
    uint32_t count = 0U;
    uint32_t slot = 0U;
};

class FullKGemm {
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
    Catlass::Gemm::Block::MegaMoeResource scratch_;
    using ActiveMmad = Catlass::Gemm::Block::MegaMoeBlockMmadMx<TunedMxPolicy, L1, L0, Data, Data, Output, void, Copy,
        Catlass::Gemm::Tile::TileMmadTla<Arch, Data, typename Copy::LayoutTagL1A>, true, 2,
        bool(DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH), false>;
    ActiveMmad mm;
#else
    Mmad mm;
#endif

public:
    __aicore__ inline explicit FullKGemm(Catlass::Arch::Resource<Arch>& resource)
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
        : mm(scratch_)
#else
        : mm(resource)
#endif
    {
    }
    __aicore__ inline void PrefetchNext(const Gemm::Params& p, uint32_t nextJob,
                                        uint32_t explicitM = 0xffffffffU, uint32_t explicitN = 0,
                                        bool weightOrder = false, bool cacheScaleB = false,
                                        bool prefetchA = false)
    {
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE && DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
        if (explicitM == 0xffffffffU && nextJob >= scheduler.GetCoreLoops()) return;
        const auto coord = explicitM == 0xffffffffU
            ? (weightOrder ? WeightBlockCoord(p.problemShape, nextJob) : scheduler.GetBlockCoord(nextJob))
            : Catlass::GemmCoord{explicitM, explicitN, 0};
        const auto shape = scheduler.GetActualBlockShape(coord);
        if (shape.n() != 256U || shape.k() < 64U || (shape.k() % 64U) != 0U) return;
        AscendC::GlobalTensor<Data> gb;
        AscendC::GlobalTensor<Scale> sb;
        gb.SetGlobalBuffer((__gm__ Data*)p.ptrB);
        sb.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleB);
        gb.SetL2CacheHint((p.problemShape.m() > 256 ||
                           (cacheScaleB && p.problemShape.m() <= 128U && p.problemShape.n() <= 4096U))
                              ? AscendC::CacheMode::CACHE_MODE_NORMAL
                              : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint((cacheScaleB || p.problemShape.m() > 256) ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                                    : AscendC::CacheMode::CACHE_MODE_DISABLE);
        auto b = tla::MakeTensor(gb, p.layoutB, Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(sb, p.layoutMxScaleB, Catlass::Arch::PositionGM{});
        auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
        auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
        if (prefetchA) {
            AscendC::GlobalTensor<Data> ga;
            AscendC::GlobalTensor<Scale> sa;
            ga.SetGlobalBuffer((__gm__ Data*)p.ptrA);
            sa.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleA);
            ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                       : AscendC::CacheMode::CACHE_MODE_DISABLE);
            sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                       : AscendC::CacheMode::CACHE_MODE_DISABLE);
            auto a = tla::MakeTensor(ga, p.layoutA, Catlass::Arch::PositionGM{});
            auto as = tla::MakeTensor(sa, p.layoutMxScaleA, Catlass::Arch::PositionGM{});
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            mm.PrefetchTile(av, avs, bv, bvs, shape.m(), shape.n(), shape.k());
        } else {
            mm.PrefetchWeight(bv, bvs, shape.n(), shape.k());
        }
#else
        (void)p; (void)nextJob; (void)explicitM; (void)explicitN; (void)weightOrder; (void)cacheScaleB; (void)prefetchA;
#endif
    }
    template <class Result = Output>
    __aicore__ inline void RunImpl(const Gemm::Params& p, bool transposeWeightGrad,
                                   uint32_t singleJob = 0xffffffffU, uint32_t explicitM = 0xffffffffU,
                                   uint32_t explicitN = 0, uint32_t lastJob = 0xffffffffU,
                                   bool weightOrder = false, bool syncEnd = true, bool cacheScaleB = false,
                                   const Gemm::Params* nextP = nullptr, uint32_t nextFirst = 0U,
                                   bool nextWeightOrder = true)
    {
        AscendC::GlobalTensor<Data> ga, gb;
        AscendC::GlobalTensor<Scale> sa, sb;
        AscendC::GlobalTensor<Result> gc;
        ga.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrB : p.ptrA));
        gb.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrA : p.ptrB));
        sa.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleB : p.ptrMxScaleA));
        sb.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleA : p.ptrMxScaleB));
        gc.SetGlobalBuffer((__gm__ Result*)p.ptrC);
        // Cache inputs/scales in L2 whenever reused across multiple tiles (>256 along orthogonal dim).
        ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint((p.problemShape.m() > 256 ||
                           (cacheScaleB && p.problemShape.m() <= 128U && p.problemShape.n() <= 4096U))
                              ? AscendC::CacheMode::CACHE_MODE_NORMAL
                              : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint((cacheScaleB || p.problemShape.m() > 256) ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                                    : AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint32_t m = p.problemShape.m(), n = p.problemShape.n(), k = p.problemShape.k();
        const uint32_t sk = (k + 63U) / 64U * 2U;
        auto a = tla::MakeTensor(ga, transposeWeightGrad ? tla::MakeLayout<Data, Row>(n, k) : p.layoutA,
                                 Catlass::Arch::PositionGM{});
        auto b = tla::MakeTensor(gb, transposeWeightGrad ? tla::MakeLayout<Data, Col>(k, m) : p.layoutB,
                                 Catlass::Arch::PositionGM{});
        auto as = tla::MakeTensor(
            sa, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Row, false>(n, sk) : p.layoutMxScaleA,
            Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(
            sb, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Col, true>(sk, m) : p.layoutMxScaleB,
            Catlass::Arch::PositionGM{});
        auto c = tla::MakeTensor(gc,
                                 tla::MakeLayout<Result, Row>(transposeWeightGrad ? n : m, transposeWeightGrad ? m : n),
                                 Catlass::Arch::PositionGM{});
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
#if !DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
        if (singleJob == 0xffffffffU) mm.RestoreStatus();
#endif
        const uint32_t first = singleJob == 0xffffffffU ? AscendC::GetBlockIdx() : singleJob;
        const uint32_t end =
            lastJob != 0xffffffffU ? lastJob : (singleJob == 0xffffffffU ? scheduler.GetCoreLoops() : singleJob + 1);
        for (uint32_t job = first; job < end; job += AscendC::GetBlockNum()) {
            auto coord = explicitM == 0xffffffffU
                             ? (weightOrder ? WeightBlockCoord(p.problemShape, job) : scheduler.GetBlockCoord(job))
                             : Catlass::GemmCoord{explicitM, explicitN, 0};
            auto shape = scheduler.GetActualBlockShape(coord);
            if (transposeWeightGrad) {
                // Keep the scheduler's tile ownership and readiness in (M, N) order.
                // Swapping the operands writes (N, M) directly and retains the K traversal.
                coord = Catlass::GemmCoord{coord.n(), coord.m(), coord.k()};
                shape = Catlass::GemmCoord{shape.n(), shape.m(), shape.k()};
            }
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
            auto cv =
                tla::GetTile(c, tla::MakeCoord(coord.m() * 256, coord.n() * 256), tla::MakeShape(shape.m(), shape.n()));
            mm(av, bv, cv, shape, avs, bvs);
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE && DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
            const uint32_t nextJob = job + AscendC::GetBlockNum();
            if (explicitM == 0xffffffffU && nextJob < end) {
                auto ncoord = weightOrder ? WeightBlockCoord(p.problemShape, nextJob)
                                          : scheduler.GetBlockCoord(nextJob);
                auto nshape = scheduler.GetActualBlockShape(ncoord);
                if (transposeWeightGrad) {
                    ncoord = Catlass::GemmCoord{ncoord.n(), ncoord.m(), ncoord.k()};
                    nshape = Catlass::GemmCoord{nshape.n(), nshape.m(), nshape.k()};
                }
                if (nshape.n() == 256U && nshape.k() >= 64U && (nshape.k() % 64U) == 0U) {
                    auto nav = tla::GetTile(a, tla::MakeCoord(ncoord.m() * 256, 0U),
                                            tla::MakeShape(nshape.m(), nshape.k()));
                    auto navs = tla::GetTile(as, tla::MakeCoord(ncoord.m() * 256, 0U),
                                             tla::MakeShape(nshape.m(), nshape.k() / 32));
                    auto nbv = tla::GetTile(b, tla::MakeCoord(0U, ncoord.n() * 256),
                                            tla::MakeShape(nshape.k(), nshape.n()));
                    auto nbvs = tla::GetTile(bs, tla::MakeCoord(0U, ncoord.n() * 256),
                                             tla::MakeShape(nshape.k() / 32, nshape.n()));
                    mm.PrefetchTile(nav, navs, nbv, nbvs, nshape.m(), nshape.n(), nshape.k());
                }
            } else if (explicitM == 0xffffffffU && nextP != nullptr && !transposeWeightGrad) {
                PrefetchNext(*nextP, nextFirst, 0xffffffffU, 0U, nextWeightOrder, !nextWeightOrder, true);
            }
#endif
        }
        if (singleJob == 0xffffffffU && syncEnd) AscendC::PipeBarrier<PIPE_ALL>();
    }
    template <bool TransposeWeightGrad = false, class Result = Output>
    __aicore__ inline void Run(const Gemm::Params& p, uint32_t singleJob = 0xffffffffU,
                               uint32_t explicitM = 0xffffffffU, uint32_t explicitN = 0,
                               uint32_t lastJob = 0xffffffffU, bool weightOrder = false,
                               bool syncEnd = true, bool cacheScaleB = false)
    {
        RunImpl<Result>(p, TransposeWeightGrad, singleJob, explicitM, explicitN, lastJob, weightOrder, syncEnd,
                        cacheScaleB);
    }
    template <class PublishRowTile>
    __aicore__ inline void RunDxRange(const Gemm::Params& p, uint32_t firstJob, uint32_t dxBatch,
                                      PublishRowTile&& publishRowTile, PendingDxRetire* carry = nullptr,
                                      uint32_t expert = 0U, const Gemm::Params* nextP = nullptr,
                                      uint32_t nextFirst = 0U, bool nextWeightOrder = true)
    {
        AscendC::GlobalTensor<Data> ga, gb;
        AscendC::GlobalTensor<Scale> sa, sb;
        AscendC::GlobalTensor<Output> gc;
        ga.SetGlobalBuffer((__gm__ Data*)p.ptrA);
        gb.SetGlobalBuffer((__gm__ Data*)p.ptrB);
        sa.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleA);
        sb.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleB);
        gc.SetGlobalBuffer((__gm__ Output*)p.ptrC);
        gc.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        const bool cacheA = p.problemShape.n() > 256;
        const bool cacheB = p.problemShape.m() > 256;
        ga.SetL2CacheHint(cacheA ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                 : AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint(cacheB ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                 : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sa.SetL2CacheHint(cacheA ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                 : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        auto a = tla::MakeTensor(ga, p.layoutA, Catlass::Arch::PositionGM{});
        auto b = tla::MakeTensor(gb, p.layoutB, Catlass::Arch::PositionGM{});
        auto as = tla::MakeTensor(sa, p.layoutMxScaleA, Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(sb, p.layoutMxScaleB, Catlass::Arch::PositionGM{});
        auto c = tla::MakeTensor(gc, tla::MakeLayout<Output, Row>(p.problemShape.m(), p.problemShape.n()),
                                 Catlass::Arch::PositionGM{});
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
        const uint32_t totalJobs = scheduler.GetCoreLoops();
        uint32_t pendTiles[2][8];
        uint32_t pendCnt[2] = {0U, 0U};
        uint32_t dxSlot = (carry != nullptr && carry->count > 0U) ? (carry->slot ^ 1U) : 0U;
        const auto retireDxSlot = [&](uint32_t slot) __aicore__ {
            if (!pendCnt[slot]) return;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(slot ? EVENT_ID7 : EVENT_ID6);
            for (uint32_t i = 0; i < pendCnt[slot]; ++i) {
                publishRowTile(expert, pendTiles[slot][i]);
            }
            pendCnt[slot] = 0U;
        };
        for (uint32_t job = firstJob; job < totalJobs; job += AscendC::GetBlockNum()) {
            const auto coord = scheduler.GetBlockCoord(job);
            const auto shape = scheduler.GetActualBlockShape(coord);
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
            auto cv =
                tla::GetTile(c, tla::MakeCoord(coord.m() * 256, coord.n() * 256), tla::MakeShape(shape.m(), shape.n()));
            mm(av, bv, cv, shape, avs, bvs);
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE && DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
            const uint32_t nextJob = job + AscendC::GetBlockNum();
            if (nextJob < totalJobs) {
                const auto ncoord = scheduler.GetBlockCoord(nextJob);
                const auto nshape = scheduler.GetActualBlockShape(ncoord);
                if (nshape.n() == 256U && nshape.k() >= 64U && (nshape.k() % 64U) == 0U) {
                    auto nav = tla::GetTile(a, tla::MakeCoord(ncoord.m() * 256, 0U),
                                            tla::MakeShape(nshape.m(), nshape.k()));
                    auto navs = tla::GetTile(as, tla::MakeCoord(ncoord.m() * 256, 0U),
                                             tla::MakeShape(nshape.m(), nshape.k() / 32));
                    auto nbv = tla::GetTile(b, tla::MakeCoord(0U, ncoord.n() * 256),
                                            tla::MakeShape(nshape.k(), nshape.n()));
                    auto nbvs = tla::GetTile(bs, tla::MakeCoord(0U, ncoord.n() * 256),
                                             tla::MakeShape(nshape.k() / 32, nshape.n()));
                    mm.PrefetchTile(nav, navs, nbv, nbvs, nshape.m(), nshape.n(), nshape.k());
                }
            } else if (nextP != nullptr) {
                PrefetchNext(*nextP, nextFirst, 0xffffffffU, 0U, nextWeightOrder, !nextWeightOrder, true);
            }
#endif
            // L73: Retire previous expert's carried dX FIX_S AFTER issuing this expert's Cube MMA,
            // eliminating the ~6 us inter-expert FIX_S pipeline drain between dX(e-1) and dX(e).
            if (carry != nullptr && carry->count > 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(carry->slot ? EVENT_ID7 : EVENT_ID6);
                for (uint32_t ci = 0U; ci < carry->count; ++ci) {
                    publishRowTile(carry->expert, carry->tiles[ci]);
                }
                carry->count = 0U;
            }
            pendTiles[dxSlot][pendCnt[dxSlot]++] = coord.m();
            if (pendCnt[dxSlot] >= dxBatch) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(dxSlot ? EVENT_ID7 : EVENT_ID6);
                dxSlot ^= 1U;
                retireDxSlot(dxSlot);
            }
        }
        retireDxSlot(dxSlot ^ 1U);
        if (pendCnt[dxSlot]) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(dxSlot ? EVENT_ID7 : EVENT_ID6);
            if (carry != nullptr) {
                carry->expert = expert;
                carry->slot = dxSlot;
                carry->count = pendCnt[dxSlot];
                for (uint32_t i = 0U; i < pendCnt[dxSlot]; ++i) {
                    carry->tiles[i] = pendTiles[dxSlot][i];
                }
            } else {
                retireDxSlot(dxSlot);
            }
        }
    }
    template <class Result>
    __aicore__ __attribute__((noinline, cold)) void RunWeightImplColdL0C2(const Gemm::Params& p, bool transposeWeightGrad,
                                                                          uint32_t singleJob, uint32_t lastJob,
                                                                          bool weightOrder)
    {
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetMMLayoutTransform(false);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
        AscendC::GlobalTensor<Data> ga, gb;
        AscendC::GlobalTensor<Scale> sa, sb;
        AscendC::GlobalTensor<Result> gc;
        ga.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrB : p.ptrA));
        gb.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrA : p.ptrB));
        sa.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleB : p.ptrMxScaleA));
        sb.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleA : p.ptrMxScaleB));
        gc.SetGlobalBuffer((__gm__ Result*)p.ptrC);
        ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint32_t m = p.problemShape.m(), n = p.problemShape.n(), k = p.problemShape.k();
        const uint32_t sk = (k + 63U) / 64U * 2U;
        auto a = tla::MakeTensor(ga, transposeWeightGrad ? tla::MakeLayout<Data, Row>(n, k) : p.layoutA,
                                 Catlass::Arch::PositionGM{});
        auto b = tla::MakeTensor(gb, transposeWeightGrad ? tla::MakeLayout<Data, Col>(k, m) : p.layoutB,
                                 Catlass::Arch::PositionGM{});
        auto as = tla::MakeTensor(
            sa, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Row, false>(n, sk) : p.layoutMxScaleA,
            Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(
            sb, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Col, true>(sk, m) : p.layoutMxScaleB,
            Catlass::Arch::PositionGM{});
        auto c = tla::MakeTensor(gc,
                                 tla::MakeLayout<Result, Row>(transposeWeightGrad ? n : m, transposeWeightGrad ? m : n),
                                 Catlass::Arch::PositionGM{});
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
        const uint32_t first = singleJob == 0xffffffffU ? AscendC::GetBlockIdx() : singleJob;
        const uint32_t end =
            lastJob != 0xffffffffU ? lastJob : (singleJob == 0xffffffffU ? scheduler.GetCoreLoops() : singleJob + 1);
        for (uint32_t job = first; job < end; job += AscendC::GetBlockNum()) {
            auto coord = weightOrder ? WeightBlockCoord(p.problemShape, job) : scheduler.GetBlockCoord(job);
            auto shape = scheduler.GetActualBlockShape(coord);
            if (transposeWeightGrad) {
                coord = Catlass::GemmCoord{coord.n(), coord.m(), coord.k()};
                shape = Catlass::GemmCoord{shape.n(), shape.m(), shape.k()};
            }
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
            auto cv =
                tla::GetTile(c, tla::MakeCoord(coord.m() * 256, coord.n() * 256), tla::MakeShape(shape.m(), shape.n()));
            mm.RunL0C2(av, bv, cv, shape, avs, bvs);
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
            const uint32_t nextJob = job + AscendC::GetBlockNum();
            if (nextJob < end) {
                auto ncoord = weightOrder ? WeightBlockCoord(p.problemShape, nextJob)
                                          : scheduler.GetBlockCoord(nextJob);
                auto nshape = scheduler.GetActualBlockShape(ncoord);
                if (transposeWeightGrad) {
                    ncoord = Catlass::GemmCoord{ncoord.n(), ncoord.m(), ncoord.k()};
                    nshape = Catlass::GemmCoord{nshape.n(), nshape.m(), nshape.k()};
                }
                if (nshape.n() == 256U && nshape.k() >= 64U && (nshape.k() % 64U) == 0U) {
                    auto nav = tla::GetTile(a, tla::MakeCoord(ncoord.m() * 256, 0U),
                                            tla::MakeShape(nshape.m(), nshape.k()));
                    auto navs = tla::GetTile(as, tla::MakeCoord(ncoord.m() * 256, 0U),
                                             tla::MakeShape(nshape.m(), nshape.k() / 32));
                    auto nbv = tla::GetTile(b, tla::MakeCoord(0U, ncoord.n() * 256),
                                            tla::MakeShape(nshape.k(), nshape.n()));
                    auto nbvs = tla::GetTile(bs, tla::MakeCoord(0U, ncoord.n() * 256),
                                             tla::MakeShape(nshape.k() / 32, nshape.n()));
                    mm.PrefetchTile(nav, navs, nbv, nbvs, nshape.m(), nshape.n(), nshape.k());
                }
            }
#endif
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetMMLayoutTransform(true);
#else
        RunImpl<Result>(p, transposeWeightGrad, singleJob, 0xffffffffU, 0, lastJob, weightOrder, false, false);
#endif
    }
    __aicore__ inline void BeginL0C2Session()
    {
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetMMLayoutTransform(false);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
#endif
    }
    __aicore__ inline void EndL0C2Session()
    {
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetMMLayoutTransform(true);
#endif
    }
    // L62 (Persistent Cross-Expert Chained L0C2): executes a weight-gradient matrix inside an active
    // L0C2 session with ZERO PIPE_ALL drains and ZERO SetMMLayoutTransform flushes between experts,
    // plus cross-matrix L1 PrefetchTile into the next expert's first tile.
    template <class Result = Output>
    __aicore__ __attribute__((noinline, cold)) void RunWeightRangeL0C2InSession(
        const Gemm::Params& p, uint32_t first, bool transposeWeightGrad,
        const Gemm::Params* nextP = nullptr, uint32_t nextFirst = 0U)
    {
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
        AscendC::GlobalTensor<Data> ga, gb;
        AscendC::GlobalTensor<Scale> sa, sb;
        AscendC::GlobalTensor<Result> gc;
        ga.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrB : p.ptrA));
        gb.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrA : p.ptrB));
        sa.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleB : p.ptrMxScaleA));
        sb.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleA : p.ptrMxScaleB));
        gc.SetGlobalBuffer((__gm__ Result*)p.ptrC);
        ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint32_t m = p.problemShape.m(), n = p.problemShape.n(), k = p.problemShape.k();
        const uint32_t sk = (k + 63U) / 64U * 2U;
        auto a = tla::MakeTensor(ga, transposeWeightGrad ? tla::MakeLayout<Data, Row>(n, k) : p.layoutA,
                                 Catlass::Arch::PositionGM{});
        auto b = tla::MakeTensor(gb, transposeWeightGrad ? tla::MakeLayout<Data, Col>(k, m) : p.layoutB,
                                 Catlass::Arch::PositionGM{});
        auto as = tla::MakeTensor(
            sa, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Row, false>(n, sk) : p.layoutMxScaleA,
            Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(
            sb, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Col, true>(sk, m) : p.layoutMxScaleB,
            Catlass::Arch::PositionGM{});
        auto c = tla::MakeTensor(gc,
                                 tla::MakeLayout<Result, Row>(transposeWeightGrad ? n : m, transposeWeightGrad ? m : n),
                                 Catlass::Arch::PositionGM{});
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
        const uint32_t end = scheduler.GetCoreLoops();
        for (uint32_t job = first; job < end; job += AscendC::GetBlockNum()) {
            auto coord = WeightBlockCoord(p.problemShape, job);
            auto shape = scheduler.GetActualBlockShape(coord);
            if (transposeWeightGrad) {
                coord = Catlass::GemmCoord{coord.n(), coord.m(), coord.k()};
                shape = Catlass::GemmCoord{shape.n(), shape.m(), shape.k()};
            }
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
            auto cv =
                tla::GetTile(c, tla::MakeCoord(coord.m() * 256, coord.n() * 256), tla::MakeShape(shape.m(), shape.n()));
            mm.RunL0C2(av, bv, cv, shape, avs, bvs);
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
            const uint32_t nextJob = job + AscendC::GetBlockNum();
            if (nextJob < end) {
                auto ncoord = WeightBlockCoord(p.problemShape, nextJob);
                auto nshape = scheduler.GetActualBlockShape(ncoord);
                if (transposeWeightGrad) {
                    ncoord = Catlass::GemmCoord{ncoord.n(), ncoord.m(), ncoord.k()};
                    nshape = Catlass::GemmCoord{nshape.n(), nshape.m(), nshape.k()};
                }
                if (nshape.n() == 256U && nshape.k() >= 64U && (nshape.k() % 64U) == 0U) {
                    auto nav = tla::GetTile(a, tla::MakeCoord(ncoord.m() * 256, 0U),
                                            tla::MakeShape(nshape.m(), nshape.k()));
                    auto navs = tla::GetTile(as, tla::MakeCoord(ncoord.m() * 256, 0U),
                                             tla::MakeShape(nshape.m(), nshape.k() / 32));
                    auto nbv = tla::GetTile(b, tla::MakeCoord(0U, ncoord.n() * 256),
                                            tla::MakeShape(nshape.k(), nshape.n()));
                    auto nbvs = tla::GetTile(bs, tla::MakeCoord(0U, ncoord.n() * 256),
                                             tla::MakeShape(nshape.k() / 32, nshape.n()));
                    mm.PrefetchTile(nav, navs, nbv, nbvs, nshape.m(), nshape.n(), nshape.k());
                }
            } else if (nextP != nullptr && !transposeWeightGrad) {
                PrefetchNext(*nextP, nextFirst, 0xffffffffU, 0U, true, false, true);
            }
#endif
        }
#else
        RunImpl<Result>(p, transposeWeightGrad, first, 0xffffffffU, 0,
                        ((p.problemShape.m() + 255) / 256) * ((p.problemShape.n() + 255) / 256), true, false, false,
                        nextP, nextFirst);
#endif
    }
    template <class Result>
    __aicore__ __attribute__((noinline)) void RunWeightImpl(const Gemm::Params& p, bool transposed, uint32_t job,
                                                            uint32_t lastJob, bool weightOrder,
                                                            const Gemm::Params* nextP = nullptr,
                                                            uint32_t nextFirst = 0U,
                                                            bool nextWeightOrder = true)
    {
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
        // L49: Short-K 2-stage L0C ping-pong wins on BF16 (compute ~= Fixpipe write), whereas FP32
        // (2.0x HBM-write-bound) achieves higher sustained Fixpipe BW with contiguous 256x256 UnitFlag bursts.
        if constexpr (!std::is_same_v<Result, float>) {
            if (__builtin_expect(p.problemShape.k() <= 512U && lastJob > job + AscendC::GetBlockNum(), 0)) {
                RunWeightImplColdL0C2<Result>(p, transposed, job, lastJob, weightOrder);
                return;
            }
        }
#endif
        RunImpl<Result>(p, transposed, job, 0xffffffffU, 0, lastJob, weightOrder, false, false, nextP, nextFirst,
                        nextWeightOrder);
    }
    __aicore__ inline void RunWeight(const Gemm::Params& p, bool transposed, bool fp32, uint32_t job = 0xffffffffU,
                                     uint32_t lastJob = 0xffffffffU, bool weightOrder = false,
                                     const Gemm::Params* nextP = nullptr, uint32_t nextFirst = 0U,
                                     bool nextWeightOrder = true)
    {
        if (fp32) {
            RunWeightImpl<float>(p, transposed, job, lastJob, weightOrder, nextP, nextFirst, nextWeightOrder);
        } else {
            RunWeightImpl<Output>(p, transposed, job, lastJob, weightOrder, nextP, nextFirst, nextWeightOrder);
        }
    }
    __aicore__ inline void RunWeightTile(const Gemm::Params& p, uint32_t job, bool transposed, bool fp32)
    {
        RunWeight(p, transposed, fp32, job, job + 1, bool(DEEPEP_MEGAMOE_W8A8_WEIGHT_ORDER));
    }
    __aicore__ inline void RunWeightRange(const Gemm::Params& p, uint32_t first, bool transposed, bool fp32,
                                          const Gemm::Params* nextP = nullptr, uint32_t nextFirst = 0U,
                                          bool nextWeightOrder = true)
    {
        const uint32_t jobs = ((p.problemShape.m() + 255) / 256) * ((p.problemShape.n() + 255) / 256);
        RunWeight(p, transposed, fp32, first, jobs, true, nextP, nextFirst, nextWeightOrder);
    }
};
struct VectorNoGemm {
    __aicore__ inline explicit VectorNoGemm(Catlass::Arch::Resource<Arch>&) {}
    __aicore__ inline void PrefetchNext(const Gemm::Params&, uint32_t, uint32_t = 0xffffffffU, uint32_t = 0,
                                        bool = false, bool = false, bool = false) {}
    template <bool TransposeWeightGrad = false, class Result = Output>
    __aicore__ inline void Run(const Gemm::Params&, uint32_t = 0xffffffffU, uint32_t = 0xffffffffU, uint32_t = 0,
                               uint32_t = 0xffffffffU, bool = false, bool = true, bool = false) {}
    template <class PublishRowTile>
    __aicore__ inline void RunDxRange(const Gemm::Params&, uint32_t, uint32_t, PublishRowTile&&,
                                      PendingDxRetire* = nullptr, uint32_t = 0U,
                                      const Gemm::Params* = nullptr, uint32_t = 0U, bool = true) {}
    __aicore__ inline void BeginL0C2Session() {}
    __aicore__ inline void EndL0C2Session() {}
    template <class Result = Output>
    __aicore__ inline void RunWeightRangeL0C2InSession(const Gemm::Params&, uint32_t, bool,
                                                       const Gemm::Params* = nullptr, uint32_t = 0U) {}
    __aicore__ inline void RunWeight(const Gemm::Params&, bool, bool, uint32_t = 0xffffffffU,
                                     uint32_t = 0xffffffffU, bool = false,
                                     const Gemm::Params* = nullptr, uint32_t = 0U, bool = true) {}
    __aicore__ inline void RunWeightTile(const Gemm::Params&, uint32_t, bool, bool) {}
    __aicore__ inline void RunWeightRange(const Gemm::Params&, uint32_t, bool, bool,
                                          const Gemm::Params* = nullptr, uint32_t = 0U, bool = true) {}
};
using KernelGemm = std::conditional_t<g_coreType == AscendC::AIC, FullKGemm, VectorNoGemm>;

// B is physically [N,K] row-major (logically [K,N] column-major).
// Both scale arrays are physically [..., ceil(K/64), 2].
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
    inline Gemm::Params
    MakeParams(GM_ADDR a, GM_ADDR b, GM_ADDR sa, GM_ADDR sb, GM_ADDR c, uint32_t m, uint32_t n, uint32_t k,
               uint32_t pitch = 0)
{
    // Strides can exceed the iteration extent. Prefetch and MMAD still use k.
    const uint32_t stride = pitch ? pitch : k;
    const uint32_t sk = (stride + 63) / 64 * 2;
    return {Catlass::GemmCoord(m, n, k),
            a,
            tla::MakeLayout<Data, Row>(m, stride),
            b,
            tla::MakeLayout<Data, Col>(stride, n),
            sa,
            tla::MakeMxScaleLayout<Scale, Row, false>(m, sk),
            sb,
            tla::MakeMxScaleLayout<Scale, Col, true>(sk, n),
            c,
            tla::MakeLayout<Output, Row>(m, n)};
}
}  // namespace MegaMoeTrainW8A8
