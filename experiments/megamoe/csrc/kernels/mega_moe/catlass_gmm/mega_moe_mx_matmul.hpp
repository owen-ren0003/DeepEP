// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#ifndef MEGA_MOE_CATLASS_MX_MATMUL_H
#define MEGA_MOE_CATLASS_MX_MATMUL_H

#include "tensor_api/tensor.h"
#include "catlass/detail/alignment.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "block_mmad_mx.hpp"
#include "w8a8_tuning.hpp"

namespace MegaMoeImpl::GmmKernel {

// The stage supplies either GM or AIV0 UB output. Select the CATLASS Fixpipe
// primitive by destination; UB must explicitly target AIV0, without splitting.
template <class Base>
struct MxStageTileCopy : Base {
    template <class TensorC>
    struct CopyL0CToDst {
        template <class TensorL0C>
        __aicore__ inline void operator()(const TensorC& dst, const TensorL0C& src, uint8_t unitFlag = 0)
        {
            if constexpr (TensorC::position == AscendC::TPosition::VECCALC) {
                Catlass::Gemm::Tile::CopyL0CToUBTla<Catlass::Arch::Ascend950, TensorL0C, TensorC,
                                                    Catlass::Gemm::Tile::CopyL0CToUBMode::NO_SPLIT,
                                                    Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>
                    copy;
                copy(dst, src, false, unitFlag);
            } else {
                typename Base::template CopyL0CToDst<TensorC> copy;
                copy(dst, src, unitFlag);
            }
        }
    };
};

// Adapter for the stage's tensor-API views. Slices already carry their byte
// offsets; reconstruct TLA views with the parent strides, never compact a tile.
template <class Config, bool WeightRowMajor = false>
class CatlassMxMatmul {
    using A = typename Config::ElementAType;
    using B = typename Config::ElementBType;
    using C = typename Config::ElementCType;
    using SA = typename Config::ElementMxScaleAType;
    using SB = typename Config::ElementMxScaleBType;
    using Arch = Catlass::Arch::Ascend950;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using BLayout = std::conditional_t<Config::IS_WEIGHT_NZ, Catlass::layout::nZ,
                                       std::conditional_t<WeightRowMajor, Row, Col>>;
    using SALayout = decltype(tla::MakeMxScaleLayout<SA, Row, false>(uint32_t{}, uint32_t{}));
    // Weight scales are [N, ceil(K/64), 2]: contiguous K-scale pairs for each N.
    using SBLayout = decltype(tla::MakeMxScaleLayout<SB, Col, true>(uint32_t{}, uint32_t{}));
    using TileCopy = MxStageTileCopy<
        Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, A, Row, B, BLayout, SA, SALayout, SB, SBLayout, C, Row, void>>;
    using Policy = std::conditional_t<DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE,
        MegaMoeTrainW8A8::TunedMxPolicy, Catlass::Gemm::MmadMx<Arch, true, 2, 1, false, 2, 2, 2, 2>>;
    using L1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
    using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
    using Block = Catlass::Gemm::Block::MegaMoeBlockMmadMx<Policy, L1, L0, A, B, C, void, TileCopy,
        Catlass::Gemm::Tile::TileMmadTla<Arch, A, typename TileCopy::LayoutTagL1A>,
        bool(DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE), 2, bool(DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH), false>;
    Catlass::Gemm::Block::MegaMoeResource resource_;
    Block block_;
    uint32_t k_ = 0;
    uint32_t n_ = 0;
    bool sharedL2_ = false;

    template <class Element, class Tensor, class Layout>
    __aicore__ inline auto GlobalView(const Tensor& src, const Layout& layout)
    {
        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(src.Data().Get()));
        const bool bypass =
            sharedL2_ ||
            (src.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE));
        gm.SetL2CacheHint(bypass ? AscendC::CacheMode::CACHE_MODE_DISABLE : AscendC::CacheMode::CACHE_MODE_NORMAL);
        return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
    }

    template <class Element, class Layout>
    __aicore__ inline auto GlobalViewRaw(GM_ADDR ptr, bool bypass, const Layout& layout)
    {
        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(ptr));
        gm.SetL2CacheHint((sharedL2_ || bypass) ? AscendC::CacheMode::CACHE_MODE_DISABLE
                                                : AscendC::CacheMode::CACHE_MODE_NORMAL);
        return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
    }

public:
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = BlockShape;
    struct L1Params {
        uint64_t kL1;
        uint64_t scaleKL1;
        uint32_t l1BufNum = 2;
    };

    __aicore__ inline CatlassMxMatmul() : block_(resource_) {}
    __aicore__ inline void SetSharedL2(bool sharedL2) { sharedL2_ = sharedL2; }
    __aicore__ inline ~CatlassMxMatmul()
    {
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    }
    __aicore__ inline void Init(const ProblemShape& shape, const BlockShape&, const L1Params&, bool, bool)
    {
        if (n_ != AscendC::Std::get<1>(shape) || k_ != AscendC::Std::get<2>(shape))
            block_.DiscardWeightPrefetch();
        n_ = AscendC::Std::get<1>(shape);
        k_ = AscendC::Std::get<2>(shape);
    }

    __aicore__ __attribute__((noinline)) void PrefetchRaw(
        GM_ADDR a, GM_ADDR sa, GM_ADDR b, GM_ADDR sb,
        uint32_t rows, uint32_t cols, uint32_t k, bool bypassB, bool bypassSB, bool withA)
    {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
        if (k_ >= 64U && (k_ % 64U == 0U) && cols == 256U && k == k_) {
            const uint32_t sk = ::CeilDiv(k_, 64U) * 2U;
            auto bv = GlobalViewRaw<B>(b, bypassB, tla::MakeLayout<B, BLayout>(k_, n_));
            auto sbv = GlobalViewRaw<SB>(sb, bypassSB, tla::MakeMxScaleLayout<SB, Col, true>(sk, n_));
            auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(k, cols));
            auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(sk, cols));
            if (withA) {
                auto av = GlobalViewRaw<A>(a, false, tla::MakeLayout<A, Row>(rows, k_));
                auto sav = GlobalViewRaw<SA>(sa, false, tla::MakeMxScaleLayout<SA, Row, false>(rows, sk));
                auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(rows, k));
                auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(rows, sk));
                block_.PrefetchTile(at, sat, bt, sbt, rows, cols, k);
            } else {
                block_.PrefetchWeight(bt, sbt, cols, k);
            }
        }
#else
        (void)a; (void)sa; (void)b; (void)sb; (void)rows; (void)cols; (void)k; (void)bypassB; (void)bypassSB; (void)withA;
#endif
    }

    template <uint32_t FixedN, uint32_t FixedK>
    __aicore__ __attribute__((noinline)) void RunRawFixed(
        GM_ADDR a, GM_ADDR b, GM_ADDR sa, GM_ADDR sb, GM_ADDR c,
        uint32_t rows, uint32_t cols, uint32_t k, bool bypassB, bool bypassSB)
    {
        const uint32_t parentK = FixedK ? FixedK : k_;
        const uint32_t parentN = FixedN ? FixedN : n_;
        const uint32_t actM = (FixedN && FixedK) ? 256U : rows;
        const uint32_t actN = (FixedN && FixedK) ? 256U : cols;
        const uint32_t actK = FixedK ? FixedK : k;
        const uint32_t scaleK = ::CeilDiv(parentK, 64U) * 2U;
        auto av = GlobalViewRaw<A>(a, false, tla::MakeLayout<A, Row>(actM, parentK));
        auto bv = GlobalViewRaw<B>(b, bypassB, tla::MakeLayout<B, BLayout>(parentK, parentN));
        auto sav = GlobalViewRaw<SA>(sa, false, tla::MakeMxScaleLayout<SA, Row, false>(actM, scaleK));
        auto sbv = GlobalViewRaw<SB>(sb, bypassSB, tla::MakeMxScaleLayout<SB, Col, true>(scaleK, parentN));
        auto cv = GlobalViewRaw<C>(c, false, tla::MakeLayout<C, Row>(actM, parentN));
        auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(actM, actK));
        auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(actK, actN));
        auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(actM, scaleK));
        auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, actN));
        auto ct = tla::GetTile(cv, tla::MakeCoord(0, 0), tla::MakeShape(actM, actN));
        block_(at, bt, ct, Catlass::GemmCoord{actM, actN, actK}, sat, sbt);
    }

    __aicore__ inline void RunRaw(
        GM_ADDR a, GM_ADDR b, GM_ADDR sa, GM_ADDR sb, GM_ADDR c,
        uint32_t rows, uint32_t cols, uint32_t k, bool bypassB, bool bypassSB)
    {
#if DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE
        if (rows == 256U && cols == 256U && k == k_) {
            if (n_ == 7168U && k_ == 2560U) { RunRawFixed<7168, 2560>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            if (n_ == 5120U && k_ == 7168U) { RunRawFixed<5120, 7168>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            if (n_ == 6144U && k_ == 2560U) { RunRawFixed<6144, 2560>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            if (n_ == 5120U && k_ == 6144U) { RunRawFixed<5120, 6144>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            if (n_ == 7168U && k_ == 3072U) { RunRawFixed<7168, 3072>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            if (n_ == 6144U && k_ == 7168U) { RunRawFixed<6144, 7168>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            // L96: Constant-folded K-loop specializations for 200B (H=5120, F=1536) and P2 Small (H=3584, F=1792).
            if (n_ == 5120U && k_ == 1536U) { RunRawFixed<5120, 1536>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            if (n_ == 3072U && k_ == 5120U) { RunRawFixed<3072, 5120>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            if (n_ == 3584U && k_ == 1792U) { RunRawFixed<3584, 1792>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
            if (n_ == 3584U && k_ == 3584U) { RunRawFixed<3584, 3584>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB); return; }
        }
#endif
        RunRawFixed<0, 0>(a, b, sa, sb, c, rows, cols, k, bypassB, bypassSB);
    }

    template <class TB, class TSB>
    __aicore__ inline void PrefetchWeight(TB& b, TSB& sb, const BlockShape& shape)
    {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
        const bool bypassB =
            b.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE);
        const bool bypassSB =
            sb.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE);
        PrefetchRaw(nullptr, nullptr, reinterpret_cast<GM_ADDR>(b.Data().Get()),
                    reinterpret_cast<GM_ADDR>(sb.Data().Get()), 0U,
                    static_cast<uint32_t>(AscendC::Std::get<1>(shape)),
                    static_cast<uint32_t>(AscendC::Std::get<2>(shape)), bypassB, bypassSB, false);
#endif
    }

    template <class TA, class TSA, class TB, class TSB>
    __aicore__ inline void PrefetchTile(TA& a, TSA& sa, TB& b, TSB& sb, const BlockShape& shape)
    {
#if DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH
        const bool bypassB =
            b.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE);
        const bool bypassSB =
            sb.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE);
        PrefetchRaw(reinterpret_cast<GM_ADDR>(a.Data().Get()), reinterpret_cast<GM_ADDR>(sa.Data().Get()),
                    reinterpret_cast<GM_ADDR>(b.Data().Get()), reinterpret_cast<GM_ADDR>(sb.Data().Get()),
                    static_cast<uint32_t>(AscendC::Std::get<0>(shape)),
                    static_cast<uint32_t>(AscendC::Std::get<1>(shape)),
                    static_cast<uint32_t>(AscendC::Std::get<2>(shape)), bypassB, bypassSB, true);
#endif
    }

    template <class TA, class TB, class TSA, class TSB, class TBias, class TC>
    __aicore__ inline void operator()(TA& a, TB& b, TSA& sa, TSB& sb, TBias&, TC& c, const BlockShape& shape)
    {
        if constexpr (std::is_same_v<AscendC::Te::GetMemLocation<TC>, AscendC::Te::Location::UB>) {
            RunFixedUb(a, b, sa, sb, c, shape);
        } else {
            const bool bypassB =
                b.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE);
            const bool bypassSB =
                sb.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE);
            RunRaw(reinterpret_cast<GM_ADDR>(a.Data().Get()), reinterpret_cast<GM_ADDR>(b.Data().Get()),
                   reinterpret_cast<GM_ADDR>(sa.Data().Get()), reinterpret_cast<GM_ADDR>(sb.Data().Get()),
                   reinterpret_cast<GM_ADDR>(c.Data().Get()),
                   static_cast<uint32_t>(AscendC::Std::get<0>(shape)),
                   static_cast<uint32_t>(AscendC::Std::get<1>(shape)),
                   static_cast<uint32_t>(AscendC::Std::get<2>(shape)), bypassB, bypassSB);
        }
    }

    template <class TA, class TB, class TSA, class TSB, class TC>
    __aicore__ __attribute__((noinline, cold)) void RunFixedUb(
        TA& a, TB& b, TSA& sa, TSB& sb, TC& c, const BlockShape& shape)
    {
        const uint32_t parentK = k_;
        const uint32_t parentN = n_;
        const uint32_t rows = AscendC::Std::get<0>(shape);
        const uint32_t cols = AscendC::Std::get<1>(shape);
        const uint32_t k = AscendC::Std::get<2>(shape);
        const uint32_t scaleK = ::CeilDiv(parentK, 64U) * 2U;
        auto av = GlobalView<A>(a, tla::MakeLayout<A, Row>(rows, parentK));
        auto bv = GlobalView<B>(b, tla::MakeLayout<B, BLayout>(parentK, parentN));
        auto sav = GlobalView<SA>(sa, tla::MakeMxScaleLayout<SA, Row, false>(rows, scaleK));
        auto sbv = GlobalView<SB>(sb, tla::MakeMxScaleLayout<SB, Col, true>(scaleK, parentN));
        auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(rows, k));
        auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(k, cols));
        auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(rows, scaleK));
        auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, cols));
        AscendC::LocalTensor<C> ub(AscendC::TPosition::VECCALC, reinterpret_cast<uint64_t>(c.Data().Get()),
                                   rows * 256U);
        auto cv = tla::MakeTensor(ub, tla::MakeLayout<C, Row>(rows, 256U), Catlass::Arch::PositionUB{});
        auto ct = tla::GetTile(cv, tla::MakeCoord(0, 0), tla::MakeShape(rows, cols));
        block_(at, bt, ct, Catlass::GemmCoord{rows, cols, k}, sat, sbt);
    }
};
}  // namespace MegaMoeImpl::GmmKernel
#endif
