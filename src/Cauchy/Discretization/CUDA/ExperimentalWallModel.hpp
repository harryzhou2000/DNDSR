#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"
#include "Cauchy/Boundary/ExperimentalWallExchange.hpp"
#include <cstdint>

namespace DNDS::Cauchy::CUDA
{
    struct WallRayFace
    {
        std::int32_t parent, zone, begin, end;
    };
    struct WallRayPoint
    {
        /// DNDSWM03: matching cell slot and end of its preceding pressure span.
        /// Legacy archives: a cell with guardEnd < 0, or a span [slot, guardEnd).
        std::int32_t slot, guardEnd;
        double height;
    };
    static_assert(sizeof(WallRayFace) == 16 && sizeof(WallRayPoint) == 16);

    /// Replace the stationary isothermal wall's tangential traction and heat
    /// in the integrated face flux before its conservative cell gather.
    void ApplyExperimentalWallModel(Runtime::ExecutionContext context,
                                     const RHSGeometryPublication &geometry,
                                     Runtime::ArrayView<const RHSKernelParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> parameters,
                                     Runtime::ArrayView<const WallRayFace, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> rays,
                                     Runtime::ArrayView<const WallRayPoint, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> points,
                                     Runtime::ArrayView<const std::int32_t, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> guards,
                                     Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> means,
                                     RHSFaceOutputs output, bool produceLow, int compactWindow);

    void EvaluateWallDonors(Runtime::ExecutionContext, WallModel::ExchangeMode, int window,
                            WallModel::Records<WallModel::DonorRow>, WallModel::Records<WallModel::PointRow>,
                            WallModel::Records<RHSKernelParameters>,
                            Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>,
                            Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>);

    void ApplyExchangedWallModel(Runtime::ExecutionContext, const RHSGeometryPublication &,
                                 WallModel::Records<RHSKernelParameters>, WallModel::ExchangeMode, int window,
                                 WallModel::WallRows,
                                 Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> means,
                                 Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> payload,
                                 RHSFaceOutputs, bool produceLow);

    using WMReadRows = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using WMWriteRows = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;

    void EvaluateMixedWallDonors(Runtime::ExecutionContext, WallModel::MixedControls, WallModel::Records<WallModel::DonorRow>,
                                 WallModel::Records<WallModel::PointRow>, WallModel::Records<RHSKernelParameters>,
                                 WMReadRows means, WMReadRows gradient, WMWriteRows output);
    void ApplyMixedWallModel(Runtime::ExecutionContext, const RHSGeometryPublication &, WallModel::MixedControls,
                             WallModel::Records<RHSKernelParameters>, WallModel::WallRows, WMReadRows means,
                             WMReadRows gradient, WMReadRows received, RHSFaceOutputs, bool produceLow);
}
