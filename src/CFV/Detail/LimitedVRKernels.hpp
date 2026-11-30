#pragma once
#include "CFV/Detail/ReconstructionDeviceView.hpp"
#include "CFV/Math/LimitedVR.hpp"

namespace DNDS::CFV::Detail
{
    using LVRIndices = Runtime::ArrayView<const index, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using LVRField = Runtime::PairReadView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using LVRInput = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using LVROutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using LVRHistory = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using LVRPenalty = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    struct LimitedVRStencilView
    {
        LVRIndices offsets, neighbors, boundary;
        void ValidateDevice(Runtime::Device device) const { Runtime::ValidateViewDevices(device, offsets, neighbors, boundary); }
    };
    void BuildLimitedVRSeeds(LimitedVRStencilView, Runtime::RowSelection, LVRField scalars, LVRField gates,
                             LVRInput previous, LVROutput output, LimitedVRKernelParameters);
    void LimitedVRMaximum(LimitedVRStencilView, Runtime::RowSelection, LVRField input, LVROutput output,
                          std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask);
    void PublishLimitedVRMaximum(LimitedVRStencilView, Runtime::RowSelection, LVRField input,
                                 std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly,
                                 std::array<real, 4> caps, LVRInput base, unsigned mergeMask,
                                 LVRHistory history, LVRPenalty penalty, LimitedVRTemporalUpdate update);
    void LaunchLimitedVRSeeds(Runtime::ExecutionContext, LimitedVRStencilView, Runtime::RowSelection, LVRField scalars,
                              LVRField gates, LVRInput previous, LVROutput output, LimitedVRKernelParameters);
    void LaunchLimitedVRMaximum(Runtime::ExecutionContext, LimitedVRStencilView, Runtime::RowSelection, LVRField input, LVROutput output,
                                std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask);
    void LaunchPublishLimitedVRMaximum(Runtime::ExecutionContext, LimitedVRStencilView, Runtime::RowSelection,
                                       LVRField input, std::array<bool, 4> active,
                                       bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps,
                                       LVRInput base, unsigned mergeMask, LVRHistory history,
                                       LVRPenalty penalty, LimitedVRTemporalUpdate update);
}
