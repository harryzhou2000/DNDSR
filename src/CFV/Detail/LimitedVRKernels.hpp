#pragma once
#include "CFV/Detail/LocalRows.hpp"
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
        Runtime::ArrayView<const LocalIndex, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> offsets;
        LVRIndices neighbors;
        Runtime::ArrayView<const std::uint8_t, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> boundary;
        void ValidateDevice(Runtime::Device device) const { Runtime::ValidateViewDevices(device, offsets, neighbors, boundary); }
    };
    void BuildLimitedVRSeeds(LimitedVRStencilView, LocalRowSelection, LVRField scalars, LVRField gates,
                             LVRInput previous, LVROutput output, LimitedVRKernelParameters);
    void LimitedVRMaximum(LimitedVRStencilView, LocalRowSelection, LVRField input, LVROutput output,
                          std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask);
    void PublishLimitedVRMaximum(LimitedVRStencilView, LocalRowSelection, LVRField input,
                                 std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly,
                                 std::array<real, 4> caps, LVRInput base, unsigned mergeMask,
                                 LVRHistory history, LVRPenalty penalty, LimitedVRTemporalUpdate update);
    void LaunchLimitedVRSeeds(Runtime::ExecutionContext, LimitedVRStencilView, LocalRowSelection, LVRField scalars,
                              LVRField gates, LVRInput previous, LVROutput output, LimitedVRKernelParameters);
    void LaunchLimitedVRMaximum(Runtime::ExecutionContext, LimitedVRStencilView, LocalRowSelection, LVRField input, LVROutput output,
                                std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask);
    void LaunchPublishLimitedVRMaximum(Runtime::ExecutionContext, LimitedVRStencilView, LocalRowSelection,
                                       LVRField input, std::array<bool, 4> active,
                                       bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps,
                                       LVRInput base, unsigned mergeMask, LVRHistory history,
                                       LVRPenalty penalty, LimitedVRTemporalUpdate update);
}
