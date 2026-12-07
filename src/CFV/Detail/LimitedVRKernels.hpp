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
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, offsets, neighbors, boundary);
            DNDS_check_throw_info(offsets.RowCount() == boundary.RowCount() + 1,
                                  "LVR stored stencil extent differs from its boundary mask");
        }
        DNDS_DEVICE_CALLABLE index OwnedCells() const { return boundary.RowCount(); }
        DNDS_DEVICE_CALLABLE index FaceCount(index cell) const { return offsets(cell + 1, 0) - offsets(cell, 0); }
        DNDS_DEVICE_CALLABLE index Neighbor(index cell, index slot) const { return neighbors(offsets(cell, 0) + slot, 0); }
        DNDS_DEVICE_CALLABLE bool BoundaryAdjacent(index cell) const { return boundary(cell, 0); }
    };
    /// Borrow the canonical Cartesian topology directly. No offsets, packed
    /// neighbors or boundary mask are materialized for the scalar operator.
    struct CartesianLimitedVRStencilView
    {
        Runtime::ArrayView<const index> cellFaces, faceCells;
        void ValidateDevice(Runtime::Device device) const { Runtime::ValidateViewDevices(device, cellFaces, faceCells); }
        DNDS_DEVICE_CALLABLE index OwnedCells() const { return cellFaces.RowCount(); }
        DNDS_DEVICE_CALLABLE index FaceCount(index cell) const { return cellFaces[cell].size(); }
        DNDS_DEVICE_CALLABLE index Neighbor(index cell, index slot) const
        {
            const auto parents = faceCells[cellFaces(cell, slot)];
            DNDS_HD_assert(parents[0] == cell || parents[1] == cell);
            return parents[parents[0] == cell ? 1 : 0];
        }
        DNDS_DEVICE_CALLABLE bool BoundaryAdjacent(index cell) const
        {
            for (index slot = 0; slot < FaceCount(cell); ++slot)
                if (Neighbor(cell, slot) == UnInitIndex)
                    return true;
            return false;
        }
    };
    template <class Stencil>
    void BuildLimitedVRSeeds(Stencil, LocalRowSelection, LVRField scalars, LVRField gates,
                             LVRInput previous, LVROutput output, LimitedVRKernelParameters);
    template <class Stencil>
    void LimitedVRMaximum(Stencil, LocalRowSelection, LVRField input, LVROutput output,
                          std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask);
    template <class Stencil>
    void PublishLimitedVRMaximum(Stencil, LocalRowSelection, LVRField input,
                                 std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly,
                                 std::array<real, 4> caps, LVRInput base, unsigned mergeMask,
                                 LVRHistory history, LVRPenalty penalty, LimitedVRTemporalUpdate update);
    template <class Stencil>
    void LaunchLimitedVRSeeds(Runtime::ExecutionContext, Stencil, LocalRowSelection, LVRField scalars,
                              LVRField gates, LVRInput previous, LVROutput output, LimitedVRKernelParameters);
    template <class Stencil>
    void LaunchLimitedVRMaximum(Runtime::ExecutionContext, Stencil, LocalRowSelection, LVRField input, LVROutput output,
                                std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask);
    template <class Stencil>
    void LaunchPublishLimitedVRMaximum(Runtime::ExecutionContext, Stencil, LocalRowSelection,
                                       LVRField input, std::array<bool, 4> active,
                                       bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps,
                                       LVRInput base, unsigned mergeMask, LVRHistory history,
                                       LVRPenalty penalty, LimitedVRTemporalUpdate update);
}
