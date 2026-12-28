#pragma once

#include "CFV/Detail/LocalRows.hpp"
#include "CFV/Math/BoundaryFaceFlags.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"

namespace DNDS::CFV::Detail
{
    /// A short target is a physical P1 gradient. Its implicit higher modes
    /// are zero. The scale is borrowed from the resident FV metric table.
    struct SweepTarget
    {
        Runtime::ArrayView<const real> values;
        const real *scales;
        index modes, width;
        DNDS_DEVICE_CALLABLE real operator()(index cell, index pos) const
        {
            if (!scales)
                return values(cell, pos);
            const index mode = pos % modes;
            return mode < width ? values(cell, pos / modes * width + mode) * scales[cell] : real(0);
        }
    };

    /// Immutable numeric publication; all pointers have the placement of the
    /// resident plan. No host owner, Eigen object, map or functor reaches kernels.
    struct ReconstructionDeviceView
    {
        BoundaryFaceFlagsView boundaryFlags;
        Runtime::ArrayView<const LocalIndex> offsets;
        Runtime::ArrayView<const index> neighbors;
        Runtime::ArrayView<const LocalIndex> faces, boundaryOffsets;
        Runtime::ArrayView<const uint8_t> rotationActive, faceSide;
        Runtime::ArrayView<const real> matrixAInvB, vectorAInvB, secondary, boundaryInjection, rotation, localInverse;
        Runtime::ArrayView<const float> matrixAInvB32, vectorAInvB32, boundaryInjection32, rawMatrixB32, localInverse32;
        index owned = 0, n = 0;
        real relax = 1, wbapCenterWeight = 10;
        bool rotated = false;
        bool quantized = false;
        bool raw = false, inverseTriangle = false, faceCoupling = false;
        bool packedRawB = false, packedInverse = false;
        Runtime::ArrayView<const real> cellScales;
        int dimension = 0;
        bool ValidTarget(index width, index components) const
        {
            return width == n * components ||
                   (dimension > 0 && width == dimension * components && cellScales.rows >= owned && cellScales.stride == 1);
        }
        SweepTarget Target(Runtime::ArrayView<const real> values, index components) const
        {
            return {values, values.width == n * components ? nullptr : cellScales.data, n, dimension};
        }
        /// One host launch check for every nested allocation; never called by
        /// point/row arithmetic. The placed plan retains all borrowed storage.
        void ValidateDevice(Runtime::Device expected) const
        {
            Runtime::ValidateViewDevices(expected, offsets, neighbors, faces, boundaryOffsets, rotationActive,
                                         matrixAInvB, vectorAInvB, secondary, boundaryInjection, rotation,
                                         matrixAInvB32, vectorAInvB32, boundaryInjection32, rawMatrixB32,
                                         localInverse, localInverse32, faceSide, cellScales);
        }
    };
    /// Widen compact single-precision storage at a general FP64 kernel load.
    struct ReconstructionMatrixRows
    {
        Runtime::ArrayView<const real> full;
        Runtime::ArrayView<const float> packed;
        DNDS_DEVICE_CALLABLE real operator()(index row, index col) const
        {
            return packed.data ? real(packed(row, col)) : full(row, col);
        }
    };
    /// Sweep-only projection, excluding WBAP/sampling data from kernel arguments.
    struct RawReconstructionSweepView
    {
        Runtime::ArrayView<const LocalIndex> offsets;
        Runtime::ArrayView<const index> neighbors;
        Runtime::ArrayView<const LocalIndex> faces, boundaryOffsets;
        Runtime::ArrayView<const uint8_t> rotationActive, faceSide;
        ReconstructionMatrixRows matrices, inverse;
        Runtime::ArrayView<const real> vectors, injection, rotation;
        index n;
        real relax;
        bool rotated, triangle, faceCoupling;
        explicit RawReconstructionSweepView(const ReconstructionDeviceView &p)
            : offsets(p.offsets), neighbors(p.neighbors), faces(p.faces), boundaryOffsets(p.boundaryOffsets),
              rotationActive(p.rotationActive), faceSide(p.faceSide), matrices{p.matrixAInvB, p.rawMatrixB32}, inverse{p.localInverse, p.localInverse32}, vectors(p.vectorAInvB),
              injection(p.boundaryInjection), rotation(p.rotation), n(p.n), relax(p.relax),
              rotated(p.rotated), triangle(p.inverseTriangle), faceCoupling(p.faceCoupling) {}
    };
    struct DeviceCharacteristicView
    {
        Runtime::ArrayView<const real> forward, inverse;
        index first = 0, count = 0;
        void ValidateDevice(Runtime::Device expected) const
        {
            if (count)
                Runtime::ValidateViewDevices(expected, forward, inverse);
        }
    };
    struct DevicePeriodicBlocks
    {
        Runtime::ArrayView<const index> starts;
        void ValidateDevice(Runtime::Device expected) const { starts.ValidateDevice(expected); }
        DNDS_DEVICE_CALLABLE index First(index component) const
        {
            for (index i = 0; i < starts.RowCount(); ++i)
            {
                const auto first = starts(i, 0);
                if (component >= first && component < first + 3)
                    return first;
            }
            return -1;
        }
    };
}
