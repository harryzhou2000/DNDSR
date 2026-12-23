#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Staging.hpp"
#include <cuda_runtime.h>

namespace DNDS::Cauchy::CUDA::Detail
{
    /// Borrow the usual coefficient bank. A complete four-lane interior
    /// segment can also share the constant part of its quadrature records.
    /// All shuffles finish before a numerical failure can retire a lane.
    template <int Modes>
    struct CartesianModalCTAOperands : StagedFaceFields<5, Modes, 3>
    {
        using StagedFaceFields<5, Modes, 3>::StagedFaceFields;
        using Geometry = CartesianRHSGeometry<3>;

        struct Header
        {
            index column, row[2];
            int zoneSlot, zoneId;
            real normal[3], distance, jacobian, inverseScale[2];
        };

        // A disabled header falls back before reading any other member.
        index face = UnInitIndex, first;
        std::array<index, 2> cells;
        Header shared;

        __device__ __forceinline__ void BindGeometry(const Geometry &g, const RHSKernelControls &controls,
                                                     const RHSFaceSegment &segment, int tiles, index faceId,
                                                     const std::array<index, 2> &parents, index begin)
        {
            // Alignment by four implies containment in one warp. These tests
            // depend only on the segment, so every lane in the mask joins.
            if (tiles != 1 || segment.points != 4 || segment.lanes != 4 || (segment.firstLane & 3) ||
                segment.firstLane + 4 > int(blockDim.x) || controls.frame.moving || controls.primitiveGradient ||
                parents[0] == UnInitIndex || parents[1] == UnInitIndex ||
                g.stencil.routing(faceId, 0).internalInterfaceSide >= 0 || !g.hasBasis)
                return;

            face = faceId;
            first = begin;
            cells = parents;
            Header source{};
            if (int(threadIdx.x) == segment.firstLane)
            {
                // The regular stencil owns orientation, routing and the
                // penalty rule. Cartesian periodic images only translate.
                const auto sample = g.FaceSample(segment.auxiliaryFace, first, false);
                DNDS_HD_assert(sample.side == 0 && !sample.changesFrame && sample.other == parents[1]);
                source.column = sample.jacobianColumn;
                source.zoneSlot = sample.zoneSlot;
                source.zoneId = sample.zoneId;
                for (int d = 0; d < 3; ++d)
                    source.normal[d] = sample.normal[d];
                source.distance = sample.viscousDistance;
                source.jacobian = g.stencil.metric.geometry.mesh.FaceJacobian(face);
                DNDS_HD_assert(g.basis.facePoints == 4 && g.basis.modes == Modes &&
                               g.basis.cachedDerivatives >= (controls.viscous ? 4 : 1));
                for (int side = 0; side < 2; ++side)
                {
                    DNDS_HD_assert(g.basis.IsActive(parents[side]));
                    source.row[side] = g.basis.CachedFaceRow(parents[side], face, 0, side);
                    source.inverseScale[side] = 2 / g.basis.mesh.CellSide(parents[side]);
                }
            }
            const unsigned mask = 15u << (segment.firstLane & 31);
            const auto broadcast = [mask](auto value)
            { return __shfl_sync(mask, value, 0, 4); };
            shared.column = broadcast(source.column);
            shared.zoneSlot = broadcast(source.zoneSlot);
            shared.zoneId = broadcast(source.zoneId);
            for (int d = 0; d < 3; ++d)
                shared.normal[d] = broadcast(source.normal[d]);
            shared.distance = broadcast(source.distance);
            shared.jacobian = broadcast(source.jacobian);
            for (int side = 0; side < 2; ++side)
            {
                shared.row[side] = broadcast(source.row[side]);
                shared.inverseScale[side] = broadcast(source.inverseScale[side]);
            }
        }

        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord InteriorSample(index auxiliary, index point) const
        {
            FiniteVolumeDetail::SampleRecord sample{};
            sample.cell = cells[0];
            sample.other = cells[1];
            sample.face = face;
            sample.point = point;
            sample.side = 0;
            sample.zoneSlot = shared.zoneSlot;
            sample.zoneId = shared.zoneId;
            sample.auxiliaryFace = auxiliary;
            sample.jacobianColumn = shared.column;
            sample.boundaryPoint = UnInitIndex;
            sample.viscousDistance = shared.distance;
            sample.rotation[0] = sample.rotation[4] = sample.rotation[8] = 1;
            for (int d = 0; d < 3; ++d)
                sample.normal[d] = shared.normal[d];
            return sample;
        }

        DNDS_HD_INLINE CFV::Math::CartesianBasisRow<3> InteriorBasis(const Geometry &g, index point, int side) const
        {
            const index row = shared.row[side] + (point - first);
            return {g.basis.referenceFaceBasis[row].data(), Modes, shared.inverseScale[side]};
        }

        DNDS_HD_INLINE real InteriorWeight(const Geometry &g, index point) const
        {
            return shared.jacobian * g.stencil.metric.geometry.faceRule(point - first, 3);
        }
    };
}
