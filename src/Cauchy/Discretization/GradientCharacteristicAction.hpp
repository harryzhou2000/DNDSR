#pragma once
#include "Cauchy/Physics/CompactGradientCharacteristics.hpp"
#include "CFV/Math/GradientLimiting.hpp"
#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"

namespace DNDS::Cauchy
{
    /// Equation-owned adapter used by the shared CFV WBAP row algorithm.
    /// The compact state is loaded once per face; each spatial direction
    /// transforms all five waves together to reuse pressure/acoustic terms.
    template <class View>
    struct CompactGradientAction
    {
        View parameters;
        struct FaceAction
        {
            CompactGradientCharacteristics basis;
            template <class Row>
            DNDS_DEVICE_CALLABLE void Forward(Row center, SpanView<real> other, SpanView<real> limited,
                                              index first, index count, index dim) const noexcept
            {
                DNDS_HD_assert(count == 5);
                for (index d = 0; d < dim; ++d)
                {
                    real left[5], right[5], a[5], b[5];
                    for (int j = 0; j < 5; ++j)
                    {
                        left[j] = center[(first + j) * dim + d];
                        right[j] = other[(first + j) * dim + d];
                    }
                    basis.Forward(left, a);
                    basis.Forward(right, b);
                    for (int j = 0; j < 5; ++j)
                        limited[(first + j) * dim + d] = CFV::Math::WBAPBiway(a[j], b[j]);
                }
            }
            DNDS_DEVICE_CALLABLE void Inverse(SpanView<real> limited, SpanView<real>,
                                              index first, index count, index dim) const noexcept
            {
                DNDS_HD_assert(count == 5);
                for (index d = 0; d < dim; ++d)
                {
                    real waves[5], result[5];
                    for (int j = 0; j < 5; ++j)
                        waves[j] = limited[(first + j) * dim + d];
                    basis.Inverse(waves, result);
                    for (int j = 0; j < 5; ++j)
                        limited[(first + j) * dim + d] = result[j];
                }
            }
        };
        template <class Values>
        DNDS_DEVICE_CALLABLE FaceAction Face(const Values &, index face) const noexcept
        {
            FaceAction result;
            for (int j = 0; j < CompactGradientCharacteristics::Width; ++j)
                result.basis.value[j] = parameters(face, j);
            return result;
        }
    };

    /// Prepare in the canonical face frame, identical on either cell visit.
    /// Means must already have their required halo; this helper communicates
    /// nothing and owns no face-sized storage.
    template <class Means>
    DNDS_DEVICE_CALLABLE NumericalResult<CompactGradientCharacteristics> PrepareCompactGradientFace(
        const FiniteVolumeStencilView &stencil, Means means, index first,
        index face, PerfectGas gas, bool checkInverse) noexcept
    {
        const auto parents = stencil.topology.FaceCells(face);
        FlowState left{}, right{};
        for (int j = 0; j < 5; ++j)
        {
            left[j] = means(parents[0], first + j);
            right[j] = parents[1] == UnInitIndex ? left[j] : means(parents[1], first + j);
        }
        const bool mirror = parents[1] == UnInitIndex && stencil.MirrorsBoundary(face);
        if (mirror || (parents[1] != UnInitIndex && stencil.metric.periodic.Rotates(face)))
        {
            const auto rotation = mirror ? stencil.metric.boundaryFlags.Reflection(face) : stencil.metric.periodic.OtherRotation(face, 0);
            const auto original = right;
            for (int i = 0; i < 3; ++i)
            {
                right[1 + i] = 0;
                for (int j = 0; j < 3; ++j)
                    right[1 + i] += rotation(i, j) * original[1 + j];
            }
        }
        const auto normal = stencil.metric.GetFaceMeanNorm(face);
        return CompactGradientCharacteristics::TryPrepare(gas, left, right,
                                                          {normal[0], normal[1], normal[2]}, checkInverse);
    }

    template <class Means>
    struct InlineCompactGradientAction
    {
        const FiniteVolumeStencilView &stencil;
        Means means;
        PerfectGas gas;
        index first, cell, owned;
        bool checkInverse;
        NumericalStatus &status;
        int &fallbacks;
        template <class Values>
        DNDS_DEVICE_CALLABLE typename CompactGradientAction<Means>::FaceAction Face(const Values &, index face) const noexcept
        {
            const auto result = PrepareCompactGradientFace(stencil, means, first, face, gas, checkInverse);
            if (!result && status)
                status = result.status.At(cell, face);
            const auto parents = stencil.topology.FaceCells(face);
            // Count each locally consumed face once, including a partition
            // face whose canonical first parent is a ghost on this rank.
            if (result && result.value.value[14] == 0 && (parents[0] == cell || parents[0] >= owned))
                ++fallbacks;
            return {result.value};
        }
    };
}
