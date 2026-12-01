#pragma once
#include "Cauchy/Physics/CompactGradientCharacteristics.hpp"
#include "CFV/Math/GradientLimiting.hpp"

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
}
