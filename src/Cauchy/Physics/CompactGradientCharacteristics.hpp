#pragma once
#include "Cauchy/Physics/PerfectGasCharacteristics.hpp"

namespace DNDS::Cauchy
{
    /** Perfect-gas five-wave action without stored transformation matrices.
     * The 20 scalars are u[3], n[3], t[3], s[3], q, H, a, 1/a,
     * (gamma-1)/a^2, u.n, u.t and u.s. t is unitOrthogonal(n), s=n cross t.
     * a==0 denotes the existing checked componentwise fallback. The producer
     * retains the dense basis conditioning check locally; neither dense table
     * is retained by a gradient-only consumer. RANS components are not waves.
     * Both backends use these operations, including the same accumulation
     * order. Regrouping the dense algebra can change roundoff near zero waves.
     */
    struct CompactGradientCharacteristics
    {
        static constexpr int Width = 20;
        real value[Width]{};
        DNDS_DEVICE_CALLABLE static CompactGradientCharacteristics Prepare(
            const Vector3 &normal, const FlowCharacteristics &checked) noexcept
        {
            CompactGradientCharacteristics result;
            if (checked.componentwiseFallback)
                return result;
            // Reuse the checked producer's Roe state and tangent basis. Do not
            // repeat EOS calls, square roots, dot products or tangent setup.
            for (int d = 0; d < 3; ++d)
            {
                result.value[d] = checked.velocity[d];
                result.value[3 + d] = normal[d];
                result.value[6 + d] = checked.inverse[6 + d];
                result.value[9 + d] = checked.inverse[11 + d];
            }
            result.value[12] = checked.inverse[4];
            result.value[13] = checked.enthalpy;
            result.value[14] = checked.soundSpeed;
            result.value[15] = 1. / checked.soundSpeed;
            result.value[16] = std::abs(checked.forward[20]);
            result.value[17] = checked.normalVelocity;
            result.value[18] = checked.inverse[9];
            result.value[19] = checked.inverse[14];
            return result;
        }
        DNDS_DEVICE_CALLABLE void Forward(const real *v, real *waves) const noexcept
        {
            if (value[14] == 0)
            {
                for (int j = 0; j < 5; ++j)
                    waves[j] = v[j];
                return;
            }
            const real pressure = value[16] * (v[4] - (value[0] * v[1] + value[1] * v[2] + value[2] * v[3]) + value[12] * v[0]);
            const real acoustic = ((value[3] * v[1] + value[4] * v[2] + value[5] * v[3]) - value[17] * v[0]) * value[15];
            waves[0] = v[0] - pressure;
            waves[1] = (value[6] * v[1] + value[7] * v[2] + value[8] * v[3]) - value[18] * v[0];
            waves[2] = (value[9] * v[1] + value[10] * v[2] + value[11] * v[3]) - value[19] * v[0];
            waves[3] = .5 * (pressure + acoustic);
            waves[4] = .5 * (pressure - acoustic);
        }
        DNDS_DEVICE_CALLABLE void Inverse(const real *waves, real *v) const noexcept
        {
            if (value[14] == 0)
            {
                for (int j = 0; j < 5; ++j)
                    v[j] = waves[j];
                return;
            }
            const real acoustic = waves[3] + waves[4], difference = waves[3] - waves[4];
            v[0] = waves[0] + acoustic;
            for (int d = 0; d < 3; ++d)
                v[d + 1] = value[d] * v[0] + value[6 + d] * waves[1] + value[9 + d] * waves[2] + value[14] * value[3 + d] * difference;
            v[4] = value[12] * waves[0] + value[18] * waves[1] + value[19] * waves[2] + value[13] * acoustic + value[14] * value[17] * difference;
        }
    };
}
