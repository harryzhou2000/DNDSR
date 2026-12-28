#pragma once
#include "Cauchy/Physics/PerfectGas.hpp"
#include "DNDS/Core/NumericalStatus.hpp"

namespace DNDS::Cauchy
{
    /// The first three Roe waves share one speed. Apply it to the entire
    /// perturbation, then correct only the two acoustic projections. No
    /// tangent frame, characteristic matrices or flux block is constructed.
    DNDS_DEVICE_CALLABLE inline bool ApplyRoeAction(const PerfectGas &gas, const FlowState &left,
                                                    const FlowState &right, const Vector3 &normal,
                                                    const FlowState &delta, const Vector3 &speeds,
                                                    real diffusion, FlowState &out)
    {
        if (!gas.Admissible(left) || !gas.Admissible(right))
            return false;
        const real l = std::sqrt(left[0]), r = std::sqrt(right[0]);
        const real h = ((left[4] + gas.Pressure(left)) / l + (right[4] + gas.Pressure(right)) / r) / (l + r);
        Vector3 u{};
        real kinetic = 0, un = 0, dm = 0, dp = delta[4], norm2 = 0;
        for (int d = 0; d < 3; ++d)
        {
            u[d] = (left[d + 1] / l + right[d + 1] / r) / (l + r);
            kinetic += .5 * u[d] * u[d];
            un += normal[d] * u[d];
            dm += normal[d] * delta[d + 1];
            dp -= u[d] * delta[d + 1];
            norm2 += normal[d] * normal[d];
        }
        const real a2 = (gas.gamma - 1) * (h - kinetic);
        if (!(a2 > 0 && std::isfinite(a2) && std::abs(norm2 - 1) <= 1e-10))
            return false;
        const real a = std::sqrt(a2);
        const real pressure = (gas.gamma - 1) * (dp + kinetic * delta[0]) / a2;
        const real normalJump = (dm - un * delta[0]) / a;
        const real plus = .5 * (speeds[1] - speeds[0]) * (pressure + normalJump);
        const real minus = .5 * (speeds[2] - speeds[0]) * (pressure - normalJump);
        const real sum = plus + minus, difference = a * (plus - minus);
        const real base = speeds[0] + diffusion;
        out[0] = base * delta[0] + sum;
        for (int d = 0; d < 3; ++d)
            out[d + 1] = base * delta[d + 1] + u[d] * sum + normal[d] * difference;
        out[4] = base * delta[4] + h * sum + un * difference;
        return true;
    }
}
