#pragma once

#include "DNDS/Core/DeviceMacros.hpp"
#include "DNDS/Core/Types.hpp"
#include <array>
#include <cmath>

namespace DNDS::Cauchy
{
    /// Immutable face-site record in boundary point order. Basis is physical
    /// displacement for direct P1 or the owner's mean-free modes at B.
    /// A negative law marks an ordinary boundary in the same table.
    struct ShiftedWall
    {
        static constexpr int Law = 0, Gamma = 1, RT = 2, Normal = 3, Basis = 6;
        static constexpr int Fraction = Basis + 19, Model = Fraction + 1, Width = Model + 4;
        static constexpr int NoSlip = 0, Isothermal = 1, Slip = 2;

        using State = std::array<real, 5>;

        /// A frozen mean-state wall closure uses the physical normal at B;
        /// its flux is still integrated on the numerical Cartesian face.
        template <class Rows, class NormalType>
        DNDS_DEVICE_CALLABLE static std::array<real, 3> PhysicalNormal(const Rows &rows, index point, const NormalType &normal)
        {
            std::array<real, 3> result{normal[0], normal[1], normal[2]};
            if (point >= 0 && point < rows.RowCount() && rows.Width() == Width && rows(point, Law) >= 0)
                for (int d = 0; d < 3; ++d)
                    result[d] = rows(point, Normal + d);
            return result;
        }

        /// The caller subtracts diffusion from the outward flux. Keep its
        /// normal stress and associated work, and replace only shear and
        /// heat. The contribution from each physical site is signed outward.
        template <class Site>
        DNDS_DEVICE_CALLABLE static void ReplaceShearHeat(const Site &site, const State &face, State &diffusion)
        {
            const real fraction = site[Fraction];
            if (!(fraction > 0))
                return;
            real normal = 0, work = 0;
            for (int d = 0; d < 3; ++d)
            {
                normal += diffusion[1 + d] * site[Normal + d];
                work += face[1 + d] / face[0] * site[Normal + d];
            }
            for (int d = 0; d < 3; ++d)
                diffusion[1 + d] -= fraction * (diffusion[1 + d] - normal * site[Normal + d]) + site[Model + d];
            diffusion[4] -= fraction * (diffusion[4] - normal * work) + site[Model + 3];
        }

        DNDS_DEVICE_CALLABLE static real Pressure(const State &u, real gamma)
        {
            if (!(u[0] > 0))
                return -1;
            return (gamma - 1) * (u[4] - .5 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / u[0]);
        }

        /// Remove the physical normal component of the temperature gradient.
        /// Only the energy derivative changes, by rho*cv*dT. The retained
        /// tangential heat flux can cross the surrogate Cartesian face.
        template <class Site>
        DNDS_DEVICE_CALLABLE static void Insulate(const Site &site, const std::array<real, 3> &temperature,
                                                  real densityCv, std::array<real, 3> &energy)
        {
            real normal = 0;
            for (int i = 0; i < 3; ++i)
                normal += site[Normal + i] * temperature[i];
            for (int i = 0; i < 3; ++i)
                energy[i] -= densityCv * normal * site[Normal + i];
        }

        // The face sample is both input and output. All velocity shifts are
        // primitive. The convective exterior is reflected about the target,
        // whereas the viscous penalty uses the shifted trace itself.
        template <class Site>
        DNDS_DEVICE_CALLABLE static bool Apply(const Site &site, const State &wall, State &face, bool exterior)
        {
            const bool gas = site[Gamma] > 0;
            const int offset = int(gas);
            const real pressure = gas ? Pressure(face, site[Gamma]) : 0;
            const real wallPressure = gas ? Pressure(wall, site[Gamma]) : 0;
            if (gas && (!(pressure > 0) || !(wallPressure > 0)))
                return false;
            const real density = gas ? face[0] : 1;
            real shifted = density;
            if (int(site[Law]) == Isothermal)
            {
                const real rt = pressure / density + site[RT] - wallPressure / wall[0];
                if (!(rt > 0))
                    return false;
                shifted = pressure / rt;
            }
            real normalSpeed = 0;
            for (int a = 0; a < 3; ++a)
                normalSpeed += site[Normal + a] * wall[offset + a];
            real speed2 = 0;
            for (int a = 0; a < 3; ++a)
            {
                const real constrained = int(site[Law]) == Slip ? normalSpeed * site[Normal + a] : wall[offset + a];
                const real u = face[offset + a] / density - (exterior ? 2 : 1) * constrained / (gas ? wall[0] : 1);
                if (!std::isfinite(u))
                    return false;
                face[offset + a] = shifted * u;
                speed2 += u * u;
            }
            if (gas)
            {
                face[0] = shifted;
                face[4] = pressure / (site[Gamma] - 1) + .5 * shifted * speed2;
                return std::isfinite(face[4]) && shifted > 0;
            }
            return std::isfinite(face[3]);
        }
    };
}
