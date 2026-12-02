#pragma once

#include "Geom/Elements/Geometry/P1Queries.hpp"

namespace DNDS::Geom::TreeOverset
{
    enum class DistanceTag : uint8_t
    {
        Exterior,
        Finite,
        Solid,
        Unresolved
    };
    struct DistanceSample
    {
        DistanceTag tag = DistanceTag::Exterior;
        ElementsGeometry::ScalarInterval value{};
        index donorId = -1;
        real nominal = 0;
    };
    template <int dim>
    struct BodyDistanceStack
    {
        uint32_t body = 0;
        /// Geometric corners in axis-bit order. Priority never samples a center.
        std::array<DistanceSample, 1u << dim> samples;
        bool available = false, reserved = false;
        /// Optional common boundary-priority nomination from supplied FG
        /// nodal values. This is not a distance evaluation at a BG point.
        real selfNomination = std::numeric_limits<real>::infinity();
    };
}
