#pragma once

#include "Geom/Elements/Geometry/P1Queries.hpp"
#include <cstdint>

namespace DNDS::Geom::TreeOverset
{
    enum class MaterialRole : uint8_t
    {
        Foreground,
        Solid
    };

    /// Owned material data, with no partition-dependent global-sized index.
    /// A solid primitive is a certified part of the represented physical solid,
    /// never an extrapolated negative distance. Its union must equal the solid
    /// specified by the original FG wall representation (region-adapter input
    /// contract). It carries no numerical distance samples.
    struct MaterialCell
    {
        uint32_t body = 0;
        MaterialRole role = MaterialRole::Foreground;
        index persistentId = -1;
        Elem::ElemType type = Elem::UnknownElem;
        std::array<real, 24> coordinates{};
        std::array<real, 8> distance{}, nodalError{};
        real interpolationError = 0;

        ElementsGeometry::P1GeometryView Geometry() const
        {
            return {type, coordinates.data(), ElementsGeometry::Capabilities(type).nodes};
        }
        void Validate(int dimension) const;
    };
}
