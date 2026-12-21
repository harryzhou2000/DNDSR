#pragma once

#include "P1Queries.hpp"

namespace DNDS::Geom::ElementsGeometry::Detail
{
    /// Nondegenerate input in represented world coordinates. Never round
    /// a posed vertex into this predicate. Only the boolean result is used.
    struct SimplexBoxContact
    {
        std::array<tPoint, 4> vertices;
        bool Intersects(const QueryBox &box, bool tetrahedron) const;
    };
}
