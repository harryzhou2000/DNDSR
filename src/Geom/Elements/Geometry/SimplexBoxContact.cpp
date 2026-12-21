#include "SimplexBoxContact.hpp"
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Intersections_3/Iso_cuboid_3_Triangle_3.h>
#include <CGAL/Intersections_3/Iso_cuboid_3_Tetrahedron_3.h>

namespace DNDS::Geom::ElementsGeometry::Detail
{
    bool SimplexBoxContact::Intersects(const QueryBox &box, bool tetrahedron) const
    {
        using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
        const auto point = [](const tPoint &p)
        { return Kernel::Point_3{p[0], p[1], p[2]}; };
        const Kernel::Iso_cuboid_3 cube(point(box.lower), point(box.upper));
        const auto a = point(vertices[0]), b = point(vertices[1]), c = point(vertices[2]);
        if (tetrahedron)
            return CGAL::do_intersect(Kernel::Tetrahedron_3(a, b, c, point(vertices[3])), cube);
        return CGAL::do_intersect(Kernel::Triangle_3(a, b, c), cube);
    }
}
