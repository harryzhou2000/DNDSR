#pragma once

#include "Geom/Elements/Geometry/P1Queries.hpp"
#include <cstdint>
#include <map>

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

    /// Scratch for a single set of body poses. Incident material cells share
    /// exact binary vertices even when they arrived from different owners.
    class MaterialBounds
    {
        std::vector<ElementsGeometry::RigidPose> _poses;
        std::vector<std::map<std::array<real, 3>, ElementsGeometry::QueryBox>> _vertices;

    public:
        explicit MaterialBounds(const std::vector<ElementsGeometry::RigidPose> &poses)
            : _poses(poses), _vertices(poses.size()) {}

        ElementsGeometry::QueryBox Bounds(const MaterialCell &cell)
        {
            const auto &pose = _poses.at(cell.body);
            const auto geometry = cell.Geometry();
            if (pose.IsIdentity())
                return geometry.Bounds();
            const auto nodes = geometry.Coordinates();
            auto &cache = _vertices[cell.body];
            ElementsGeometry::QueryBox bounds;
            for (index i = 0; i < nodes.cols(); ++i)
            {
                const std::array<real, 3> key{nodes(0, i), nodes(1, i), nodes(2, i)};
                auto it = cache.lower_bound(key);
                if (it == cache.end() || it->first != key)
                    it = cache.emplace_hint(it, key, pose.PointBounds(nodes.col(i)));
                const auto &vertex = it->second;
                if (i == 0)
                    bounds = vertex;
                else
                {
                    bounds.lower = bounds.lower.cwiseMin(vertex.lower);
                    bounds.upper = bounds.upper.cwiseMax(vertex.upper);
                }
            }
            bounds.Validate();
            return bounds;
        }
    };
}
