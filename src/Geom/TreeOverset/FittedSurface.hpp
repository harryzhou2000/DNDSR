#pragma once

#include "SpatialOverlay.hpp"
#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include <boost/range/iterator_range.hpp>

namespace DNDS::Geom::TreeOverset
{
    enum class PhysicalSide : uint8_t
    {
        Outside,
        Inside,
        OnWall
    };

    struct SurfaceCounters
    {
        uint64_t ownedFaces = 0, wallFaces = 0, localContacts = 0, contactLeaves = 0;
        uint64_t bodyLeafScans = 0, components = 0, sideRecords = 0;
        uint64_t materialAnchors = 0, parityQueries = 0, remoteRays = 0;
        uint64_t sentBytes = 0, receivedBytes = 0, peakQueuedBytes = 0;
        uint64_t maxCandidates = 0, faceBoxTests = 0;
        real seamError = 0;
    };

    /// One sparse record per relevant body, in the reference BG leaf order.
    /// A noncontact leaf uses the side of its entire clear component. A
    /// contact leaf stores one certified, off-wall interior anchor. A swept
    /// contact never licenses reusing the anchor side for all stage sites.
    struct FittedSide
    {
        uint32_t body;
        uint8_t probe = 0;
        bool inside = false, contact = false, swept = false, frontier = false;
        bool Reserved() const { return inside || swept; }
        bool SolidOnly() const { return inside && !frontier; }
    };

    /// Controller for physical sides. The common tree group owns the
    /// directory, vertex-link validation and bounded batches of parity rays.
    /// No domain-local operation posts communication. Point queries after
    /// publication read immutable facet handles only, including on holes.
    template <int dim>
    class FittedSurface
    {
        using Point = ElementsGeometry::GeometryPoint;
        using Pose = ElementsGeometry::RigidPose;
        using Cells = Cartesian::CartesianCellSpace<dim>;
        using Key = DyadicTree::DyadicNodeKey<dim>;
        SpatialOverlay<dim> _overlay;
        RootGeometry<dim> _world;
        std::vector<real> _travel;
        std::vector<index> _offsets;
        std::vector<FittedSide> _sides;
        SurfaceCounters _stats;
        bool _native = true;
        explicit FittedSurface(const SpatialOverlay<dim> &overlay)
            : _overlay(overlay), _world(overlay.Root(), overlay.Tree().Topology().Height()) {}
        Point Anchor(const Key &key, uint32_t body, uint8_t probe) const;
        struct Builder;

    public:
        static std::shared_ptr<const FittedSurface> Build(const SpatialOverlay<dim> &overlay,
                                                          const std::vector<real> &travel, real overlap,
                                                          unsigned depth, OptionalRef<const Cells> cells = {});
        const auto &Counters() const { return _stats; }
        bool NativeTopology() const { return _native; }
        auto Records(index leaf) const
        {
            const auto first = _sides.cbegin();
            if (_offsets.empty())
                return boost::make_iterator_range(first, first);
            return boost::make_iterator_range(first + _offsets.at(size_t(leaf)), first + _offsets.at(size_t(leaf + 1)));
        }
        bool Reserved(index leaf) const
        {
            for (const auto &side : Records(leaf))
                if (side.Reserved())
                    return true;
            return false;
        }
        /// Point must lie in this closed leaf at the requested, admitted
        /// pose. At epoch origin a clear leaf needs no segment test.
        DNDS_LOCAL_OPERATOR PhysicalSide Classify(index leaf, const FittedSide &side, const Point &point, const Pose &pose) const;
        DNDS_LOCAL_OPERATOR bool ContainsSolid(index leaf, const Point &point, const std::vector<Pose> &poses) const;
    };

    extern template class FittedSurface<2>;
    extern template class FittedSurface<3>;
}
