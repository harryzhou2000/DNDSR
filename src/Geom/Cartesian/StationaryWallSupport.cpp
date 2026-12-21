#include "StationaryWallSupport.hpp"
#include "BoundaryTreeContacts.hpp"
#include "Geom/Boundary/NearestCandidates.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Spatial/BoundingBoxTree.hpp"
#include <map>
#include <variant>

namespace DNDS::Geom::Cartesian
{
    namespace Q = ElementsGeometry;
    namespace
    {
        using Hit = Q::BoundarySegmentContact;
        struct Facet
        {
            BoundaryPrimitive id;
            real error;
            Q::PreparedBoundarySimplex geometry;
            tSmallCoords nodes;
            tPoint normal;
            real area;

            Facet(BoundaryPrimitive id, real error, const Q::P1GeometryView &view, int winding)
                : id(id), error(error), geometry(Q::PreparedBoundarySimplex::Prepare(view)), nodes(view.Coordinates())
            {
                const tPoint e = nodes.col(1) - nodes.col(0);
                if (nodes.cols() == 2)
                    normal = {e.y(), -e.x(), 0};
                else
                    normal = .5 * e.cross(tPoint(nodes.col(2) - nodes.col(0)));
                area = normal.norm();
                DNDS_check_throw_info(std::isfinite(area) && area > 0, "degenerate stationary wall primitive");
                normal *= winding / area;
            }

            tPoint FeatureNormal(const Q::BoundaryClosestWitness &witness) const
            {
                if (nodes.cols() == 2 || witness.FeatureDimension() != 0)
                    return normal;
                const auto weights = witness.BarycentricWeights();
                for (int i = 0; i < 3; ++i)
                    if (weights[i].lower == 1)
                    {
                        const tPoint a = nodes.col((i + 1) % 3) - nodes.col(i);
                        const tPoint b = nodes.col((i + 2) % 3) - nodes.col(i);
                        return normal * std::atan2(a.cross(b).norm(), a.dot(b));
                    }
                DNDS_check_throw_info(false, "missing incident wall vertex");
                return {};
            }
        };

        SpatialBox SegmentBox(const Q::GeometryPoint &a, const Q::GeometryPoint &b)
        {
            const auto from = a.Bounds(), to = b.Bounds();
            return {from.lower.cwiseMin(to.lower), from.upper.cwiseMax(to.upper)};
        }
    }

    struct StationaryWallSupport::Data
    {
        std::variant<std::monostate, CartesianSolidMask<2>, CartesianSolidMask<3>> certificate;
        std::vector<SolidCellRecord> centers;
        std::vector<Facet> facets;
        std::vector<size_t> quadrature;
        std::optional<BoundingBoxTree> boxes;
        StationaryWallCounters counters;

        struct Projection
        {
            Q::GeometryPoint point;
            tPoint normal;
            size_t facet;
            bool fluid;
        };

        Projection Closest(const Q::GeometryPoint &x, real range) const
        {
            const auto box = x.Bounds().Expanded(range);
            NearestCandidates candidates(x, range);
            boxes->QueryBox({box.lower, box.upper}, [&](index i)
                            { candidates.Add(i, facets[i].geometry); });
            uint64_t tests = 0;
            auto ties = candidates.Closest([&](index i) -> const auto &
                                           { return facets[i].geometry; }, tests);
            DNDS_check_throw_info(!ties.empty(), "incomplete stationary wall support or projection beyond range");
            std::sort(ties.begin(), ties.end(), [&](const auto &a, const auto &b)
                      { return facets[a.first].id.id < facets[b.first].id.id; });
            // Separate equally distant *different* features. Only facets at
            // the same exact nearest point contribute to its pseudonormal.
            std::map<std::string, std::vector<size_t>> groups;
            for (size_t i = 0; i < ties.size(); ++i)
                groups[ties[i].second.Point().CanonicalEncoding()].push_back(i);
            std::optional<Projection> result;
            for (const auto &[key, group] : groups)
            {
                const auto &[first, hit] = ties[group.front()];
                const auto feature = hit.FeatureDimension();
                const int dim = hit.Nodes();
                DNDS_check_throw_info((feature == dim - 1 && group.size() == 1) ||
                                          (feature == dim - 2 && group.size() == 2) || (dim == 3 && feature == 0 && group.size() >= 3),
                                      "incomplete incident wall star at facet " + std::to_string(facets[first].id.id));
                tPoint n = tPoint::Zero();
                for (auto entry : group)
                    n += facets[ties[entry].first].FeatureNormal(ties[entry].second);
                const auto length = n.norm();
                DNDS_check_throw_info(length > 128 * std::numeric_limits<real>::epsilon(), "vanishing wall pseudonormal");
                n /= length;
                const auto point = hit.Point();
                const tPoint delta = x.Approximate().value - point.Approximate().value;
                const real side = n.dot(delta);
                const bool contact = hit.WithinDistance(0);
                const real scale = std::max({range, x.Approximate().value.norm(), point.Approximate().value.norm()});
                DNDS_check_throw_info(contact || std::abs(side) > 128 * std::numeric_limits<real>::epsilon() * scale,
                                      "uncertain sign at immersed wall feature");
                const bool fluid = !contact && side > 0;
                DNDS_check_throw_info(!result || result->fluid == fluid, "inconsistent nearest-feature wall signs");
                if (!result || first == ties.front().first)
                    result.emplace(Projection{point, n, first, fluid});
            }
            return *result;
        }

        bool Clear(const Q::GeometryPoint &a, const Q::GeometryPoint &b, std::optional<size_t> startFacet = {}) const
        {
            bool clear = true;
            boxes->QueryBox(SegmentBox(a, b), [&](index i)
                            {
                if (!clear) return;
                const auto &geometry = facets[i].geometry;
                // a is an exact point of the emitting facet. The open
                // segment cannot touch that plane if b is off the plane.
                if (startFacet == size_t(i) && geometry.OrientedSide(b)) return;
                const auto hit = geometry.Segment(a,b);
                clear = hit == Hit::None || (startFacet && hit == Hit::Start); });
            return clear;
        }

        // A single transverse entry into the solid allows a terminal
        // extension. An exit, tangency or second sheet does not.
        std::optional<index> TerminalPatch(const Q::GeometryPoint &center, const Q::GeometryPoint &site) const
        {
            std::optional<index> patch;
            boxes->QueryBox(SegmentBox(center, site), [&](index i)
                            {
                const auto &facet = facets[i];
                const auto contact = facet.geometry.Segment(center,site);
                if (contact == Hit::None) return;
                const index label = facet.id.boundaryLabel >= 0 ? facet.id.boundaryLabel : facet.id.sectionLabel;
                const bool end = contact == Hit::End;
                DNDS_check_throw_info((end || contact == Hit::Interior) && (!patch || (end && *patch == label)) &&
                    facet.normal.dot(center.Approximate().value - site.Approximate().value) > 0,
                    "unresolved interior face path at wall facet " + std::to_string(facet.id.id) +
                        " from " + Format(center) + " to " + Format(site) + ", refine wall support");
                patch = label; });
            return patch;
        }

        static std::string Format(const Q::GeometryPoint &point)
        {
            const auto x = point.Approximate().value;
            return fmt::format("({:.17g},{:.17g},{:.17g})", x.x(), x.y(), x.z());
        }

        static WallIntercept Intercept(const std::shared_ptr<const Data> &data, size_t i,
                                       Q::GeometryPoint point, const tPoint &normal, real area)
        {
            const auto &id = data->facets[i].id;
            WallIntercept site{point.Approximate().value, normal, area};
            site.primitive = id.id;
            site.patch = id.boundaryLabel >= 0 ? id.boundaryLabel : id.sectionLabel;
            site.visible = [data, i, point = std::move(point)](const tPoint &target)
            { return data->Clear(point, Q::GeometryPoint::FromCoordinates(target), i); };
            return site;
        }
    };

    template <int dim>
    StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<dim> &space,
                                                         CartesianSolidMask<dim> certified,
                                                         const PreparedBoundaryQueries &boundary,
                                                         index body, int zone, size_t budget)
    {
        const auto &mesh = space.Mesh();
        const auto &tree = mesh.Topology();
        const auto &context = tree.Context();
        const auto &source = boundary.Source();
        const RootQueryGeometry<dim> root(mesh.Root(), tree.Topology().Height());
        auto data = std::make_shared<Data>();
        std::vector<std::optional<Q::PreparedSimplex>> owned;
        context->LocalStage([&]
                            {
            certified.ValidateFor(space);
            source.ValidateDistributedFor(*context);
            DNDS_check_throw_info(source.PhysicalDimension() == dim && source.Bodies().size() == 1 &&
                                  source.Bodies().front().id == body && source.Bodies().front().components == 1 &&
                                  source.Bodies().front().orientation != 0 && zone > 0, "expected one closed stationary wall");
            owned.resize(source.Size());
            for (index i = 0; i < source.Size(); ++i)
                if (source.Primitive(i).bodyId == body)
                {
                    const auto face = source.Geometry(i);
                    // The root is convex and these facets are planar P1
                    // simplices. Checking the owned vertices is sufficient
                    // even for a long, concave body near one side of the root.
                    for (int node=0;node<dim;++node)
                    {
                        Point<dim> point;
                        std::copy_n(face.Coordinates().col(node).data(),dim,point.begin());
                        for (const real x:mesh.Root().Normalized(point))
                            DNDS_check_throw_info(x>0 && x<1,"stationary immersed surface touches or leaves a Cartesian root boundary");
                    }
                    owned[i] = Q::PreparedSimplex::Prepare(Q::P1GeometryView(face.Type(), face.Coordinates().data(), dim));
                    ++data->counters.ownedFacets;
                } });
        const auto &description = source.Bodies().front();
        const auto error = description.maximumRepresentationError;
        std::map<index, size_t> local;
        std::vector<SpatialBox> boxes;
        const auto stats = WallDetail::VisitBoundaryTreeContacts(tree, mesh.Root(), source, owned, false, budget, size_t(tree.OwnedCount()), false, [=](index, real)
                                                                 { return std::optional<real>(error); }, [&](const auto &record, const auto &xyz, real uncertainty)
                                                                 {
                const auto [it, added] = local.try_emplace(record[0], data->facets.size());
                const auto slot = it->second;
                if (!added) return;
                {
                    BoundaryPrimitive id{record[0],record[1],record[2],record[3],record[4],Elem::ElemType(record[5]),record[6]};
                    const Q::P1GeometryView face(dim == 2 ? Elem::Line2 : Elem::Tri3, xyz.data(), dim);
                    data->facets.emplace_back(id, uncertainty, face, description.orientation);
                    const auto bounds = face.Bounds();
                    boxes.push_back({bounds.lower, bounds.upper});
                }
                // The half-open containing leaf owns this physical integral.
                // This matches the point placement in the force sampler.
                const tPoint x = data->facets[slot].nodes.rowwise().mean();
                Point<dim> p;
                std::copy_n(x.data(), dim, p.begin());
                const auto q = mesh.Root().Normalized(p);
                std::array<uint32_t, dim> location{};
                for (int axis = 0; axis < dim; ++axis)
                {
                    DNDS_check_throw_info(q[axis] >= 0 && q[axis] < 1, "wall quadrature outside root");
                    location[axis] = uint32_t(q[axis] * tree.Topology().LatticeSize());
                }
                if (tree.Directory().Owner(tree.Codec().Encode(location)) == tree.Rank())
                    data->quadrature.push_back(slot); }, 7);
        context->Preflight(MPI::AllreduceValue<MPI::Reduction::Sum>(index(data->quadrature.size()), context->Communicator()) == description.primitives, "missing or duplicate physical wall quadrature ownership");
        context->LocalStage([&]
                            {
            data->counters.retainedFacets = data->facets.size();
            data->counters.rounds = stats.rounds;
            data->counters.peakReceived = stats.peakReceived;
            data->counters.sentBytes = stats.facets.sentBytes;
            data->boxes.emplace(boxes, BoundingBoxBackend::Native);
            const auto lease = certified.AcquireRead();
            const auto rows = lease.HostView();
            data->centers.resize(tree.OwnedCount());
            for (index i = 0; i < tree.OwnedCount(); ++i)
            {
                auto record = rows.Record(i);
                if (record.kind == SolidCellKind::ForcingBand)
                {
                    ++data->counters.bandCenters;
                    const auto key = tree.OwnedNode(i);
                    const real h = std::ldexp(mesh.Root().side, -int(key.level));
                    const real radius = Q::NonnegativeSumUpper(2*h, error);
                    const auto side = data->Closest(root.ExactSample(key, 1u << dim), radius);
                    record = side.fluid ? SolidCellRecord{} : SolidCellRecord{body, zone, SolidCellKind::Hole};
                }
                data->centers[i] = record;
            }
            data->certificate = std::move(certified); });
        return StationaryWallSupport(std::move(data));
    }

    template <int dim>
    void StationaryWallSupport::ValidateFaces(const CartesianCellSpace<dim> &space,
                                              const CartesianSolidMask<dim> &numerical, int fluxOrder, int reconstructionOrder) const
    {
        const auto &tree = space.Mesh().Topology();
        tree.Context()->LocalStage([&]
                                   {
            const auto &certificate = std::get<CartesianSolidMask<dim>>(_data->certificate);
            certificate.ValidateFor(space);
            const auto certificateRead = certificate.AcquireRead();
            const auto certified = certificateRead.HostView();
            numerical.ValidateFor(space);
            const auto read = space.Mesh().AcquireRead();
            const auto grid = read.HostView();
            const auto mask = numerical.AcquireRead();
            const auto active = mask.HostView();
            const RootQueryGeometry<dim> root(space.Mesh().Root(), tree.Topology().Height());
            std::vector<Point<dim-1>> samples(1);
            for (int order : {fluxOrder, reconstructionOrder})
            {
                const Elem::Quadrature rule(Elem::Element{dim == 2 ? Elem::Line2 : Elem::Quad4},order);
                for (int q = 0; q < rule.GetNumPoints(); ++q)
                {
                    const auto reference = std::get<0>(rule.GetQuadraturePointInfo(q));
                    Point<dim-1> x;
                    std::copy_n(reference.data(),dim-1,x.begin());
                    samples.push_back(x);
                }
            }
            SortUnique(samples);
            for (index row = 0; row < tree.OwnedCount(); ++row)
            {
                if (!active.IsActive(row)) continue;
                std::optional<Q::GeometryPoint> center;
                for (const auto face : grid.CellFaces(row))
                {
                    const auto other = grid.OtherCell(row, face);
                    if (other < 0 || !active.IsActive(other) || grid.IsPeriodicFace(face)) continue;
                    if (other < row) continue;
                    // For aligned dyadic boxes the common face and both
                    // center paths stay in their union, also across a 2:1
                    // split. Reuse the whole-box certificates, never the
                    // numerical center decisions, to skip clear pairs.
                    if (root.HasExactLattice() && certified.Record(row).kind == SolidCellKind::Fluid &&
                        certified.Record(other).kind == SolidCellKind::Fluid) continue;
                    if (!center) center.emplace(root.ExactSample(tree.OwnedNode(row), 1u << dim));
                    const auto neighbor = root.ExactSample(grid.CellKey(other), 1u << dim);
                    DNDS_check_throw_info(_data->Clear(*center,neighbor),
                                          "immersed wall separates active centers at owned leaf " + std::to_string(row) + ", refine wall support");
                    for (const auto &reference : samples)
                    {
                        const auto x = grid.FacePoint(face,reference);
                        tPoint point = tPoint::Zero();
                        std::copy_n(x.begin(), dim, point.data());
                        const auto site = Q::GeometryPoint::FromCoordinates(point);
                        DNDS_check_throw_info(_data->TerminalPatch(*center,site) == _data->TerminalPatch(neighbor,site),
                            "conflicting wall patches on an interior flux path at leaf " + std::to_string(row));
                    }
                }
            } });
    }

    WallIntercept StationaryWallSupport::Project(const tPoint &x, real range, const tPoint &owner) const
    {
        const auto hit = _data->Closest(Q::GeometryPoint::FromCoordinates(x), range);
        auto result = Data::Intercept(_data, hit.facet, hit.point, hit.normal, 0);
        DNDS_check_throw_info(result.visible(owner) && result.normal.dot(owner - result.point) > 0,
                              "occluded projection from fluid owner to wall primitive " + std::to_string(result.primitive));
        return result;
    }

    bool StationaryWallSupport::ClearLocalSegment(const tPoint &start, const tPoint &end, index emittingPrimitive) const
    {
        const auto a = Q::GeometryPoint::FromCoordinates(start), b = Q::GeometryPoint::FromCoordinates(end);
        bool clear = true;
        _data->boxes->QueryBox(SegmentBox(a, b), [&](index i)
                               {
            const auto &facet=_data->facets[i];
            if (clear && facet.id.id!=emittingPrimitive)
                clear=facet.geometry.Segment(a,b)==Hit::None; });
        return clear;
    }

    std::vector<WallIntercept> StationaryWallSupport::Quadrature() const
    {
        std::vector<WallIntercept> rule;
        for (auto i : _data->quadrature)
        {
            const auto &f = _data->facets[i];
            const auto center = Q::P1GeometryView(f.geometry.Type(), f.nodes.data(), f.nodes.cols()).NodeAverage();
            rule.push_back(Data::Intercept(_data, i, center, f.normal, f.area));
        }
        return rule;
    }
    const StationaryWallCounters &StationaryWallSupport::Counters() const { return _data->counters; }
    const std::vector<SolidCellRecord> &StationaryWallSupport::Centers() const { return _data->centers; }

    template StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<2> &, CartesianSolidMask<2>, const PreparedBoundaryQueries &, index, int, size_t);
    template StationaryWallSupport StationaryWallSupport::Prepare(const CartesianCellSpace<3> &, CartesianSolidMask<3>, const PreparedBoundaryQueries &, index, int, size_t);
    template void StationaryWallSupport::ValidateFaces(const CartesianCellSpace<2> &, const CartesianSolidMask<2> &, int, int) const;
    template void StationaryWallSupport::ValidateFaces(const CartesianCellSpace<3> &, const CartesianSolidMask<3> &, int, int) const;
}
