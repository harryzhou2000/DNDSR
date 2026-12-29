#pragma once

#include "FittedSurface.hpp"

namespace DNDS::Geom::TreeOverset
{
    struct SupportCounters
    {
        uint64_t coverQueries = 0, coverProcessedCells = 0, residualFaceTests = 0;
        uint64_t witnessTests = 0, uncertainCovers = 0, solidOnlyCovers = 0;
        uint64_t selectedFaces = 0, frontierRejects = 0;
        void Add(const SupportCounters &part)
        {
            coverQueries += part.coverQueries;
            coverProcessedCells += part.coverProcessedCells;
            residualFaceTests += part.residualFaceTests;
            witnessTests += part.witnessTests;
            uncertainCovers += part.uncertainCovers;
            solidOnlyCovers += part.solidOnlyCovers;
            frontierRejects += part.frontierRejects;
        }
    };

    /// Build the boundary of the selected support. Each bit identifies a
    /// face of an authoritative real FG row. For an inactive wall parent
    /// the same physical face bounds the solid. For an active wall parent
    /// that interface cancels. No interior solid elements are constructed.
    template <int dim>
    class SupportBoundary
    {
        using Overlay = SpatialOverlay<dim>;
        using Point = ElementsGeometry::GeometryPoint;
        using Box = ElementsGeometry::QueryBox;
        using Key = DyadicTree::DyadicNodeKey<dim>;
        using World = RootGeometry<dim>;

        /// A direct-row Geom caller may have no native face relation. Join
        /// opposite oriented face loops in the local closed overlap. Both
        /// parents of a face meeting the queried box are guaranteed present.
        /// An unpaired face is kept and cannot cause a false positive cover.
        struct FaceKey
        {
            uint32_t body;
            uint8_t count;
            std::array<real, 12> points{};
            bool operator<(const FaceKey &other) const
            {
                return std::tie(body, count, points) < std::tie(other.body, other.count, other.points);
            }
        };

        static std::pair<FaceKey, bool> Canonical(uint32_t body, const MaterialFace &face)
        {
            const auto xyz = face.Geometry().Coordinates();
            const int n = int(xyz.cols());
            int start = 0;
            for (int i = 1; i < n; ++i)
                if (std::lexicographical_compare(xyz.col(i).data(), xyz.col(i).data() + 3, xyz.col(start).data(), xyz.col(start).data() + 3))
                    start = i;
            FaceKey forward{body, uint8_t(n)}, reverse{body, uint8_t(n)};
            for (int j = 0; j < n; ++j)
            {
                std::copy_n(xyz.col((start + j) % n).data(), 3, forward.points.begin() + j * 3);
                std::copy_n(xyz.col((start + n - j) % n).data(), 3, reverse.points.begin() + j * 3);
            }
            if (n == 2)
                return {forward, start == 0};
            return forward < reverse ? std::make_pair(forward, false) : std::make_pair(reverse, true);
        }

        static std::vector<uint8_t> JoinFaces(const Overlay &overlay, const Runtime::Array<uint8_t> &flags)
        {
            struct Parent
            {
                index row;
                uint8_t bit;
                bool orientation;
            };
            std::map<FaceKey, Parent> open;
            std::vector<uint8_t> masks(overlay.HandleCount());
            const auto active = flags.Read();
            for (size_t h = 0; h < masks.size(); ++h)
            {
                const auto cell = overlay.SupportCell(index(h));
                auto &mask = masks[h];
                if (!active.View()(h, 0))
                {
                    mask = cell.faces.wall;
                    continue;
                }
                const int count = Elem::Element{cell.type}.GetNumFaces();
                for (int f = 0; f < count; ++f)
                {
                    const auto bit = MaterialFaces::Bit(f);
                    if (bit & (cell.faces.wall | cell.faces.symmetry))
                        continue;
                    const auto [key, orientation] = Canonical(cell.body, cell.Face(f));
                    const auto [entry, fresh] = open.emplace(key, Parent{index(h), bit, orientation});
                    if (fresh)
                        mask |= bit;
                    else
                    {
                        const auto &parent = entry->second;
                        DNDS_check_throw_info(parent.bit && parent.orientation != orientation, "nonmanifold or misoriented selected P1 face");
                        masks[size_t(parent.row)] &= ~parent.bit;
                        entry->second.bit = 0;
                    }
                }
            }
            return masks;
        }

        /// Only for an exactly represented, axis-aligned leaf. The leaf
        /// interior is a subset of every admitted padded query interior.
        static bool InteriorVertex(const MaterialCell &cell, const ElementsGeometry::RigidPose &pose, const Box &query)
        {
            const auto coords = cell.Geometry().Coordinates();
            for (int i = 0; i < coords.cols(); ++i)
            {
                const auto p = pose.IsIdentity() ? Box{coords.col(i), coords.col(i)} : pose.PointBounds(coords.col(i));
                bool inside = true;
                for (int d = 0; d < dim; ++d)
                    inside &= query.lower[d] < p.lower[d] && p.upper[d] < query.upper[d];
                if (inside)
                    return true;
            }
            return false;
        }

    public:
        /// One publication per unique parent, with compact flags for queries.
        /// Native parent flags use one cross-domain halo stage. All direct
        /// fixtures share the same support and witness algorithm afterwards.
        static Runtime::Array<uint8_t> Publish(const Overlay &overlay, const FittedSurface<dim> &regions,
                                               const Runtime::Array<uint8_t> &active, SupportCounters &counters)
        {
            const auto context = overlay.Tree().Context();
            Runtime::Array<uint8_t> rows;
            std::vector<uint8_t> masks;
            if (regions.NativeTopology())
            {
                if (!overlay.Padding().empty())
                    masks = overlay.Owned().SelectedFaces(context, overlay.Padding().size(), active);
            }
            else
            {
                const auto flags = overlay.Share(active);
                // A parent owner need not own any of its incident BG leaves.
                // A single witness of cancellation from any incident rank
                // suffices. Reduce the remaining bits to the actual owner
                // before publishing identical masks to all consumers.
                Runtime::Array<uint8_t> local, global;
                context->LocalStage([&]
                                    {
                    const auto joined = JoinFaces(overlay, flags);
                    auto copy = [&](size_t count)
                    {
                        return Runtime::BuildArrayRows<uint8_t>(count, [](size_t) { return 1; },
                            [&](size_t i, auto dst) { dst[0] = joined[i]; }, 1);
                    };
                    local = copy(joined.size());
                    global = copy(overlay.Owned().size()); });
                const auto reverse = overlay.SourceToGeometry().Reverse();
                const Runtime::PayloadPlan payload(reverse, local.Layout(), Runtime::ElementSchema::Arithmetic<uint8_t>());
                auto binding = payload.Bind(local, global, Runtime::Reducer::Builtin<uint8_t>(Runtime::Reduction::BitAnd));
                binding.Begin().Wait();
                context->LocalStage([&]
                                    {
                    const auto read = global.Read();
                    masks.resize(overlay.Owned().size());
                    for (size_t i=0; i<masks.size(); ++i) masks[i] = read.View()(i,0); });
            }
            context->LocalStage([&]
                                {
                const auto read = active.Read();
                rows = Runtime::BuildArrayRows<uint8_t>(overlay.Owned().size(), [](size_t) { return 2; },
                    [&](size_t i, auto dst)
                    {
                        dst[0] = read.View()(i, 0);
                        dst[1] = masks.empty() ? 0 : masks.at(i);
                    }, 2); });
            auto result = overlay.Share(rows);
            context->LocalStage([&]
                                {
                for (size_t i = 0; i < overlay.Owned().size(); ++i)
                    for (unsigned bits = masks[i]; bits; bits &= bits - 1)
                        ++counters.selectedFaces; });
            return result;
        }

        struct Candidate
        {
            uint32_t body;
            Box box;
            bool solidOnly = false, witness = false, blocked = false;
        };

        /// Certify the same connected (possibly clipped) box for one body.
        /// An outward world AABB can reject coverage on possible contact.
        /// A positive witness must lie inside the true query. Routing only
        /// guarantees complete face support there, not in the AABB corners.
        /// Use closedness of the support at exact tangencies.
        template <class Handles, class Flags>
        DNDS_LOCAL_OPERATOR static void Evaluate(const Overlay &overlay, const FittedSurface<dim> &regions,
                                                 const World &world, index leaf, const Handles &handles, const Flags &flags,
                                                 const std::vector<real> &radii, unsigned depth,
                                                 std::vector<Candidate> &candidates, SupportCounters &counters)
        {
            candidates.clear();
            const auto key = overlay.Tree().OwnedNode(leaf);
            const auto box = world.CellBounds(key);
            auto get = [&](uint32_t b) -> Candidate &
            {
                for (auto &c : candidates)
                    if (c.body == b)
                        return c;
                ++counters.coverQueries;
                candidates.push_back({b, World::Expand(box, radii[b])});
                return candidates.back();
            };
            for (const auto &side : regions.Records(leaf))
            {
                auto &c = get(side.body);
                c.solidOnly = side.SolidOnly();
                // A nonzero probe means the original center was on the wall.
                c.witness = side.inside || side.probe != 0;
                counters.solidOnlyCovers += c.solidOnly;
            }
            // Reject on every possible residual-face hit before paying for
            // any inverse mapping or interpolation. A failed proof keeps BG.
            for (const auto h : handles)
            {
                const auto bits = flags(size_t(h), 1);
                if (!bits && !flags(size_t(h), 0))
                    continue;
                auto &c = get(overlay.Body(h));
                if (c.solidOnly || c.blocked || !bits || !World::Intersects(c.box, overlay.Bounds()[size_t(h)]))
                    continue;
                const auto cell = overlay.SupportCell(h);
                for (unsigned f = 0; (bits >> f) && !c.blocked; ++f)
                {
                    if (!(bits & MaterialFaces::Bit(f)))
                        continue;
                    const auto face = cell.Face(f);
                    ++counters.residualFaceTests;
                    const ElementsGeometry::PosedGeometryView posed(face.Geometry(), overlay.Poses()[c.body]);
                    const auto contact = ElementsGeometry::P1Surface::BoxContact(posed, c.box, true, depth);
                    c.blocked = contact != ElementsGeometry::QueryStatus::Outside;
                    counters.uncertainCovers += contact == ElementsGeometry::QueryStatus::Uncertain;
                    counters.frontierRejects += c.blocked;
                }
            }
            std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b)
                      { return a.body < b.body; });
            for (auto &c : candidates)
            {
                if (c.blocked || c.witness)
                    continue;
                const auto &pose = overlay.Poses()[c.body];
                const auto center = world.ExactSample(key, 1u << dim);
                const auto bounds = center.Bounds();
                std::optional<Point> reference;
                for (const auto h : handles)
                {
                    if (!flags(size_t(h), 0) || overlay.Body(h) != c.body)
                        continue;
                    const auto &extent = overlay.Bounds()[size_t(h)];
                    if (!World::Intersects(extent, c.box))
                        continue;
                    ++counters.coverProcessedCells;
                    const auto cell = overlay.SupportCell(h);
                    if (world.HasExactLattice() && InteriorVertex(cell, pose, box))
                    {
                        c.witness = true;
                        break;
                    }
                    if (!World::Intersects(extent, bounds))
                        continue;
                    ++counters.witnessTests;
                    if (!reference)
                        reference.emplace(pose.Inverse(center));
                    const auto hit = ElementsGeometry::P1Surface::ClassifyValidatedVolume(cell.Geometry(), *reference);
                    if (hit != ElementsGeometry::QueryStatus::Outside)
                    {
                        c.witness = true;
                        break;
                    }
                }
            }
        }
    };
}
