#include "FittedSurface.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Cartesian/WallComponents.hpp"
#include "Geom/Spatial/BoundingBoxTree.hpp"

namespace DNDS::Geom::TreeOverset
{
    namespace
    {
        using ElementsGeometry::P1Surface;
        using Vertex = std::array<uint64_t, 3>;
        Vertex VertexKey(const tPoint &p)
        {
            Vertex v{};
            for (int d = 0; d < 3; ++d)
                v[d] = RealBits(p[d] == 0 ? 0 : p[d]);
            return v;
        }

        /// A rank owns an entire vertex link. Check orientation and one cycle
        /// (one path at an open seam). Counting edges alone misses pinches.
        /// The input key is the exact coordinate triple, including across ranks.
        using Link = std::array<uint64_t, 11>;
        template <int dim>
        void CheckLinks(std::vector<Link> &links)
        {
            std::sort(links.begin(), links.end());
            for (size_t i = 0, end; i < links.size(); i = end)
            {
                const auto &first = links[i];
                end = i + 1;
                while (end < links.size() && std::equal(first.begin(), first.begin() + 4, links[end].begin()))
                    ++end;
                const bool seam = first[4] & 1;
                if constexpr (dim == 2)
                {
                    const bool opposite = end == i + 2 && links[i][5] != links[i + 1][5];
                    DNDS_check_throw_info(opposite || (seam && end == i + 1), "open or misoriented fitted curve");
                }
                else
                {
                    std::map<Vertex, Vertex> next;
                    std::set<Vertex> incoming;
                    std::set<Vertex> onPlane;
                    for (size_t j = i; j < end; ++j)
                    {
                        const auto &link = links[j];
                        const Vertex before{link[5], link[6], link[7]}, after{link[8], link[9], link[10]};
                        DNDS_check_throw_info(before != after && next.emplace(before, after).second && incoming.emplace(after).second,
                                              "nonmanifold or inconsistently oriented fitted surface edge");
                        if (link[4] & 2)
                            onPlane.insert(before);
                        if (link[4] & 4)
                            onPlane.insert(after);
                    }
                    auto start = next.begin()->first;
                    size_t openings = 0;
                    for (const auto &arc : next)
                        if (!incoming.count(arc.first))
                        {
                            start = arc.first;
                            ++openings;
                        }
                    auto current = start;
                    for (size_t j = i; j < end; ++j)
                    {
                        const auto it = next.find(current);
                        DNDS_check_throw_info(it != next.end(), "disconnected fitted vertex link");
                        current = it->second;
                        next.erase(it);
                    }
                    DNDS_check_throw_info((!openings && current == start) ||
                                              (openings == 1 && seam && onPlane.count(start) && onPlane.count(current)),
                                          "open fitted boundary outside the symmetry seam");
                }
            }
        }

        template <class Visit>
        void VisitMask(uint8_t mask, Visit visit)
        {
            for (unsigned f = 0; mask; ++f, mask >>= 1)
                if (mask & 1)
                    visit(f);
        }

        struct FaceRef
        {
            index row;
            unsigned face;
            uint32_t body;
        };
        constexpr size_t batchBytes = 4 << 20;
    }

    template <int dim>
    auto FittedSurface<dim>::Anchor(const Key &key, uint32_t body, uint8_t probe) const -> Point
    {
        // Interior dyadic probes avoid rounding an exact boundary point onto
        // one side. An exhausted sequence is an explicit admission failure.
        tPoint ref = tPoint::Zero();
        for (int i = 0; i < dim && probe; ++i)
            ref[i] = (real((unsigned(probe) * (13 + 18 * i)) % 63) - 31) / 32;
        const auto p = probe ? _world.InteriorPoint(key, ref) : _world.ExactSample(key, 1u << dim);
        return _overlay.Poses()[body].Inverse(p);
    }

    template <int dim>
    struct FittedSurface<dim>::Builder
    {
        FittedSurface &out;
        const SpatialOverlay<dim> &overlay;
        const RootGeometry<dim> &world;
        const std::vector<real> &travel;
        const real overlap;
        const unsigned depth;
        SurfaceCounters &stats;
        std::vector<uint64_t> counts;
        std::vector<FaceRef> owned;
        std::vector<SpatialBox> boxes;
        std::optional<BoundingBoxTree> bvh;
        SpatialBox extent;
        struct Query
        {
            uint32_t body;
            index seed;
            uint8_t probe;
            bool component, inside = false;
        };
        struct Record
        {
            index leaf;
            FittedSide side;
        };
        std::vector<Record> records;
        std::vector<Query> queries;
        std::vector<std::vector<index>> blocked;
        std::vector<std::pair<unsigned, int>> axes;

        Builder(FittedSurface &result, const std::vector<real> &displacement, real margin, unsigned divisions)
            : out(result), overlay(out._overlay), world(out._world), travel(displacement), overlap(margin),
              depth(divisions), stats(out._stats) {}

        void AddTraffic(const Setup::RoundCounters &rounds)
        {
            stats.sentBytes += rounds.requests.sentBytes + rounds.replies.sentBytes + rounds.controls.sentBytes;
            stats.receivedBytes += rounds.requests.receivedBytes + rounds.replies.receivedBytes + rounds.controls.receivedBytes;
            stats.peakQueuedBytes = std::max(stats.peakQueuedBytes, rounds.peakQueuedBytes);
        }

        DNDS_LOCAL_OPERATOR bool OnPlane(uint32_t b, const tPoint &p, bool measure = false)
        {
            const auto &seam = overlay.Symmetry()[b];
            if (!seam.Enabled())
                return false;
            const auto point = overlay.Poses()[b].Apply(Point::FromCoordinates(p));
            const auto box = world.NormalizedPoint(point).Bounds();
            const auto axis = seam.side / 2;
            const real delta = std::max(std::abs(box.lower[axis] - (seam.side & 1)),
                                        std::abs(box.upper[axis] - (seam.side & 1))) *
                               overlay.Root().side;
            if (measure)
                stats.seamError = std::max(stats.seamError, delta);
            return delta <= seam.tolerance;
        }

        DNDS_LOCAL_OPERATOR void Collect()
        {
            counts.assign(3 * travel.size() + 1, 0);
            counts.back() = !overlay.Owned().NativeTopology();
            blocked.resize(travel.size());
            axes.resize(travel.size(), {0, 1});
            for (size_t b = 0; b < travel.size(); ++b)
            {
                counts[2 * travel.size() + b] = overlay.Owned().DeclaresWall(uint32_t(b));
                // Inward rays never cross a logical closure on the root.
                const auto &seam = overlay.Symmetry()[b];
                if (!seam.Enabled())
                    continue;
                tPoint inward = tPoint::Zero();
                for (int j = 0; j < dim; ++j)
                    inward[j] = (seam.side & 1 ? -1 : 1) * overlay.Root().axes[j][seam.side / 2];
                const tPoint n = overlay.Poses()[b].Rotation().transpose() * inward;
                Eigen::Index d = 0;
                n.cwiseAbs().maxCoeff(&d);
                axes[b] = {unsigned(d), n[d] > 0 ? 1 : -1};
            }
            for (size_t row = 0; row < overlay.Owned().size(); ++row)
            {
                const auto bits = overlay.Owned().Faces(row);
                if (!(bits.wall | bits.exterior | bits.symmetry))
                    continue;
                const auto source = overlay.Owned()[row];
                VisitMask(bits.symmetry, [&](unsigned f)
                          {
                    const auto face = source.Face(f);
                    const auto xyz = face.Geometry().Coordinates();
                    for (int j = 0; j < xyz.cols(); ++j)
                        DNDS_check_throw_info(OnPlane(source.body, xyz.col(j), true), "FG symmetry zone leaves the declared BG root side");
                    ++counts[source.body * 2 + 1]; });
                const auto cell = overlay.SupportCell(index(row));
                VisitMask(bits.wall | bits.exterior, [&](unsigned f)
                          {
                    ++stats.ownedFaces;
                    if (!(bits.wall & MaterialFaces::Bit(f))) return;
                    ++stats.wallFaces;
                    ++counts[cell.body * 2];
                    owned.push_back({index(row), f, cell.body});
                    const auto face = cell.Face(f);
                    const auto box = face.Geometry().Bounds();
                    boxes.push_back({box.lower, box.upper});
                    extent.Add(boxes.back()); });
            }
        }

        /// Stream directed vertex links to deterministic owners on the common
        /// communicator. The hash chooses a rank only. Equality uses all words.
        void ValidateTopology(const std::shared_ptr<Runtime::CommunicationContext> &context)
        {
            const auto &tree = overlay.Tree();
            std::vector<Link> links;
            std::array<Link, 24> pending;
            unsigned begin = 0, end = 0;
            size_t row = 0;
            Setup::RoundCounters rounds;
            using Packet = std::pair<int, Link>;
            Setup::SendRows<11>(context, batchBytes, [&]() -> std::optional<Packet>
                                {
                for (;;)
                {
                    while (begin == end)
                    {
                        if (row == overlay.Owned().size()) return {};
                        const auto i = row++;
                        const auto bits = overlay.Owned().Faces(i);
                        if (!(bits.wall | bits.exterior)) continue;
                        const auto cell = overlay.SupportCell(index(i));
                        begin = end = 0;
                        VisitMask(bits.wall | bits.exterior, [&](unsigned f)
                        {
                            const auto face = cell.Face(f);
                            const auto xyz = face.Geometry().Coordinates();
                            const int n = int(xyz.cols());
                            bool seam[4]{};
                            for (int j = 0; j < n; ++j) seam[j] = OnPlane(cell.body, xyz.col(j));
                            for (int j = 0; j < n; ++j)
                            {
                                auto &link = pending.at(end++);
                                link = {};
                                link[0] = 2 * uint64_t(cell.body) + bool(bits.exterior & MaterialFaces::Bit(f));
                                const auto v = VertexKey(xyz.col(j));
                                std::copy(v.begin(), v.end(), link.begin() + 1);
                                const auto a = (j + n - 1) % n, c = (j + 1) % n;
                                link[4] = unsigned(seam[j]) + 2 * unsigned(seam[a]) + 4 * unsigned(seam[c]);
                                if constexpr (dim == 2)
                                    link[5] = j;
                                else
                                {
                                    const auto u = VertexKey(xyz.col(a)), w = VertexKey(xyz.col(c));
                                    std::copy(u.begin(), u.end(), link.begin() + 5);
                                    std::copy(w.begin(), w.end(), link.begin() + 8);
                                }
                            }
                        });
                    }
                    const auto &link = pending[begin++];
                    uint64_t hash = 0;
                    for (int j = 0; j < 4; ++j)
                        hash ^= link[j] + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
                    hash ^= hash >> 33;
                    hash *= 0xff51afd7ed558ccdULL;
                    hash ^= hash >> 33;
                    const int owner = int(hash % tree.Size());
                    if (owner != tree.Rank()) return Packet{owner, link};
                    links.push_back(link);
                } }, [&](const auto &message)
                                {
                auto &link = links.emplace_back();
                std::copy_n(message, link.size(), link.begin()); }, rounds);
            AddTraffic(rounds);
            context->LocalStage([&]
                                { CheckLinks<dim>(links); });
        }

        // Independent leaf ranges write deterministic, rank-local batches.
        // No MPI is called by a worker. Merge in leaf order before walking
        // components, so the probes and their ray IDs do not depend on OMP.
        struct Contacts
        {
            std::vector<Record> records;
            std::vector<Query> queries;
            uint64_t materialAnchors = 0, maxCandidates = 0, localContacts = 0, faceBoxTests = 0;
        };

        /// Try the reference leaf's center first. A strict material hit at
        /// *any* real parent, including an inactive one, fixes an exterior
        /// anchor. A miss is never used without a separate filled-region proof.
        template <class Handles>
        DNDS_LOCAL_OPERATOR void ContactProbe(index leaf, FittedSide &side, const Handles &handles, Contacts &batch) const
        {
            const auto key = overlay.Tree().OwnedNode(leaf);
            const auto b = side.body;
            for (unsigned probe = 0; probe < 64; ++probe)
            {
                const auto point = out.Anchor(key, b, uint8_t(probe));
                const auto materialBox = point.Bounds();
                bool onWall = false;
                for (index h : handles)
                {
                    const auto mask = overlay.Faces(h).wall;
                    if (!mask || overlay.Body(h) != b)
                        continue;
                    const auto cell = overlay.SupportCell(h);
                    VisitMask(mask, [&](unsigned f)
                              {
                        const auto face = cell.Face(f);
                        if (world.Intersects(materialBox, face.Geometry().Bounds()) &&
                            P1Surface::RayParity(face.Geometry(), point, 0, 1).originOnSurface)
                            onWall = true; });
                    if (onWall)
                        break;
                }
                if (onWall)
                    continue;
                side.probe = uint8_t(probe);
                const auto box = overlay.Poses()[b].Apply(point).Bounds();
                for (index h : handles)
                {
                    if (!world.Intersects(box, overlay.Bounds()[size_t(h)]) || overlay.Body(h) != b)
                        continue;
                    const auto cell = overlay.SupportCell(h);
                    if (P1Surface::ClassifyValidatedVolume(cell.Geometry(), point) != ElementsGeometry::QueryStatus::Outside)
                    {
                        ++batch.materialAnchors;
                        return;
                    }
                }
                batch.queries.push_back({b, leaf, side.probe, false});
                return;
            }
            throw std::runtime_error("failed to find an off-wall anchor in a fitted contact leaf");
        }

        template <class Lease>
        DNDS_LOCAL_OPERATOR void DiscoverRange(const Lease &read, index first, index last, Contacts &batch) const
        {
            const auto &tree = overlay.Tree();
            for (index leaf = first; leaf < last; ++leaf)
            {
                const auto handles = read.BorrowRow(size_t(leaf));
                batch.maxCandidates = std::max<uint64_t>(batch.maxCandidates, handles.size());
                const size_t start = batch.records.size();
                for (const auto h : handles)
                {
                    const auto mask = overlay.Faces(h).wall;
                    if (!mask)
                        continue;
                    const auto cell = overlay.SupportCell(h);
                    const auto b = cell.body;
                    const auto box = world.CellBounds(tree.OwnedNode(leaf));
                    const auto sweep = world.Expand(box, travel[b]);
                    const auto full = world.Expand(box, ElementsGeometry::NonnegativeSumUpper(overlap, travel[b]));
                    if (!world.Intersects(overlay.Bounds()[size_t(h)], full))
                        continue;
                    auto it = std::find_if(batch.records.begin() + start, batch.records.end(), [&](const Record &r)
                                           { return r.side.body == b; });
                    if (it == batch.records.end())
                    {
                        batch.records.push_back({leaf, {b}});
                        it = std::prev(batch.records.end());
                    }
                    auto &side = it->side;
                    VisitMask(mask, [&](unsigned f)
                              {
                        ++batch.localContacts;
                        if (side.frontier && side.contact) return;
                        const auto face = cell.Face(f);
                        const ElementsGeometry::PosedGeometryView posed(face.Geometry(), overlay.Poses()[b]);
                        auto test = [&](const auto &q, bool open)
                        {
                            ++batch.faceBoxTests;
                            return P1Surface::MayIntersect(posed, q, open, depth);
                        };
                        side.contact |= !side.contact && test(box, false);
                        side.swept |= side.contact || (!side.swept && travel[b] > 0 && test(sweep, false));
                        side.frontier |= !side.frontier && test(full, true); });
                }
                for (size_t i = start; i < batch.records.size(); ++i)
                {
                    auto &side = batch.records[i].side;
                    if (!side.contact)
                        continue;
                    ContactProbe(leaf, side, handles, batch);
                }
            }
        }

        DNDS_LOCAL_OPERATOR void Discover(const Cartesian::CartesianMeshView<dim> &view)
        {
            const auto &tree = overlay.Tree();
            auto read = overlay.ReadLeafSupport();
            const index count = tree.OwnedCount();
            constexpr index block = 2048;
            const index parts = count / block + (count % block != 0);
            std::vector<Contacts> batches(static_cast<size_t>(parts));
            OMP::ForSetupRows(0, parts, [&](index part)
                              {
                const index first = part * block;
                DiscoverRange(read, first, first + std::min(block, count - first), batches[size_t(part)]); });
            for (auto &batch : batches)
            {
                stats.maxCandidates = std::max(stats.maxCandidates, batch.maxCandidates);
                stats.localContacts += batch.localContacts;
                stats.faceBoxTests += batch.faceBoxTests;
                stats.materialAnchors += batch.materialAnchors;
                for (const auto &item : batch.records)
                    if (item.side.contact)
                    {
                        ++stats.contactLeaves;
                        blocked[item.side.body].push_back(item.leaf);
                    }
                records.insert(records.end(), batch.records.begin(), batch.records.end());
                queries.insert(queries.end(), batch.queries.begin(), batch.queries.end());
                batch = {};
            }
            std::vector<uint8_t> visited(size_t(tree.OwnedCount()));
            std::vector<index> rows;
            for (uint32_t b = 0; b < travel.size(); ++b)
            {
                if (!counts[2 * b])
                    continue;
                std::fill(visited.begin(), visited.end(), 0);
                stats.bodyLeafScans += visited.size();
                for (auto leaf : blocked[b])
                    visited[leaf] = 1;
                for (size_t seed = 0; seed < visited.size(); ++seed)
                    if (!visited[seed])
                    {
                        ++stats.components;
                        queries.push_back({b, index(seed), 0, true});
                        Cartesian::VisitClearComponent(view, seed, visited, rows, [](size_t) {});
                    }
            }
            stats.parityQueries = queries.size();
            if (!boxes.empty())
                bvh.emplace(boxes, BoundingBoxBackend::Native);
        }

        DNDS_LOCAL_OPERATOR SpatialBox Ray(const Point &point, uint32_t body) const
        {
            const auto bounds = point.Bounds();
            SpatialBox ray{bounds.lower, bounds.upper};
            const auto [axis, sign] = axes[body];
            (sign > 0 ? ray.upper : ray.lower)[axis] = real(sign) * std::numeric_limits<real>::max();
            return ray;
        }

        DNDS_LOCAL_OPERATOR bool LocalParity(const Point &point, uint32_t body, const SpatialBox &ray) const
        {
            bool inside = false;
            if (!bvh || !extent.Intersects(ray))
                return false;
            const auto direction = axes[body];
            bvh->QueryBox(ray, [&](index i)
                          {
                const auto &item = owned[size_t(i)];
                if (item.body != body) return;
                const auto face = overlay.SupportCell(item.row).Face(item.face);
                const auto hit = P1Surface::RayParity(face.Geometry(), point, direction.first, direction.second);
                DNDS_check_throw_info(!hit.originOnSurface, "incomplete fitted wall contact discovery at the parity anchor");
                inside ^= hit.crosses; });
            return inside;
        }

        /// Only rank extents are replicated. A request names an exact shared
        /// root sample. No rounded coordinate, mesh pointer or facet list is
        /// exchanged. Each owned facet contributes exactly once to the XOR.
        void Resolve(const std::shared_ptr<Runtime::CommunicationContext> &context)
        {
            const auto &tree = overlay.Tree();
            std::array<uint64_t, 7> local{owned.size()};
            for (int d = 0; d < 3; ++d)
            {
                local[d + 1] = RealBits(extent.lower[d]);
                local[d + 4] = RealBits(extent.upper[d]);
            }
            const auto ranks = Setup::GatherRankMetadata(context, local);
            constexpr size_t width = 4 + dim;
            using Packet = std::pair<int, std::array<uint64_t, width>>;
            size_t next = 0, peer = 0;
            SpatialBox ray;
            Setup::RoundCounters rounds;
            Setup::PullRows<width>(context, batchBytes, batchBytes, 1, [&]() -> std::optional<Packet>
                                   {
                while (next < queries.size())
                {
                    auto &query = queries[next];
                    const auto key = tree.OwnedNode(query.seed);
                    if (!peer)
                    {
                        const auto point = out.Anchor(key, query.body, query.probe);
                        ray = Ray(point, query.body);
                        query.inside = LocalParity(point, query.body, ray);
                    }
                    while (peer < ranks.size())
                    {
                        const int destination = int(peer++);
                        const auto &r = ranks[destination];
                        if (!r[0] || destination == tree.Rank()) continue;
                        SpatialBox remote;
                        std::memcpy(remote.lower.data(), &r[1], 3 * sizeof(real));
                        std::memcpy(remote.upper.data(), &r[4], 3 * sizeof(real));
                        if (!remote.Intersects(ray)) continue;
                        Packet packet{destination, {next, query.body, query.probe, key.level}};
                        std::copy(key.anchor.begin(), key.anchor.end(), packet.second.begin() + 4);
                        return packet;
                    }
                    ++next;
                    peer = 0;
                }
                return {}; }, [&](const auto &request, std::vector<uint64_t> &reply)
                                   {
                DNDS_check_throw_info(request[1] < travel.size() && request[2] < 64 && request[3] <= tree.Topology().Height(),
                                      "invalid fitted parity request");
                Key key;
                key.level = uint8_t(request[3]);
                for (int d = 0; d < dim; ++d)
                {
                    DNDS_check_throw_info(request[4 + d] < tree.Topology().LatticeSize(), "invalid fitted sample");
                    key.anchor[d] = uint32_t(request[4 + d]);
                }
                const uint32_t body = uint32_t(request[1]);
                const auto point = out.Anchor(key, body, uint8_t(request[2]));
                reply.push_back(LocalParity(point, body, Ray(point, body))); }, [&](int, const auto &request, auto reply)
                                   {
                DNDS_check_throw_info(reply.size() == 1 && reply[0] <= 1, "missing or corrupt fitted parity result");
                queries.at(request[0]).inside ^= bool(reply[0]); }, rounds);
            stats.remoteRays = rounds.requests.sentRows;
            AddTraffic(rounds);
        }

        /// Revisit positive components only. Negative components require
        /// neither a dense body table nor a second retained copy of the tree.
        DNDS_LOCAL_OPERATOR void Publish(const Cartesian::CartesianMeshView<dim> &view)
        {
            const size_t leaves = size_t(overlay.Tree().OwnedCount());
            std::vector<uint8_t> visited(leaves);
            std::vector<index> rows;
            size_t last = travel.size();
            for (const auto &query : queries)
            {
                if (!query.inside)
                    continue;
                if (!query.component)
                {
                    records.push_back({query.seed, {query.body, query.probe, true}});
                    continue;
                }
                if (last != query.body)
                {
                    last = query.body;
                    std::fill(visited.begin(), visited.end(), 0);
                    for (index leaf : blocked[last])
                        visited[leaf] = 1;
                }
                Cartesian::VisitClearComponent(view, size_t(query.seed), visited, rows, [&](size_t row)
                                               { records.push_back({index(row), {query.body, 0, true}}); });
            }
            std::sort(records.begin(), records.end(), [](const Record &a, const Record &b)
                      { return std::tie(a.leaf, a.side.body) < std::tie(b.leaf, b.side.body); });
            out._offsets.resize(leaves + 1);
            out._sides.reserve(records.size());
            for (size_t i = 0, end; i < records.size(); i = end)
            {
                const auto leaf = records[i].leaf;
                auto side = records[i].side;
                end = i + 1;
                while (end < records.size() && records[end].leaf == leaf && records[end].side.body == side.body)
                {
                    const auto &extra = records[end++].side;
                    side.inside |= extra.inside;
                    side.contact |= extra.contact;
                    side.swept |= extra.swept;
                    side.frontier |= extra.frontier;
                    side.probe = std::max(side.probe, extra.probe);
                }
                if (!side.Reserved())
                    continue;
                ++out._offsets[size_t(leaf) + 1];
                out._sides.push_back(side);
            }
            std::partial_sum(out._offsets.begin(), out._offsets.end(), out._offsets.begin());
            stats.sideRecords = out._sides.size();
        }
    };

    template <int dim>
    auto FittedSurface<dim>::Build(const SpatialOverlay<dim> &overlay, const std::vector<real> &travel,
                                   real overlap, unsigned depth, OptionalRef<const Cells> cells)
        -> std::shared_ptr<const FittedSurface>
    {
        const auto &tree = overlay.Tree();
        const auto context = tree.Context();
        std::shared_ptr<FittedSurface> result;
        Setup::ControlRecord controls;
        context->LocalStage([&]
                            {
            result.reset(new FittedSurface(overlay));
            DNDS_check_throw_info(travel.size() == overlay.Poses().size() && depth <= 16 &&
                                      std::isfinite(overlap) && overlap >= 0, "invalid fitted surface controls");
            for (size_t b = 0; b < travel.size(); ++b)
                DNDS_check_throw_info(std::isfinite(travel[b]) && travel[b] >= 0 &&
                                          ElementsGeometry::NonnegativeSumUpper(overlap, travel[b]) <= overlay.Padding()[b],
                                      "incomplete fitted surface envelope");
            // Standalone surface construction has the same slot and
            // envelope contract as construction through Assembly.
            controls.Append(std::array<uint64_t, 4>{depth, RealBits(overlap), travel.size(), bool(cells)});
            for (const real distance : travel)
                controls.Append(RealBits(distance));
            result->_travel = travel;
            if (cells)
            {
                const auto &mesh = cells->Mesh();
                DNDS_check_throw_info(mesh.Topology().PublicationIdentity() == tree.PublicationIdentity() &&
                                          mesh.Root().side == overlay.Root().side && mesh.Root().origin == overlay.Root().origin &&
                                          mesh.Root().axes == overlay.Root().axes, "fitted surface has stale Cartesian cell space");
            } });
        controls.Agree(context);
        Builder work(*result, travel, overlap, depth);
        context->LocalStage([&]
                            { work.Collect(); });
        auto &counts = work.counts;
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{counts.data(), counts.size()}, context->Communicator());
        result->_native = !counts.back();
        bool any = false;
        for (size_t b = 0; b < travel.size(); ++b)
        {
            DNDS_check_throw_info(!counts[2 * travel.size() + b] || counts[2 * b], "declared fitted wall is empty");
            any |= counts[2 * b] > 0;
            DNDS_check_throw_info(!overlay.Symmetry()[b].Enabled() || counts[2 * b + 1], "declared fitted symmetry zone is empty");
        }
        if (!any)
            return result;
        work.ValidateTopology(context);
        // Standalone Geom callers may omit a cell space. Cauchy shares the
        // balanced all-leaf candidate space with the eventual publication.
        const auto mesh = cells ? cells->Mesh() : Cartesian::CartesianTreeMesh<dim>::Build(tree, overlay.Root());
        context->LocalStage([&]
                            {
            const auto access = mesh.AcquireRead();
            work.Discover(access.HostView()); });
        work.Resolve(context);
        context->LocalStage([&]
                            {
            const auto access = mesh.AcquireRead();
            work.Publish(access.HostView()); });
        return result;
    }

    template <int dim>
    PhysicalSide FittedSurface<dim>::Classify(index leaf, const FittedSide &side, const Point &point, const Pose &pose) const
    {
        bool inside = side.inside;
        if (!side.swept || (!side.contact && &pose == &_overlay.Poses()[side.body]))
            return inside ? PhysicalSide::Inside : PhysicalSide::Outside;
        const auto key = _overlay.Tree().OwnedNode(leaf);
        const auto target = pose.Inverse(point);
        // Solid membership implies the inverse image could have travelled
        // from its reference position to this exact site within the budget.
        // This also puts the entire segment in the true padded leaf, even
        // when the world AABB of a rotated leaf extends beyond local support.
        if (_travel[side.body] > 0 &&
            !_overlay.Poses()[side.body].Apply(target).WithinMaxDistance(point, _travel[side.body]))
            return PhysicalSide::Outside;
        const auto anchor = Anchor(key, side.body, side.probe);
        const auto a = anchor.Bounds(), b = target.Bounds();
        const ElementsGeometry::QueryBox segment{a.lower.cwiseMin(b.lower), a.upper.cwiseMax(b.upper)};
        const auto read = _overlay.ReadLeafSupport();
        for (index h : read.BorrowRow(size_t(leaf)))
        {
            const auto mask = _overlay.Faces(h).wall;
            if (!mask || _overlay.Body(h) != side.body)
                continue;
            const auto cell = _overlay.SupportCell(h);
            bool onWall = false;
            VisitMask(mask, [&](unsigned f)
                      {
                const auto face = cell.Face(f);
                if (!_world.Intersects(face.Geometry().Bounds(), segment)) return;
                const auto hit = P1Surface::SegmentParity(face.Geometry(), anchor, target);
                onWall |= hit.originOnSurface;
                inside ^= hit.crosses; });
            if (onWall)
                return PhysicalSide::OnWall;
        }
        return inside ? PhysicalSide::Inside : PhysicalSide::Outside;
    }

    template <int dim>
    bool FittedSurface<dim>::ContainsSolid(index leaf, const Point &point, const std::vector<Pose> &poses) const
    {
        for (const auto &side : Records(leaf))
            if (Classify(leaf, side, point, poses.at(side.body)) != PhysicalSide::Outside)
                return true;
        return false;
    }

    template class FittedSurface<2>;
    template class FittedSurface<3>;
}
