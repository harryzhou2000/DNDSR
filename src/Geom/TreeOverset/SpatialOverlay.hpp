#pragma once

#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "ForegroundSnapshot.hpp"
#include "RootGeometry.hpp"
#include "Geom/Setup/ControlRecord.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include "Geom/Setup/UniqueRowLookup.hpp"
#include "Geom/Elements/Geometry/P1VolumeCoverage.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/CheckedSize.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include <chrono>
#include <cstring>
#include <set>
#include <map>

namespace DNDS::Geom::TreeOverset
{
    template <int dim>
    class TreeOversetManager;

    /// Counts refer to owned material rows. The optional symmetry projection
    /// has a distinct certificate and is never used for interpolation.
    struct AdmissionCounts
    {
        uint64_t direct = 0, reused = 0, snapped = 0, snappedReused = 0;
        // By element (Hex8, Prism6, Pyramid5) and mapped decision
        // (filter, unsupported filter, environment, scale, margin).
        std::array<std::array<uint64_t, 5>, 3> mapped{};
        void Merge(const AdmissionCounts &other)
        {
            direct += other.direct;
            reused += other.reused;
            snapped += other.snapped;
            snappedReused += other.snappedReused;
            for (size_t t = 0; t < mapped.size(); ++t)
                for (size_t j = 0; j < mapped[t].size(); ++j)
                    mapped[t][j] += other.mapped[t][j];
        }
        void Record(Elem::ElemType type, ElementsGeometry::P1AdmissionPath path)
        {
            using Path = ElementsGeometry::P1AdmissionPath;
            if (path == Path::Direct)
                ++direct;
            else
                ++mapped[type == Elem::Hex8 ? 0 : (type == Elem::Prism6 ? 1 : 2)][size_t(path) - size_t(Path::Filtered)];
        }
    };

    struct OverlayCounters
    {
        uint64_t ownedPrimitives = 0, requestedIncidences = 0, servedIncidences = 0;
        uint64_t remoteRequestedIncidences = 0, remoteServedIncidences = 0;
        uint64_t geometrySentBytes = 0, geometryReceivedBytes = 0;
        uint64_t uniqueSupportGeometry = 0, remoteGeometrySentRows = 0, remoteGeometryReceivedRows = 0;
        uint64_t routeRequestRows = 0, peakPendingRows = 0, peakReceivedRows = 0;
        uint64_t incidenceBytes = 0, reverseBytes = 0, importedBytes = 0, boundsBytes = 0;
        uint64_t peakQueuedBytes = 0, boxScratchBytes = 0, lengthScratchBytes = 0, requestScratchBytes = 0;
        uint64_t TableBytes() const
        {
            return CheckedSize::Add(CheckedSize::Add(incidenceBytes, reverseBytes), CheckedSize::Add(importedBytes, boundsBytes));
        }
        AdmissionCounts admission;
        double admissionSeconds = 0, incidenceSeconds = 0;
        uint64_t fillNodeVisits = 0, peerScratchBytes = 0;
        DyadicTree::TreeQueryCounters treeQueries;
        Setup::ExchangeCounters headers;
    };

    inline uint64_t RealBits(real value)
    {
        uint64_t result;
        std::memcpy(&result, &value, sizeof(result));
        return result;
    }

    /// The coupling controller builds a complete FG volume index once per
    /// geometry epoch. Leaf CSR entries are handles, never payloads. Handles
    /// below Owned().size() borrow the native FG. The suffix imports one
    /// record per remote source row, irrespective of the number of hits.
    /// All slots, including empty owners, jointly submit each bounded round.
    template <int dim>
    class SpatialOverlay
    {
        using TreeType = DyadicTree::DistributedDyadicTree<dim>;
        using Location = DyadicTree::LeafLocation<dim>;
        using Box = DyadicTree::LatticeBox<dim>;
        using QueryBox = ElementsGeometry::QueryBox;
        struct Import
        {
            MaterialCell cell;
            int rank;
            index source, native;
        };
        struct State
        {
            TreeType tree;
            Cartesian::CartesianRoot<dim> root;
            uint64_t revision;
            MaterialRows owned;
            std::vector<real> padding;
            std::vector<ElementsGeometry::RigidPose> poses;
            std::vector<FittedSymmetry> symmetry;
            /// A nonzero seam tolerance is a geometric convention for the
            /// closed half-domain. Cell coordinates used for actual donors
            /// and numerical fields are always the original P1 coordinates.
            std::vector<real> plane;
            bool Snap(MaterialCell &cell) const
            {
                const auto &seam = symmetry[cell.body];
                if (!seam.Enabled() || !seam.tolerance)
                    return false;
                const unsigned axis = unsigned(seam.side / 2);
                bool changed = false;
                const int n = Elem::Element{cell.type}.GetNumNodes();
                for (int i = 0; i < n; ++i)
                {
                    auto &x = cell.coordinates[3 * i + axis];
                    if (x != plane[cell.body] && std::abs(x - plane[cell.body]) <= seam.tolerance)
                    {
                        x = plane[cell.body];
                        changed = true;
                    }
                }
                return changed;
            }
            ElementsGeometry::P1VolumePreparationSettings geometrySettings;
            std::vector<Import> imports;
            Runtime::Array<index> leafSupport;
            std::vector<QueryBox> bounds;
            std::vector<std::pair<index, index>> reverse;
            std::vector<Location> remoteLeaves;
            std::optional<Runtime::RowTransferPlan> geometryRoute;
            OverlayCounters counters;
            uint64_t tableLimit = 0;
            void CheckTables() const
            {
                const auto bytes = counters.TableBytes();
                DNDS_check_throw_info(!tableLimit || bytes <= tableLimit,
                                      "retained FG overlay tables exceed maximumOverlayBytesPerRank");
            }
            State(TreeType t, Cartesian::CartesianRoot<dim> r, uint64_t v)
                : tree(std::move(t)), root(r), revision(v) {}
            MaterialCell Cell(size_t handle) const
            {
                return handle < owned.size() ? owned[handle] : imports.at(handle - owned.size()).cell;
            }
        };
        std::shared_ptr<const State> _state;
        explicit SpatialOverlay(std::shared_ptr<const State> state) : _state(std::move(state)) {}

        /// A world AABB can straddle the symmetry plane solely because
        /// of rotation. Admit the original half using the actual vertices.
        /// A first-order map is a convex combination of its vertices.
        static QueryBox Bounds(const State &s, const RootGeometry<dim> &world, const MaterialCell &cell, bool validate, bool certified = false, OptionalRef<AdmissionCounts> counts = {})
        {
            const auto b = cell.body;
            const auto &pose = s.poses[b];
            auto extent = [&](const auto &row)
            {
                return pose.IsIdentity() ? row.Geometry().Bounds() : ElementsGeometry::PosedGeometryView(row.Geometry(), pose).Bounds();
            };
            auto box = extent(cell);
            const auto &seam = s.symmetry[b];
            if (!seam.Enabled())
                return box;
            const int axis = seam.side / 2;
            const auto inside = [&](const QueryBox &q)
            {
                return seam.side & 1 ? q.upper[axis] <= 1 : q.lower[axis] >= 0;
            };
            const auto check = [&](const MaterialCell &row, const QueryBox &q)
            {
                if (!validate || inside(world.NormalizedBounds(q)))
                    return;
                const auto xyz = row.Geometry().Coordinates();
                for (index i = 0; i < xyz.cols(); ++i)
                    DNDS_check_throw_info(inside(world.NormalizedPoint(pose.Apply(
                                                                           ElementsGeometry::GeometryPoint::FromCoordinates(xyz.col(i))))
                                                     .Bounds()),
                                          "FG crosses the declared symmetry plane");
            };
            if (seam.tolerance)
            {
                auto logical = cell;
                if (s.Snap(logical))
                {
                    if (counts)
                    {
                        if (certified)
                            ++counts->snappedReused;
                        else
                            ++counts->snapped;
                    }
                    if (validate && !certified)
                        DNDS_check_throw_info(ElementsGeometry::ValidateP1Geometry(logical.Geometry(), s.geometrySettings) ==
                                                  ElementsGeometry::QueryStatus::Inside,
                                              "fitted symmetry tolerance collapses or invalidates a P1 cell");
                    const auto projected = extent(logical);
                    check(logical, projected);
                    box.lower = box.lower.cwiseMin(projected.lower);
                    box.upper = box.upper.cwiseMax(projected.upper);
                    return box;
                }
            }
            check(cell, box);
            return box;
        }

        static Box Envelope(const State &s, const RootGeometry<dim> &world, const QueryBox &bounds, uint32_t body)
        {
            auto query = world.NormalizedBounds(world.Expand(bounds, s.padding[body]));
            const auto &seam = s.symmetry[body];
            if (seam.Enabled())
            {
                const int axis = seam.side / 2;
                if (seam.side & 1)
                    query.upper[axis] = std::min(real(1), query.upper[axis]);
                else
                    query.lower[axis] = std::max(real(0), query.lower[axis]);
            }
            return *world.NormalizedLatticeEnclosure(query, true);
        }

        /// Synchronous rank discovery on immutable directory data. Scratch
        /// holds at most max(65536,P) peer IDs, independent of the FG count.
        /// The controller consumes rows in source order in both passes.
        struct PeerBlock
        {
            std::vector<int> ranks;
            std::vector<size_t> lengths;
            size_t first = 0, stride = 0;

            size_t End() const { return first + lengths.size(); }
            size_t Offset(size_t row) const { return (row - first) * stride; }
            size_t Count(size_t row) const { return lengths[row - first]; }

            DNDS_LOCAL_OPERATOR void Fill(State &s, const std::vector<Box> &boxes, size_t start)
            {
                const auto &tree = s.tree;
                stride = size_t(tree.Size() - 1);
                first = start;
                const size_t n = std::min({s.owned.size() - start, size_t(16384), std::max(size_t(1), 65536 / stride)});
                lengths.resize(n);
                ranks.resize(n * stride);
                const int parts = int(std::min<size_t>(OMP::DistributedThreads(), 1 + n / 256));
                std::vector<uint64_t> visits(static_cast<size_t>(parts));
                OMP::ForSetupRowsWithThreads(0, parts, parts, [&](index part)
                                             {
                    DyadicTree::TreePredicateQueryCounters work;
                    for (size_t i=n*part/parts;i<n*(part+1)/parts;++i)
                    {
                        size_t count=0;
                        tree.VisitIntersectingRanks(boxes[first+i], [](const auto &){ return true; }, [&](int peer)
                        {
                            if (peer==tree.Rank()) return;
                            DNDS_check_throw_info(count<stride,"duplicate FG export rank");
                            ranks[i*stride+count++]=peer;
                        }, &work);
                        lengths[i]=count;
                    }
                    visits[part]=work.tree.routeNodeVisits; });
                auto &c = s.counters;
                for (auto value : visits)
                    c.treeQueries.routeNodeVisits += value;
                c.treeQueries.servedQueries += n;
                c.peerScratchBytes = std::max<uint64_t>(c.peerScratchBytes, ranks.capacity() * sizeof(int) + lengths.capacity() * sizeof(size_t) + visits.capacity() * sizeof(uint64_t));
            }
        };

        DNDS_LOCAL_OPERATOR static void CountExports(State &s, const std::vector<Box> &boxes,
                                                     std::vector<uint64_t> &counts)
        {
            counts.assign(size_t(s.tree.Size()), 0);
            if (s.tree.Size() == 1)
                return;
            PeerBlock block;
            while (block.End() < s.owned.size())
            {
                block.Fill(s, boxes, block.End());
                for (size_t row = block.first; row < block.End(); ++row)
                    for (size_t k = 0; k < block.Count(row); ++k)
                        ++counts[size_t(block.ranks[block.Offset(row) + k])];
            }
        }

        /// One count per coupling rank. Sizing both directions before their
        /// allocations avoids vector capacity doubling on the first import.
        static uint64_t IncomingCount(const TreeType &tree, std::vector<uint64_t> &counts)
        {
            if (tree.Size() > 1)
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{counts.data(), counts.size()}, tree.Context()->Communicator());
            return counts[size_t(tree.Rank())];
        }

        static void ImportRows(State &s, std::vector<Box> &boxes, size_t capacity)
        {
            constexpr size_t width = MaterialPayload::Width + 7;
            using Record = std::array<uint64_t, width>;
            using Packet = std::pair<int, Record>;
            const auto &tree = s.tree;
            const auto context = tree.Context();
            const RootGeometry<dim> root(s.root, tree.Topology().Height());
            size_t next = 0, cursor = 0, end = 0;
            PeerBlock block;
            Record record{};
            Setup::RoundCounters rounds;
            // The SFC traversal emits each intersected rank exactly once.
            // Keep one source and its peers across a chunk boundary.
            Setup::SendRows<width>(context, capacity * sizeof(Record), [&]() -> std::optional<Packet>
                                   {
                while (cursor == end)
                {
                    if (tree.Size()==1 || next == s.owned.size()) return {};
                    if (next==block.End()) block.Fill(s,boxes,next);
                    const size_t row = next++;
                    cursor=block.Offset(row);
                    end=cursor+block.Count(row);
                    if (cursor==end) continue;
                    const auto cell = s.owned[row];
                    record[0] = uint64_t(tree.Rank());
                    record[1] = row;
                    record[2] = uint64_t(s.owned.NativeRow(row));
                    record[3] = cell.body;
                    record[4] = uint64_t(cell.persistentId);
                    record[5] = cell.type;
                    record[6] = cell.faces.wall | (uint64_t(cell.faces.exterior) << 8) | (uint64_t(cell.faces.symmetry) << 16);
                    const auto values = MaterialPayload::Encode(cell);
                    std::memcpy(record.data() + 7, values.data(), sizeof(values));
                }
                return Packet{block.ranks[cursor++], record}; }, [&](const auto &p)
                                   {
                DNDS_check_throw_info(p[0] < uint64_t(tree.Size()) && p[0] != uint64_t(tree.Rank()) &&
                                          p[1] <= INT64_MAX && p[2] <= INT64_MAX && p[3] < s.padding.size() &&
                                          p[4] <= INT64_MAX && p[5] > Elem::UnknownElem && p[5] < Elem::ElemType_NUM && p[6] < (1u << 24),
                                      "invalid fitted overlay source record");
                DNDS_check_throw_info(s.imports.size() < s.counters.remoteGeometryReceivedRows,
                                      "unexpected extra FG geometry row");
                auto &item = s.imports.emplace_back();
                item.rank = int(p[0]);
                item.source = index(p[1]);
                item.native = index(p[2]);
                auto &cell = item.cell;
                cell.body = uint32_t(p[3]);
                cell.persistentId = index(p[4]);
                cell.type = Elem::ElemType(p[5]);
                cell.faces = {uint8_t(p[6]), uint8_t(p[6] >> 8), uint8_t(p[6] >> 16)};
                MaterialPayload::Values values;
                std::memcpy(values.data(), p + 7, sizeof(values));
                MaterialPayload::Decode(values, cell);
                cell.Validate(dim);
                const auto box = Bounds(s, root, cell, false);
                s.bounds.push_back(box);
                boxes.push_back(Envelope(s, root, box, cell.body)); }, rounds);
            auto &c = s.counters;
            c.remoteGeometrySentRows = rounds.requests.sentRows;
            c.geometrySentBytes = c.remoteGeometrySentRows * MaterialPayload::Width * sizeof(real);
            c.geometryReceivedBytes = c.remoteGeometryReceivedRows * MaterialPayload::Width * sizeof(real);
            c.headers = rounds.requests;
            c.headers.sentBytes -= c.geometrySentBytes;
            c.headers.receivedBytes -= c.geometryReceivedBytes;
            c.headers += rounds.controls;
            c.peakPendingRows = rounds.peakRequests;
            c.peakReceivedRows = rounds.peakServed;
            c.peakQueuedBytes = rounds.peakQueuedBytes;
        }

        /// Two direct visits to the same local leaf spans. Even one enormous
        /// envelope needs no transient vector of leaf hits.
        DNDS_LOCAL_OPERATOR static void BuildIncidence(State &s, const std::vector<Box> &boxes,
                                                       std::vector<uint64_t> &reverseCounts)
        {
            auto &c = s.counters;
            DNDS_check_throw_info(s.imports.size() == c.remoteGeometryReceivedRows, "incomplete FG geometry rows");
            reverseCounts.assign(size_t(s.tree.Size()), 0);
            std::vector<size_t> lengths(size_t(s.tree.OwnedCount()));
            c.lengthScratchBytes = lengths.capacity() * sizeof(size_t);
            // Two walks, one cursor per leaf and one counter per worker.
            // Atomic reservations avoid both a per-worker tree histogram
            // and a second copy of the entire incidence relation.
            const int parts = int(std::min<size_t>(OMP::DistributedThreads(), 1 + boxes.size() / 1024));
            struct alignas(64) Work
            {
                uint64_t unique = 0, remote = 0;
                DyadicTree::TreePredicateQueryCounters count, fill;
            };
            std::vector<Work> workers(static_cast<size_t>(parts));
            OMP::ForSetupRowsWithThreads(0, parts, parts, [&](index part)
                                         {
                auto &work = workers[part];
                for (size_t h=boxes.size()*part/parts;h<boxes.size()*(part+1)/parts;++h)
                {
                    const auto first = work.count.emittedLeaves;
                    s.tree.VisitOwnedLeaves(boxes[h], [](const auto &) { return true; }, [&](index row)
                    {
#if defined(DNDS_USE_OMP)
#    pragma omp atomic update
#endif
                        ++lengths[size_t(row)];
                    }, &work.count);
                    const auto added = work.count.emittedLeaves-first;
                    work.unique += added != 0;
                    if (h >= s.owned.size())
                    {
                        DNDS_check_throw_info(added, "routed FG has no local leaf");
                        work.remote+=added;
                        const auto peer=size_t(s.imports[h - s.owned.size()].rank);
#if defined(DNDS_USE_OMP)
#    pragma omp atomic update
#endif
                        reverseCounts[peer]+=added;
                    }
                } });
            for (const auto &work : workers)
            {
                c.servedIncidences += work.count.emittedLeaves;
                c.treeQueries.localNodeVisits += work.count.tree.localNodeVisits;
                c.uniqueSupportGeometry += work.unique;
                c.remoteServedIncidences += work.remote;
            }
            c.incidenceBytes = CheckedSize::Add(CheckedSize::Multiply(lengths.size() + 1, sizeof(size_t)),
                                                CheckedSize::Multiply(CheckedSize::Cast<size_t>(c.servedIncidences), sizeof(index)));
            s.CheckTables();
            s.leafSupport = Runtime::Array<index>(Runtime::RowLayout::Ragged(lengths));
            std::fill(lengths.begin(), lengths.end(), size_t(0));
            auto write = s.leafSupport.Write();
            const auto out = write.View();
            OMP::ForSetupRowsWithThreads(0, parts, parts, [&](index part)
                                         {
                for (size_t h=boxes.size()*part/parts;h<boxes.size()*(part+1)/parts;++h)
                    s.tree.VisitOwnedLeaves(boxes[h], [](const auto &){ return true; }, [&](index row)
                    {
                        size_t slot;
#if defined(DNDS_USE_OMP)
#    pragma omp atomic capture
#endif
                        slot = lengths[size_t(row)]++;
                        out(row, slot) = index(h);
                    },&workers[part].fill); });
            for (const auto &work : workers)
                c.fillNodeVisits += work.fill.tree.localNodeVisits;
            // Restore the serial material order, including imported handles.
            OMP::ForSetupRowsWithThreads(0, index(lengths.size()), parts, [&](index leaf)
                                         {
                const auto n = lengths[size_t(leaf)];
                DNDS_check_throw_info(n == size_t(out.RowSize(leaf)), "incomplete overlay support row");
                if (parts>1 && n>1)
                    std::sort(out.Row(leaf),out.Row(leaf)+n); });
        }

        /// Local reverse queries traverse the same tree. Only remote hits
        /// require an inverse index. A key and owner are stored once per leaf.
        static void ReturnRemoteLeaves(State &s, size_t capacity)
        {
            constexpr size_t width = dim + 4;
            using Record = std::array<uint64_t, width>;
            using Packet = std::pair<int, Record>;
            const auto &tree = s.tree;
            auto leaves = s.leafSupport.Read();
            size_t leaf = 0, entry = 0;
            Setup::UniqueRowLookup lookup;
            Setup::RoundCounters rounds;
            Setup::SendRows<width>(tree.Context(), capacity * sizeof(Record), [&]() -> std::optional<Packet>
                                   {
                for (; leaf < s.leafSupport.RowCount(); ++leaf, entry = 0)
                {
                    const auto row = leaves.BorrowRow(leaf);
                    while (entry < row.size())
                    {
                        const auto handle = size_t(row[entry++]);
                        if (handle < s.owned.size()) continue;
                        const auto &remote = s.imports[handle - s.owned.size()];
                        const auto key = tree.OwnedNode(index(leaf));
                        Record record{uint64_t(tree.Rank()), leaf, uint64_t(remote.source), key.level};
                        std::copy_n(key.anchor.begin(), dim, record.begin() + 4);
                        return Packet{remote.rank, record};
                    }
                }
                return {}; }, [&](const auto &p)
                                   {
                DNDS_check_throw_info(p[0] < uint64_t(tree.Size()) && p[1] <= INT64_MAX && p[2] < s.owned.size() &&
                                          p[3] <= tree.Topology().Height(), "invalid reverse overlay record");
                DNDS_check_throw_info(s.reverse.size() < s.counters.remoteRequestedIncidences,
                                      "unexpected extra reverse overlay row");
                const auto [slot, inserted] = lookup.Add(int(p[0]), index(p[1]));
                if (inserted)
                {
                    Location hit;
                    hit.owner = int(p[0]);
                    hit.local = index(p[1]);
                    hit.key.level = uint8_t(p[3]);
                    std::copy_n(p + 4, dim, hit.key.anchor.begin());
                    tree.Topology().Validate(hit.key);
                    DNDS_check_throw_info(tree.Directory().Owner(tree.Codec().Interval(hit.key).begin) == hit.owner,
                                          "reverse leaf is on the wrong owner");
                    if (s.remoteLeaves.size() == s.remoteLeaves.capacity())
                    {
                        const auto capacity = std::min<uint64_t>(2 * s.remoteLeaves.size() + 1, s.counters.remoteRequestedIncidences);
                        s.counters.reverseBytes = CheckedSize::Add(s.reverse.capacity() * sizeof(std::pair<index, index>),
                            CheckedSize::Multiply(CheckedSize::Cast<size_t>(capacity), sizeof(Location)));
                        s.CheckTables();
                        s.remoteLeaves.reserve(capacity);
                    }
                    s.remoteLeaves.push_back(hit);
                }
                s.reverse.emplace_back(index(p[2]), index(slot)); }, rounds);
            tree.Context()->LocalStage([&]
                                       {
                std::sort(s.reverse.begin(), s.reverse.end());
                DNDS_check_throw_info(std::adjacent_find(s.reverse.begin(), s.reverse.end()) == s.reverse.end(),
                                      "duplicate remote leaf incidence");
                auto &c = s.counters;
                DNDS_check_throw_info(c.remoteRequestedIncidences == s.reverse.size(), "incomplete reverse overlay incidences");
                c.requestedIncidences = c.servedIncidences - c.remoteServedIncidences + s.reverse.size();
                c.treeQueries.exchange += rounds.requests;
                c.treeQueries.exchange += rounds.controls;
                c.peakPendingRows = std::max(c.peakPendingRows, rounds.peakRequests);
                c.peakReceivedRows = std::max(c.peakReceivedRows, rounds.peakServed);
                c.peakQueuedBytes = std::max(c.peakQueuedBytes, rounds.peakQueuedBytes);
                c.reverseBytes = s.remoteLeaves.capacity() * sizeof(Location) + s.reverse.capacity() * sizeof(std::pair<index, index>);
                s.CheckTables(); });
        }

    public:
        static SpatialOverlay Build(const TreeType &tree, const Cartesian::CartesianRoot<dim> &root,
                                    MaterialRows owned, std::vector<real> padding, uint64_t revision,
                                    std::vector<ElementsGeometry::RigidPose> poses = {},
                                    ElementsGeometry::P1VolumePreparationSettings geometrySettings = {},
                                    std::vector<FittedSymmetry> symmetry = {}, size_t capacity = 32768,
                                    uint64_t maximumOverlayBytesPerRank = 0)
        {
            return BuildMaterial(tree, root, std::move(owned), std::move(padding), revision, std::move(poses),
                                 geometrySettings, std::move(symmetry), capacity, maximumOverlayBytesPerRank, {});
        }

    private:
        friend class TreeOversetManager<dim>;

        /// Only the epoch manager can attest a complete native body. Ordinary
        /// row vectors and restarted meshes always enter without provenance.
        static SpatialOverlay BuildMaterial(const TreeType &tree, const Cartesian::CartesianRoot<dim> &root,
                                            MaterialRows owned, std::vector<real> padding, uint64_t revision,
                                            std::vector<ElementsGeometry::RigidPose> poses,
                                            ElementsGeometry::P1VolumePreparationSettings geometrySettings,
                                            std::vector<FittedSymmetry> symmetry, size_t capacity,
                                            uint64_t maximumOverlayBytesPerRank, const std::vector<uint8_t> &certified)
        {
            const auto context = tree.Context();
            Setup::ControlRecord controls;
            std::shared_ptr<State> result;
            std::vector<Box> boxes;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(capacity && capacity <= size_t(INT_MAX) && padding.size() <= UINT32_MAX,
                                      "invalid overlay round budget or body count");
                controls.Append(std::array<uint64_t, 6>{uint64_t(dim), tree.Generation(), revision, padding.size(), capacity,
                                                         maximumOverlayBytesPerRank});
                controls.Append(std::array<uint64_t, 7>{RealBits(geometrySettings.maximumRelativeJacobianDeviation),
                    RealBits(geometrySettings.faces.maximumDeviation), geometrySettings.faces.maximumLevel,
                    geometrySettings.faces.maximumTriangles, geometrySettings.maximumBoundaryTriangles,
                    geometrySettings.exclusion.maximumBoxes, geometrySettings.exclusion.maximumDepth});
                result = std::make_shared<State>(tree, root, revision);
                geometrySettings.Validate();
                result->geometrySettings = geometrySettings;
                result->owned = std::move(owned);
                result->padding = std::move(padding);
                if (poses.empty()) poses.resize(result->padding.size());
                if (symmetry.empty()) symmetry.resize(result->padding.size());
                DNDS_check_throw_info(poses.size() == result->padding.size() && symmetry.size() == poses.size(), "missing FG pose or symmetry slot");
                const RootGeometry<dim> world(root, tree.Topology().Height());
                result->plane.resize(poses.size());
                for (size_t b = 0; b < poses.size(); ++b)
                {
                    const auto &seam = symmetry[b];
                    DNDS_check_throw_info(std::isfinite(result->padding[b]) && result->padding[b] >= 0 &&
                                              (dim == 3 || poses[b].PreservesXY()), "invalid material pose or envelope");
                    DNDS_check_throw_info(seam.side >= -1 && seam.side < 2 * dim && std::isfinite(seam.tolerance) && seam.tolerance >= 0 &&
                                              (seam.Enabled() ? seam.zone > 0 : seam.zone == 0), "invalid fitted symmetry");
                    controls.Append(std::array<uint64_t, 4>{RealBits(result->padding[b]), uint64_t(seam.side + 1),
                                                            uint64_t(seam.zone), RealBits(seam.tolerance)});
                    controls.Append(poses[b].CanonicalEncoding());
                    if (seam.Enabled() && seam.tolerance)
                    {
                        // Keep the logical plane exactly representable in
                        // the material frame. Other frames require an exact
                        // seam, or a preprocessing pass on the input mesh.
                        const int axis = seam.side / 2;
                        const real value = root.origin[axis] + (seam.side & 1 ? root.side : 0);
                        result->plane[b] = value;
                        for (int j = 0; j <= dim; ++j)
                        {
                            tPoint p = tPoint::Zero();
                            if (j < dim) p[j] = 1;
                            p[axis] = value;
                            const auto q = world.NormalizedPoint(poses[b].Apply(ElementsGeometry::GeometryPoint::FromCoordinates(p))).Bounds();
                            DNDS_check_throw_info(q.lower[axis] == (seam.side & 1) && q.upper[axis] == (seam.side & 1),
                                                  "nonzero fitted seam tolerance requires a fixed material coordinate plane");
                        }
                    }
                }
                result->poses = std::move(poses);
                result->symmetry = std::move(symmetry);
                controls.Append(RealBits(root.side));
                for (int j = 0; j < dim; ++j)
                {
                    controls.Append(RealBits(root.origin[j]));
                    for (int i = 0; i < dim; ++i) controls.Append(RealBits(root.axes[i][j]));
                }
                const size_t count = result->owned.size();
                result->tableLimit = maximumOverlayBytesPerRank;
                result->counters.ownedPrimitives = count;
                result->counters.boundsBytes = CheckedSize::Multiply(count, sizeof(QueryBox));
                result->CheckTables();
                boxes.resize(count);
                result->bounds.resize(count);
                const auto start = std::chrono::steady_clock::now();
                std::vector<std::pair<uint32_t, index>> ids(count);
                const int parts = int(std::min<size_t>(OMP::DistributedThreads(), 1 + count / 2048));
                std::vector<AdmissionCounts> stats(static_cast<size_t>(parts));
                OMP::ForSetupRowsWithThreads(0, parts, parts, [&](index part)
                {
                    for (size_t row = count * part / parts; row < count * (part + 1) / parts; ++row)
                    {
                        const auto cell = result->owned[row];
                        cell.Validate(dim);
                        DNDS_check_throw_info(cell.body < result->padding.size(), "FG cell has no agreed body");
                        ids[row] = {cell.body, cell.persistentId};
                        const bool reuse = !certified.empty() && certified.at(cell.body);
                        if (reuse)
                            ++stats[part].reused;
                        else
                        {
                            const auto admission = ElementsGeometry::AdmitP1Geometry(cell.Geometry(),geometrySettings);
                            DNDS_check_throw_info(admission.status == ElementsGeometry::QueryStatus::Inside,
                                                  "overlay needs a supported nondegenerate, correctly oriented P1 geometry certificate");
                            stats[part].Record(cell.type,admission.path);
                        }
                        const auto bounds = Bounds(*result, world, cell, true, reuse, std::ref(stats[part]));
                        result->bounds[row] = bounds;
                        boxes[row] = Envelope(*result, world, bounds, cell.body);
                    }
                });
                for (const auto &part : stats)
                    result->counters.admission.Merge(part);
                std::sort(ids.begin(), ids.end());
                result->counters.admissionSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                DNDS_check_throw_info(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "duplicate owned FG identity"); });
            controls.Agree(context);
            std::vector<uint64_t> counts;
            context->LocalStage([&]
                                { CountExports(*result, boxes, counts); });
            const auto imports = IncomingCount(tree, counts);
            context->LocalStage([&]
                                {
                const auto n = CheckedSize::Cast<size_t>(imports);
                const auto all = CheckedSize::Add(result->owned.size(), n);
                DNDS_check_throw_info(all <= size_t(INT64_MAX), "FG overlay handle range exhausted");
                auto &c = result->counters;
                c.remoteGeometryReceivedRows = n;
                c.importedBytes = CheckedSize::Multiply(n, sizeof(Import));
                c.boundsBytes = CheckedSize::Multiply(all, sizeof(QueryBox));
                result->CheckTables();
                result->imports.reserve(n);
                result->bounds.reserve(all);
                boxes.reserve(all);
                c.importedBytes = result->imports.capacity() * sizeof(Import);
                c.boundsBytes = result->bounds.capacity() * sizeof(QueryBox);
                c.boxScratchBytes = boxes.capacity() * sizeof(Box);
                result->CheckTables(); });
            ImportRows(*result, boxes, capacity);
            context->LocalStage([&]
                                {
                const auto start = std::chrono::steady_clock::now();
                BuildIncidence(*result, boxes, counts);
                result->counters.incidenceSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                std::vector<Box>().swap(boxes); });
            const auto reverse = IncomingCount(tree, counts);
            std::vector<Runtime::RowRequest> requests;
            context->LocalStage([&]
                                {
                auto &c = result->counters;
                c.remoteRequestedIncidences = reverse;
                c.reverseBytes = CheckedSize::Multiply(CheckedSize::Cast<size_t>(reverse), sizeof(std::pair<index, index>));
                result->CheckTables();
                result->reverse.reserve(reverse);
                requests.reserve(result->imports.size());
                c.requestScratchBytes = requests.capacity() * sizeof(Runtime::RowRequest);
                for (size_t i = 0; i < result->imports.size(); ++i)
                {
                    const auto &r = result->imports[i];
                    requests.push_back({r.rank, r.source, index(result->owned.size() + i)});
                }
                result->counters.routeRequestRows = requests.size(); });
            result->geometryRoute.emplace(context, index(result->owned.size()), index(result->bounds.size()), requests);
            std::vector<Runtime::RowRequest>().swap(requests);
            ReturnRemoteLeaves(*result, capacity);
            return SpatialOverlay(std::move(result));
        }

    public:
        const auto &Tree() const { return _state->tree; }
        const auto &Root() const { return _state->root; }
        const auto &Owned() const { return _state->owned; }
        size_t HandleCount() const { return _state->bounds.size(); }
        MaterialCell Cell(index handle) const { return _state->Cell(size_t(handle)); }
        /// Closure predicates see one consistent image of every shared
        /// vertex. This operation never changes the source or stored payload.
        MaterialCell SupportCell(index h) const
        {
            auto cell = Cell(h);
            _state->Snap(cell);
            return cell;
        }
        MaterialFaces Faces(index h) const { return size_t(h) < Owned().size() ? Owned().Faces(size_t(h)) : _state->imports.at(size_t(h) - Owned().size()).cell.faces; }
        uint32_t Body(index h) const { return size_t(h) < Owned().size() ? Owned().Body(size_t(h)) : _state->imports.at(size_t(h) - Owned().size()).cell.body; }
        int Owner(index h) const { return size_t(h) < Owned().size() ? Tree().Rank() : _state->imports.at(size_t(h) - Owned().size()).rank; }
        index OwnerRow(index h) const { return size_t(h) < Owned().size() ? h : _state->imports.at(size_t(h) - Owned().size()).source; }
        index NativeRow(index h) const
        {
            return size_t(h) < Owned().size() ? Owned().NativeRow(size_t(h)) : _state->imports.at(size_t(h) - Owned().size()).native;
        }
        const auto &GeometrySettings() const { return _state->geometrySettings; }
        const auto &Padding() const { return _state->padding; }
        const auto &Poses() const { return _state->poses; }
        const auto &Symmetry() const { return _state->symmetry; }
        ElementsGeometry::PosedGeometryView Geometry(const MaterialCell &cell) const
        {
            return {cell.Geometry(), _state->poses.at(cell.body)};
        }
        ElementsGeometry::PosedGeometryView Geometry(MaterialCell &&) const = delete;
        auto ReadLeafSupport() const { return _state->leafSupport.Read(); }
        const auto &Bounds() const { return _state->bounds; }
        const Runtime::RowTransferPlan &SourceToGeometry() const { return *_state->geometryRoute; }
        const OverlayCounters &Counters() const { return _state->counters; }
        uint64_t Revision() const { return _state->revision; }
        std::shared_ptr<const void> Publication() const { return _state; }

        /// Revisit local hits directly. The remote suffix refers to validated
        /// leaf identities of this same tree publication.
        template <class Visit>
        void VisitOwnedHits(size_t row, const RootGeometry<dim> &world, Visit visit) const
        {
            const auto &s = *_state;
            const auto box = Envelope(s, world, s.bounds.at(row), s.owned.Body(row));
            s.tree.VisitOwnedLeaves(box, [](const auto &)
                                    { return true; }, [&](index leaf)
                                    { visit(Location{s.tree.OwnedNode(leaf), s.tree.Rank(), leaf}); });
            auto it = std::lower_bound(s.reverse.begin(), s.reverse.end(), std::make_pair(index(row), index(0)));
            for (; it != s.reverse.end() && it->first == index(row); ++it)
                visit(s.remoteLeaves[size_t(it->second)]);
        }

        template <class Visit>
        void VisitSupport(Visit visit) const
        {
            auto read = ReadLeafSupport();
            for (index leaf = 0; leaf < Tree().OwnedCount(); ++leaf)
                for (const auto handle : read.BorrowRow(size_t(leaf)))
                    visit(leaf, handle);
        }

        /// One remote transfer per unique row. Local slots are unrequested
        /// table rows and receive their values directly, without loopback.
        template <class T>
        Runtime::Array<T> Share(const Runtime::Array<T> &owned) const
        {
            auto result = Setup::Transfer(SourceToGeometry(), owned);
            Tree().Context()->LocalStage([&]
                                         {
                auto read = owned.Read();
                auto write = result.Write();
                for (size_t i = 0; i < Owned().size(); ++i)
                    std::copy_n(read.View().Row(i), owned.Layout().Width(), write.View().Row(i)); });
            return result;
        }
    };
}
