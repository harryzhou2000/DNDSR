#include "WallSearch.hpp"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include "Geom/Spatial/BoundingBoxTree.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include "DNDS/Core/OMP.hpp"
#include <cfenv>
#include <cstring>
#include <numeric>
#include <tuple>

namespace DNDS::Geom
{
    void NodalWallHit::AddError(real extra)
    {
        DNDS_check_throw_info(std::isfinite(extra) && extra >= 0 &&
                                  (absoluteError == unavailable || (std::isfinite(absoluteError) && absoluteError >= 0)),
                              "invalid wall distance uncertainty");
        if (absoluteError != unavailable)
            absoluteError = ElementsGeometry::NonnegativeSumUpper(absoluteError, extra);
    }

    namespace WallSearchDetail
    {
        namespace
        {
            namespace Q = ElementsGeometry;
            constexpr size_t nodeWords = 13, patchWords = 11;
            constexpr real infinity = std::numeric_limits<real>::infinity();
            using Words = std::vector<uint64_t>;
            using Request = std::pair<int, std::array<uint64_t, 1>>;

            uint64_t Bits(real x)
            {
                uint64_t result;
                static_assert(sizeof(result) == sizeof(x));
                std::memcpy(&result, &x, sizeof(x));
                return result;
            }
            real Value(uint64_t x)
            {
                real result;
                std::memcpy(&result, &x, sizeof(x));
                return result;
            }
            real Down(real x) { return x > 0 ? std::nextafter(x, real(0)) : 0; }
            real Up(real x) { return std::nextafter(x, infinity); }

            // One directed step for each rounded operation. Never prune equality.
            real Lower(const SpatialBox &box, const tPoint &point)
            {
                real sum = 0;
                for (int i = 0; i < 3; ++i)
                {
                    const real d = Down(std::max(box.lower[i] - point[i], point[i] - box.upper[i]));
                    sum = Down(sum + Down(d * d));
                }
                return sum;
            }
            real Upper(const tPoint &a, const tPoint &b)
            {
                real sum = 0;
                for (int i = 0; i < 3; ++i)
                {
                    const auto d = Up(std::abs(a[i] - b[i]));
                    sum = Up(sum + Up(d * d));
                }
                return sum;
            }

            struct Node
            {
                SpatialBox box;
                tPoint witness;
                index first = -1, second = -1, item = -1;
                bool Leaf() const { return item >= 0; }
            };
            // Packed binary tree used for both the wall primitives and the
            // rank-local query groups. Node ordinals live only for this call.
            class Tree
            {
                std::vector<Node> _nodes;
                index Build(const std::vector<Node> &leaves, std::vector<index> &order, size_t begin, size_t end)
                {
                    const index id = index(_nodes.size());
                    auto &node = _nodes.emplace_back();
                    if (end - begin == 1)
                    {
                        node = leaves[order[begin]];
                        return id;
                    }
                    for (size_t i = begin; i < end; ++i)
                        node.box.Add(leaves[order[i]].box);
                    Eigen::Index axis = 0;
                    (node.box.upper - node.box.lower).maxCoeff(&axis);
                    const auto middle = begin + (end - begin) / 2;
                    std::nth_element(order.begin() + begin, order.begin() + middle, order.begin() + end, [&](index a, index b)
                                     {
                        const real x=leaves[a].witness[axis],y=leaves[b].witness[axis];
                        return x==y ? a<b : x<y; });
                    node.first = Build(leaves, order, begin, middle);
                    node.second = Build(leaves, order, middle, end);
                    node.witness = _nodes[node.first].witness;
                    return id;
                }

            public:
                Tree() = default;
                explicit Tree(const std::vector<Node> &leaves)
                {
                    if (leaves.empty())
                        return;
                    DNDS_check_throw_info(leaves.size() <= size_t(INT64_MAX / 2), "wall BVH index overflow");
                    _nodes.reserve(leaves.size() * 2 - 1);
                    std::vector<index> order(leaves.size());
                    std::iota(order.begin(), order.end(), index(0));
                    Build(leaves, order, 0, order.size());
                }
                size_t Size() const { return _nodes.size(); }
                const Node &operator[](index i) const { return _nodes.at(size_t(i)); }

                template <class Visit>
                void Nearest(index id, const tPoint &x, real &bound, Visit &visit) const
                {
                    const auto &node = _nodes[id];
                    if (Lower(node.box, x) > bound)
                        return;
                    if (node.Leaf())
                    {
                        visit(node.item, bound);
                        return;
                    }
                    auto a = node.first, b = node.second;
                    if (_nodes[a].box.SquaredDistance(x) > _nodes[b].box.SquaredDistance(x))
                        std::swap(a, b);
                    Nearest(a, x, bound, visit);
                    Nearest(b, x, bound, visit);
                }
                bool Intersects(const SpatialBox &box, index id = 0) const
                {
                    if (_nodes.empty())
                        return false;
                    const auto &node = _nodes[id];
                    return node.box.Intersects(box) && (node.Leaf() || Intersects(box, node.first) || Intersects(box, node.second));
                }
                void Emit(index id, int remaining, Words &out) const
                {
                    const auto &node = (*this)[id];
                    out.insert(out.end(), {uint64_t(id), uint64_t(node.first + 1), uint64_t(node.second + 1), uint64_t(node.item + 1)});
                    for (const tPoint *v : {&node.box.lower, &node.box.upper, &node.witness})
                        for (int i = 0; i < 3; ++i)
                            out.push_back(Bits((*v)[i]));
                    if (!node.Leaf() && remaining > 0)
                    {
                        Emit(node.first, remaining - 1, out);
                        Emit(node.second, remaining - 1, out);
                    }
                }
            };

            Node Decode(const uint64_t *p)
            {
                Node node;
                node.first = index(p[1]) - 1;
                node.second = index(p[2]) - 1;
                node.item = index(p[3]) - 1;
                for (int i = 0; i < 3; ++i)
                {
                    node.box.lower[i] = Value(p[4 + i]);
                    node.box.upper[i] = Value(p[7 + i]);
                    node.witness[i] = Value(p[10 + i]);
                }
                return node;
            }
            Tree PatchTree(const std::vector<WallPatch> &patches, int vertices)
            {
                std::vector<Node> leaves(patches.size());
                for (size_t i = 0; i < patches.size(); ++i)
                {
                    const auto &patch = patches[i];
                    DNDS_check_throw_info(patch.source >= 0 && patch.piece >= 0 && patch.xyz.allFinite(), "invalid wall patch identity or coordinate");
                    auto &leaf = leaves[i];
                    leaf.item = index(i);
                    leaf.witness = patch.xyz.col(0);
                    for (int j = 0; j < vertices; ++j)
                        leaf.box.Add(tPoint(patch.xyz.col(j)));
                }
                return Tree(leaves);
            }
            // Each prefix contains only boxes, one actual wall vertex per
            // record, and source-local handles. Never replicate the leaf geometry.
            struct Directory
            {
                Words words;
                std::vector<int> starts;
            };
            Directory Prefix(const Context &context, const Tree &owned, const WallSearchOptions &options)
            {
                const MPIInfo mpi(context->Communicator());
                Words local;
                std::vector<int> counts;
                Directory prefix;
                context->LocalStage([&]
                                    {
                    if(owned.Size())owned.Emit(0,options.prefixDepth,local);
                    DNDS_check_throw_info(local.size()<=size_t(INT_MAX) && local.size()<=size_t(options.prefixBytes)/8,
                                          "wall BVH local prefix exceeds budget");
                    counts.resize(mpi.size);
                    prefix.starts.resize(mpi.size+1); });
                const int count = int(local.size());
                MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi.comm);
                context->LocalStage([&]
                                    {
                    for(int i=0;i<mpi.size;++i)
                    {
                        DNDS_check_throw_info(counts[i]<=INT_MAX-prefix.starts[i],"gathered wall prefix count overflow");
                        prefix.starts[i+1]=prefix.starts[i]+counts[i];
                    }
                    DNDS_check_throw_info(prefix.starts.back()<=options.prefixBytes/8,"gathered wall prefix exceeds budget");
                    prefix.words.resize(prefix.starts.back()); });
                MPI_Allgatherv(local.data(), count, MPI_UINT64_T, prefix.words.data(), counts.data(), prefix.starts.data(), MPI_UINT64_T, mpi.comm);
                return prefix;
            }

            Tree Witnesses(const Directory &prefix)
            {
                // A nearest available vertex suffices for an upper bound. A
                // BVH over the prefix witnesses avoids a points x ranks scan.
                std::vector<Node> samples;
                for (size_t i = 0; i < prefix.words.size(); i += nodeWords)
                {
                    const auto witness = Decode(prefix.words.data() + i).witness;
                    auto &s = samples.emplace_back();
                    s.item = index(samples.size() - 1);
                    s.witness = witness;
                    s.box.Add(witness);
                }
                return Tree(samples);
            }

            Tree QuerySupport(const Directory &prefix, const Tree &witnesses, const std::vector<tPoint> &points)
            {
                std::vector<Node> boxes(points.size());
                OMP::ForSetupRows(0, index(points.size()), [&](index i)
                                  {
                    const auto &point = points[i];
                    real bound = infinity;
                    auto visit = [&](index id, real &b)
                    { b = std::min(b, Upper(Decode(prefix.words.data() + size_t(id) * nodeWords).witness, point)); };
                    witnesses.Nearest(0, point, bound, visit);
                    const real radius = Up(std::sqrt(bound));
                    auto &box = boxes[i];
                    box.item = index(i);
                    box.witness = point;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        box.box.lower[axis] = std::nextafter(point[axis] - radius, -infinity);
                        box.box.upper[axis] = Up(point[axis] + radius);
                    } });
                return Tree(boxes);
            }

            using Simplex = Q::PreparedBoundarySimplex;
            std::vector<Simplex> PreparePatches(const std::vector<WallPatch> &patches, int vertices)
            {
                std::vector<Simplex> result;
                result.reserve(patches.size());
                for (const auto &p : patches)
                    result.push_back(Simplex::Prepare(Q::P1GeometryView(vertices == 2 ? Elem::Line2 : Elem::Tri3,
                                                                        p.xyz.data(), vertices)));
                return result;
            }

            // Only the exact winner of each local query survives a remote
            // batch. Never break a tie with a rounded distance or arrival order.
            struct Minimum
            {
                std::optional<Q::BoundaryClosestWitness> winner;
                index source = -1, piece = -1;
                uint64_t tests = 0;

                void Add(const Tree &tree, const std::vector<WallPatch> &patches,
                         const std::vector<Simplex> &exact, const tPoint &x)
                {
                    if (!tree.Size())
                        return;
                    const auto query = Q::GeometryPoint::FromCoordinates(x);
                    real bound = winner ? winner->SquaredDistance().upper : infinity;
                    auto visit = [&](index id, real &limit)
                    {
                        ++tests;
                        auto candidate = exact[id].ClosestPoint(query);
                        limit = std::min(limit, candidate.SquaredDistance().upper);
                        const int cmp = winner ? candidate.CompareDistance(*winner) : -1;
                        const auto &p = patches[id];
                        if (cmp < 0 || (cmp == 0 && std::tie(p.source, p.piece) < std::tie(source, piece)))
                        {
                            source = p.source;
                            piece = p.piece;
                            winner = std::move(candidate);
                        }
                    };
                    tree.Nearest(0, x, bound, visit);
                }

                NodalWallHit Result(const tPoint &x) const
                {
                    DNDS_check_throw_info(winner, "no acquired geometry for wall search");
                    const auto interval = winner->Distance();
                    NodalWallHit hit;
                    hit.source = source;
                    hit.piece = piece;
                    hit.displacement = x - winner->Point().Approximate().value;
                    hit.distance = hit.displacement.norm();
                    DNDS_check_throw_info(std::isfinite(hit.distance) && std::isfinite(interval.upper),
                                          "unrepresentable certified wall minimum");
                    hit.absoluteError = Up(std::max({real(0), hit.distance - interval.lower, interval.upper - hit.distance}));
                    return hit;
                }
            };
        }

        NodalWallResult Distributed(const Context &context, const WallSelection &source,
                                    const std::vector<tPoint> &points, const WallSearchOptions &options, int concurrency,
                                    index pointBatchSize)
        {
            const MPIInfo mpi(context->Communicator());
            Setup::AgreeControl(context, std::array<uint64_t, 8>{uint64_t(source.vertices), uint64_t(options.prefixDepth),
                                                                 uint64_t(options.replyDepth), uint64_t(options.requestBytes), uint64_t(options.replyBytes), uint64_t(options.prefixBytes), uint64_t(concurrency), uint64_t(pointBatchSize)});
            context->Preflight((source.vertices == 2 || source.vertices == 3) && concurrency >= 0 && pointBatchSize >= 0 &&
                                   options.prefixDepth >= 0 && options.prefixDepth <= 20 && options.replyDepth > 0 && options.replyDepth <= 16 &&
                                   options.prefixBytes >= 0 && options.requestBytes >= 8 && options.replyBytes >= index(2 * nodeWords * 8),
                               "invalid distributed wall search controls");
            Tree owned, witnesses;
            std::vector<Simplex> ownedPatches;
            NodalWallResult result;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(std::fegetround()==FE_TONEAREST,"wall certification requires round-to-nearest");
                for(const auto &x:points) DNDS_check_throw_info(x.allFinite(),"nonfinite wall query");
                owned=PatchTree(source.patches,source.vertices);
                result.owned.resize(points.size());
                result.name=source.name; });
            const auto prefix = Prefix(context, owned, options);
            if (prefix.words.empty())
                return result;
            context->LocalStage([&]
                                {
                witnesses = Witnesses(prefix);
                ownedPatches = PreparePatches(source.patches, source.vertices); });
            auto &stats = result.counters;
            stats.prefixBytes = prefix.words.size() * sizeof(uint64_t);
            int depth = options.replyDepth;
            while (((index(2) << depth) - 2) * index(nodeWords * 8) > options.replyBytes)
                --depth;
            const int batches = concurrency == 1 ? mpi.size : std::min(mpi.size, std::max(concurrency, 1));
            Setup::RoundCounters traffic;
            const size_t chunk = pointBatchSize ? size_t(pointBatchSize) : std::max(size_t(1), points.size());
            const index localChunks = index(points.size() / chunk + (points.size() % chunk != 0));
            const index chunks = MPI::AllreduceValue<MPI::Reduction::Max>(localChunks, mpi.comm);
            // A streamed search holds at most one reply payload of remote
            // primitives. Pop frontier entries depth-first in bounded groups
            // so the pending IDs scale with the prefix and depth, even when
            // all facets survive the conservative screen.
            const size_t capacity = pointBatchSize ? size_t(options.replyBytes) / (patchWords * sizeof(uint64_t))
                                                   : std::numeric_limits<size_t>::max();
            const size_t burst = std::max(size_t(1), capacity >> depth);
            const size_t tracked = pointBatchSize ? std::min(size_t(65536), size_t(options.replyBytes) / sizeof(Request)) : 0;
            std::vector<Request> seen;
            context->LocalStage([&]
                                { seen.resize(tracked, Request{-1, {0}}); });
            for (index part = 0; part < chunks; ++part)
            {
                const size_t begin = part < localChunks ? size_t(part) * chunk : points.size();
                const size_t end = begin + std::min(chunk, points.size() - begin);
                std::vector<tPoint> partPoints;
                std::vector<Minimum> minima;
                context->LocalStage([&]
                                    {
                    partPoints.assign(points.begin() + begin, points.begin() + end);
                    minima.resize(partPoints.size()); });
                for (int batch = 0; batch < batches; ++batch)
                {
                    const bool active = mpi.rank % batches == batch && !partPoints.empty();
                    Tree queries;
                    std::vector<Request> frontier, leaves;
                    // Within a selection and preparation generation, disjoint
                    // frontier subtrees occur once. The finite trees never merge.
                    auto prune = [&](int peer, const uint64_t *p, int remaining, auto &&self) -> const uint64_t *
                    {
                        const auto id = *p;
                        const auto node = Decode(p);
                        p += nodeWords;
                        if (node.Leaf() || remaining == 0)
                        {
                            if (queries.Intersects(node.box))
                            {
                                if (node.Leaf())
                                    leaves.push_back({peer, {uint64_t(node.item)}});
                                else
                                    frontier.push_back({peer, {id}});
                            }
                        }
                        else
                        {
                            p = self(peer, p, remaining - 1, self);
                            p = self(peer, p, remaining - 1, self);
                        }
                        return p;
                    };
                    const auto evaluate = [&](const Tree &tree, const auto &patches, const auto &exact)
                    {
                        OMP::ForSetupRows(0, index(partPoints.size()), [&](index i)
                                          { minima[i].Add(tree, patches, exact, partPoints[i]); });
                    };
                    context->LocalStage([&]
                                        {
                        if (!active) return;
                        queries = QuerySupport(prefix, witnesses, partPoints);
                        evaluate(owned, source.patches, ownedPatches);
                        for (int peer = 0; peer < mpi.size; ++peer)
                            if (peer != mpi.rank && prefix.starts[peer] != prefix.starts[peer + 1])
                                prune(peer, prefix.words.data() + prefix.starts[peer], options.prefixDepth, prune); });
                    for (;;)
                    {
                        const uint64_t cached = stats.prefixBytes + (queries.Size() + owned.Size() + witnesses.Size()) * sizeof(Node) +
                                                (frontier.capacity() + leaves.capacity() + seen.capacity()) * sizeof(Request) +
                                                ownedPatches.size() * sizeof(Simplex) + minima.size() * sizeof(Minimum);
                        stats.peakCachedBytes = std::max(stats.peakCachedBytes, cached);
                        const int need = leaves.size() >= capacity ? 2 : !frontier.empty() ? 1
                                                                     : leaves.empty()      ? -1
                                                                                           : 0;
                        const int phase = MPI::AllreduceValue<MPI::Reduction::Max>(need, mpi.comm);
                        if (phase == -1)
                            break;
                        if (phase == 1)
                        {
                            // Pop the current work first. Replies append new
                            // descendants, and must not displace pending IDs.
                            std::vector<Request> current;
                            context->LocalStage([&]
                                                {
                                const auto first = frontier.end() - std::min(frontier.size(), burst);
                                current.assign(first, frontier.end());
                                frontier.erase(first, frontier.end()); });
                            size_t cursor = 0;
                            stats.requestedIds += current.size();
                            Setup::PullRows<1>(context, options.requestBytes, options.replyBytes, ((size_t(2) << depth) - 2) * nodeWords, [&]() -> std::optional<Request>
                                               {
                                    if (cursor == current.size()) return {};
                                    return current[cursor++]; }, [&](const uint64_t *p, Words &out)
                                               {
                                    const auto &node = owned[index(*p)];
                                    DNDS_check_throw_info(!node.Leaf(), "invalid BVH descent request");
                                    owned.Emit(node.first, depth - 1, out);
                                    owned.Emit(node.second, depth - 1, out); }, [&](int peer, const auto &, auto row)
                                               {
                                    const auto *next = prune(peer, row.data(), depth - 1, prune);
                                    next = prune(peer, next, depth - 1, prune);
                                    DNDS_check_throw_info(next == row.data() + row.size(), "malformed BVH reply");
                                    stats.acquiredNodes += row.size() / nodeWords; }, traffic);
                            continue;
                        }
                        const size_t count = std::min(capacity, leaves.size());
                        size_t cursor = 0;
                        std::vector<WallPatch> acquired;
                        context->LocalStage([&]
                                            { acquired.reserve(count); });
                        stats.requestedIds += count;
                        Setup::PullRows<1>(context, options.requestBytes, options.replyBytes, patchWords, [&]() -> std::optional<Request>
                                           {
                                if (cursor == count) return {};
                                return leaves[leaves.size() - 1 - cursor++]; }, [&](const uint64_t *p, Words &out)
                                           {
                                const auto &piece = source.patches.at(size_t(*p));
                                out.push_back(uint64_t(piece.source));
                                out.push_back(uint64_t(piece.piece));
                                for (int j = 0; j < 9; ++j) out.push_back(Bits(piece.xyz.data()[j])); }, [&](int peer, const auto &request, auto row)
                                           {
                                DNDS_check_throw_info(row.size() == patchWords, "malformed wall patch reply");
                                auto &patch = acquired.emplace_back();
                                patch.source = index(row[0]);
                                patch.piece = index(row[1]);
                                for (int j = 0; j < 9; ++j) patch.xyz.data()[j] = Value(row[j + 2]);
                                if (tracked)
                                {
                                    auto &last = seen[(uint64_t(peer) * 2654435761u + request[0]) % tracked];
                                    if (last.first == peer && last.second[0] == request[0]) ++stats.refetchedFacets;
                                    else if (last.first >= 0) ++stats.refetchTrackingEvictions;
                                    last = {peer, {request[0]}};
                                }
                                ++stats.acquiredFacets; }, traffic);
                        leaves.resize(leaves.size() - count);
                        context->LocalStage([&]
                                            {
                            if (acquired.empty()) return;
                            const auto remote = PatchTree(acquired, source.vertices);
                            const auto exact = PreparePatches(acquired, source.vertices);
                            stats.peakRemoteFacets = std::max(stats.peakRemoteFacets, uint64_t(acquired.size()));
                            stats.peakCachedBytes = std::max(stats.peakCachedBytes, cached + remote.Size() * sizeof(Node) +
                                                            acquired.size() * (sizeof(WallPatch) + sizeof(Simplex)));
                            evaluate(remote, acquired, exact); });
                    }
                }
                context->LocalStage([&]
                                    {
                    for (size_t i = 0; i < partPoints.size(); ++i)
                    {
                        result.owned[begin + i] = minima[i].Result(partPoints[i]);
                        stats.localTests += minima[i].tests;
                    } });
            }
            stats.rounds = traffic.rounds;
            stats.requestBytes = traffic.requests.sentBytes;
            stats.replyBytes = traffic.replies.receivedBytes;
            stats.controlBytes = traffic.controls.sentBytes + traffic.controls.countMetadataBytes + traffic.requests.countMetadataBytes;
            stats.peakOwnerBytes = traffic.peakReplyBytes;
            return result;
        }
    }
}
