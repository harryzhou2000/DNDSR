#pragma once

#include "ActiveAssembly.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include "Geom/Interface/DistributedDonorPointRoute.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"
#include <map>
#include <tuple>
#include <type_traits>

namespace DNDS::Geom::TreeOverset
{
    /// Domains 0..bodyCount-1 are FG; bodyCount denotes BG. A foreground
    /// receiver may use only BG, and a background receiver only active FG.
    struct VolumeQuery
    {
        index id;
        uint32_t receiverDomain;
        ElementsGeometry::GeometryPoint point;
    };
    struct VolumeLocation
    {
        bool solid = false;
        uint32_t donorDomain = UINT32_MAX;
        DonorPointMatch match;
    };
    struct VolumeQueryCounters
    {
        uint64_t queries = 0, leafCandidates = 0, servedCandidates = 0, pointTests = 0, boxRejects = 0;
        uint64_t solidQueries = 0, fluidQueries = 0, sentBytes = 0, receivedBytes = 0;
        uint64_t preparedPointGeometries = 0, mappedExclusionBoxes = 0;
        uint64_t windows = 0, maxWindowPoints = 0, maxEncodedBytes = 0;
        uint64_t encodedPoints = 0, localCandidates = 0;
        DyadicTree::TreeQueryCounters tree;
        Setup::RoundCounters traffic;
    };

    /// Time-specific active-volume location through the existing BG overlay.
    /// Complete closed-contact tree queries route exact points to leaf owners;
    /// only local requested support is tested there. No FG-FG search or BVH is
    /// constructed. Solid classification is explicit. Every other required
    /// query must obtain an active donor, or collective preparation fails.
    template <int dim>
    class VolumeDonorPlan
    {
        struct Geometry
        {
            ActiveAssembly<dim> active;
            real lambda;
            uint64_t time, layout;
            Geometry(ActiveAssembly<dim> source, real fraction, uint64_t stage, uint64_t sampling)
                : active(std::move(source)), lambda(fraction), time(stage), layout(sampling) {}
        };
        struct State
        {
            std::shared_ptr<const Geometry> geometry;
            std::vector<VolumeQuery> queries;
            std::vector<VolumeLocation> locations;
            std::vector<DistributedDonorPointRoute> routes;
            VolumeQueryCounters counters;
        };
        std::shared_ptr<const State> _state;
        explicit VolumeDonorPlan(std::shared_ptr<const State> state) : _state(std::move(state)) {}

        /// One credited host geometry round. Keep indices, canonical byte
        /// strings and real coordinates in their original typed storage.
        /// Reserve both columns before posting either, including on idle ranks.
        template <class T>
        static void TransferColumns(const Runtime::RowTransferPlan &route, Runtime::Array<index> &ids,
                                    Runtime::Array<T> &points)
        {
            const auto context = route.Context();
            Runtime::Array<index> incomingIds;
            Runtime::Array<T> incomingPoints;
            std::vector<Runtime::TransferBinding> bindings;
            if constexpr (std::is_same_v<T, uint8_t>)
            {
                // Request points have different exact lengths. Infer the CSR
                // shape before launching the two independent payloads.
                const Runtime::PayloadPlan headers(route, ids.Layout(), Runtime::ElementSchema::For<index>());
                const Runtime::PayloadPlan bytes(route, points.Layout(), Runtime::ElementSchema::For<uint8_t>());
                context->LocalStage([&]
                                    {
                    incomingIds = Runtime::Array<index>(headers.DestinationLayout());
                    incomingPoints = Runtime::Array<T>(bytes.DestinationLayout());
                    bindings.reserve(2); });
                bindings.push_back(headers.Bind(ids, incomingIds));
                bindings.push_back(bytes.Bind(points, incomingPoints));
            }
            else
            {
                static_assert(std::is_same_v<T, real>);
                // Reply widths are fixed, so both bindings can be compiled
                // together without a row-length exchange.
                Runtime::FixedBindingBatch::Requests requests;
                context->LocalStage([&]
                                    {
                    incomingIds = Runtime::Array<index>(ids.Layout().WithRowCount(route.DestinationRows()));
                    incomingPoints = Runtime::Array<T>(points.Layout().WithRowCount(route.DestinationRows()));
                    auto &slot = requests.emplace_back();
                    slot.emplace_back(route, ids, incomingIds);
                    slot.emplace_back(route, points, incomingPoints); });
                auto prepared = Runtime::FixedBindingBatch::Prepare(MPIInfo(context->Communicator()), requests);
                bindings = std::move(prepared.front());
            }
            auto posted = Runtime::TransferGroup(context, std::move(bindings)).Begin();
            for (auto &operation : posted)
                operation.Wait();
            ids = std::move(incomingIds);
            points = std::move(incomingPoints);
        }

        struct Window
        {
            size_t first = 0, largest = 0, payload = 0;
            std::vector<DyadicTree::LatticeBox<dim>> boxes;
            std::vector<std::string> encoded;

            /// Staging obeys both a point count and the request byte
            /// budget. Each required canonical point is represented once
            /// in the current window, independent of candidate multiplicity.
            DNDS_LOCAL_OPERATOR void Pack(const RootGeometry<dim> &root, const std::vector<VolumeQuery> &sites,
                                          size_t pointByteLimit, size_t requestBytes)
            {
                constexpr size_t maxPoints = 32768;
                constexpr size_t header = 3 * sizeof(index);
                size_t remaining = requestBytes;
                for (size_t i = first; i < sites.size() && encoded.size() < maxPoints; ++i)
                {
                    const auto &point = sites[i].point;
                    if (remaining < header)
                    {
                        DNDS_check_throw_info(!encoded.empty(), "volume request budget does not cover a point header");
                        break;
                    }
                    auto bytes = point.CanonicalByteBound();
                    std::string text;
                    if (bytes > pointByteLimit || bytes > remaining - header)
                    {
                        text = point.CanonicalEncoding();
                        bytes = text.size();
                        DNDS_check_throw_info(bytes && bytes <= pointByteLimit && bytes <= requestBytes - header,
                                              "exact volume query exceeds point or request byte budget");
                        if (bytes > remaining - header)
                            break;
                    }
                    const auto box = root.LatticeEnclosure(point.Bounds());
                    DNDS_check_throw_info(box, "required volume query lies outside the background root");
                    remaining -= header + bytes;
                    largest = std::max(largest, bytes);
                    boxes.push_back(*box);
                    encoded.push_back(std::move(text));
                }
            }
        };

        static void Accumulate(DyadicTree::TreeQueryCounters &sum, const DyadicTree::TreeQueryCounters &part)
        {
            sum.routeNodeVisits += part.routeNodeVisits;
            sum.localNodeVisits += part.localNodeVisits;
            sum.servedQueries += part.servedQueries;
            sum.exchange += part.exchange;
            sum.probes += part.probes;
            sum.remoteProbes += part.remoteProbes;
            sum.peakPending = std::max(sum.peakPending, part.peakPending);
            sum.peakReceived = std::max(sum.peakReceived, part.peakReceived);
            sum.contactSeconds += part.contactSeconds;
        }

        /// Every coupling rank serves this window, including ranks with
        /// no outgoing sites. All transfer submission stays on the controller.
        static void LocateWindow(State &result, Window &window, size_t largest,
                                 const RootGeometry<dim> &root, const std::vector<ElementsGeometry::RigidPose> &poses,
                                 size_t pointByteLimit, size_t requestBytes, size_t replyBytes)
        {
            const auto &active = result.geometry->active;
            const auto &epoch = active.AssemblyEpoch();
            const auto &assembly = epoch.Masks();
            const auto &overlay = assembly.Overlay();
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const auto bodies = epoch.Foreground().size();
            auto &encoded = window.encoded;
            const auto leaves = tree.IntersectBoxes(window.boxes);
            Accumulate(result.counters.tree, leaves.counters);
            struct Request
            {
                index query, leaf;
            };
            using Packet = std::pair<int, Request>;
            constexpr size_t responseBytes = 6 * sizeof(index) + 4 * sizeof(real);
            const size_t capacity = std::min(requestBytes / (3 * sizeof(index) + largest), replyBytes / responseBytes);
            context->LocalStage([&]
                                {
                tree.ValidateFor(leaves);
                DNDS_check_throw_info(capacity,"one exact donor request or response exceeds the byte budget"); });
            const auto candidates = leaves.leaves.Read();
            // Closed contacts can include local and remote leaves for the
            // same query. Keep all candidates. Only format a point when at
            // least one remote consumer needs it or the guard needed proof.
            context->LocalStage([&]
                                {
                const auto count = index(encoded.size());
                const int threads = int(std::min<index>(OMP::DistributedThreads(),1+count/512));
                OMP::ForSetupRowsWithThreads(0,count,threads,[&](index q)
                {
                    if (!encoded[q].empty()) return;
                    for (const auto &hit : candidates.BorrowRow(q))
                        if (hit.owner != tree.Rank())
                        {
                            encoded[q] = result.queries[window.first+size_t(q)].point.CanonicalEncoding();
                            DNDS_check_throw_info(encoded[q].size() <= window.largest, "invalid rational wire bound");
                            break;
                        }
                });
                for (const auto &text : encoded)
                {
                    window.payload += text.size();
                    result.counters.encodedPoints += !text.empty();
                }
                result.counters.maxEncodedBytes=std::max<uint64_t>(result.counters.maxEncodedBytes,window.payload); });
            size_t queryCursor = 0, candidateCursor = 0;
            // Cache the material inverse only on demand. A stage with a
            // sparse receiver set must not prepare the entire volume overlay.
            struct CachedPoint
            {
                std::optional<ElementsGeometry::QueryBox> bounds;
                std::optional<ElementsGeometry::PreparedP1Point> inverse;
            };
            struct Worker
            {
                std::map<index, CachedPoint> predicate;
                uint64_t receivedBytes = 0, pointTests = 0, boxRejects = 0, preparedPointGeometries = 0;
            };
            auto &traffic = result.counters.traffic;
            Setup::ForBatches<Packet>(context, capacity, [&]() -> std::optional<Packet>
                                      {
                if(queryCursor==encoded.size())return {};
                const auto hits=candidates.BorrowRow(queryCursor);
                DNDS_check_throw_info(hits.size()!=0,"required volume query has no candidate BG leaf");
                const auto &leaf=hits[candidateCursor++];
                const auto query=queryCursor;
                if(candidateCursor==hits.size()){++queryCursor;candidateCursor=0;}
                if(leaf.owner!=tree.Rank())result.counters.sentBytes+=3*sizeof(index)+encoded[query].size();
                else ++result.counters.localCandidates;
                ++result.counters.leafCandidates;
                return Packet{leaf.owner,{index(query),leaf.local}}; }, [&](const auto &requests, const auto &requestRoute)
                                      {
            Runtime::Array<index> metadata;
            Runtime::Array<uint8_t> points;
            context->LocalStage([&]{
                metadata=Runtime::BuildArrayRows<index>(requests.size(),[](size_t) { return size_t(3); },
                    [&](size_t row,auto out) { out[0]=index(row); out[1]=requests[row].second.leaf;
                        out[2]=result.queries[window.first+size_t(requests[row].second.query)].receiverDomain; },3);
                points=Runtime::BuildArrayRows<uint8_t>(requests.size(),
                    [&](size_t row) { return requests[row].first==tree.Rank() ? size_t(0) : encoded[size_t(requests[row].second.query)].size(); },
                    [&](size_t row,auto out) {
                        if (requests[row].first==tree.Rank()) return;
                        const auto &text=encoded[size_t(requests[row].second.query)];
                        std::copy(text.begin(),text.end(),out.begin()); }); });
            TransferColumns(requestRoute.Route(), metadata, points);
            Runtime::Array<index> replyIds;
            Runtime::Array<real> replyPoints;
            context->LocalStage([&]
                                {
                active.Validate();
                const auto fields=metadata.Read();
                const auto payload=points.Read();
                const auto membership=overlay.ReadLeafSupport();
                const auto selected=assembly.ReadSupportActive();
                const auto bgActive=assembly.ReadBackgroundActive();
                replyIds=Runtime::Array<index>(Runtime::RowLayout::Dense(metadata.RowCount(),6));
                replyPoints=Runtime::Array<real>(Runtime::RowLayout::Dense(metadata.RowCount(),4));
                auto ids=replyIds.Write();
                auto locations=replyPoints.Write();
                traffic.peakServed=std::max<uint64_t>(traffic.peakServed,metadata.RowCount());
                traffic.peakRequests=std::max<uint64_t>(traffic.peakRequests,requests.size());
                traffic.peakReplyBytes=std::max<uint64_t>(traffic.peakReplyBytes,responseBytes*metadata.RowCount());
                const index begin = requestRoute.ReceiveOffsets()[size_t(tree.Rank())];
                const index end = requestRoute.ReceiveOffsets()[size_t(tree.Rank()) + 1];
                const index count = index(metadata.RowCount());
                const int parts = int(std::min<index>({4096, OMP::DistributedThreads(), 1 + count / 256}));
                const size_t cacheLimit = 4096 / size_t(parts);
                std::vector<Worker> workers(static_cast<size_t>(parts));
                OMP::ForSetupRowsWithThreads(0, parts, parts, [&](index part)
                {
                    auto &localWork = workers[size_t(part)];
                    for (index row = count * part / parts; row < count * (part + 1) / parts; ++row)
                    {
                        const auto record=fields.BorrowRow(row);
                        const auto leaf=record[1],receiver=record[2];
                        DNDS_check_throw_info(leaf>=0 && leaf<tree.OwnedCount() && receiver>=0 && uint64_t(receiver)<=bodies,
                                              "invalid routed volume query leaf/domain");
                        const auto point = [&] {
                            if (row >= begin && row < end)
                            {
                                const auto &self = requests.at(size_t(record[0]));
                                DNDS_check_throw_info(self.first == tree.Rank(), "invalid self volume route");
                                return result.queries[window.first+size_t(self.second.query)].point;
                            }
                            const auto bytes=payload.BorrowRow(row);
                            DNDS_check_throw_info(bytes.size() && bytes.size()<=pointByteLimit,"received exact point exceeds its payload limit");
                            localWork.receivedBytes+=3*sizeof(index)+bytes.size();
                            return ElementsGeometry::GeometryPoint::FromCanonicalEncoding(
                                std::string(bytes.begin(),bytes.end()),pointByteLimit);
                        }();
                        const auto pointBounds=point.Bounds();
                        auto answer=ids.BorrowRow(row);
                        answer[0]=record[0]; answer[1]=0;
                        for (int field=2;field<6;++field) answer[field]=-1;
                        for (int axis=0;axis<4;++axis) locations.View()(row,axis)=0;
                        if (!root.NormalizedPoint(point).InBox(root.NormalizedCellBounds(tree.OwnedNode(leaf)))) continue;
                        std::optional<std::tuple<uint32_t,index,int,index>> best;
                        std::optional<ElementsGeometry::PointApproximation> approximation;
                        // A closed wall tie wins even when a closed FG
                        // inverse would also return a valid interpolation.
                        if (assembly.Regions().ContainsSolid(leaf, point, poses))
                        {
                            answer[1]=1;
                            continue;
                        }
                        if (uint64_t(receiver)==bodies)
                        {
                            for (index h:membership.BorrowRow(leaf))
                            {
                                if (!selected.View()(h,0)) continue;
                                const auto body = overlay.Body(h);
                                const bool stationary = poses[body].IsIdentity() && overlay.Poses()[body].IsIdentity();
                                if (stationary && !RootGeometry<dim>::Intersects(pointBounds, overlay.Bounds()[size_t(h)]))
                                {
                                    ++localWork.boxRejects;
                                    continue;
                                }
                                if (localWork.predicate.size() >= cacheLimit) localWork.predicate.clear();
                                const auto cell = overlay.Cell(h);
                                if (!stationary)
                                {
                                    auto &cache = localWork.predicate[h];
                                    if (!cache.bounds) cache.bounds = ElementsGeometry::PosedGeometryView(cell.Geometry(),poses[body]).Bounds();
                                    if (!RootGeometry<dim>::Intersects(pointBounds,*cache.bounds)) { ++localWork.boxRejects; continue; }
                                }
                                ++localWork.pointTests;
                                const auto materialPoint = poses[cell.body].Inverse(point);
                                // The route needs material coordinates, not shape
                                // weights. No mapped inverse is needed here.
                                if constexpr (dim == 3)
                                {
                                    if (ElementsGeometry::P1Surface::ClassifyValidatedVolume(cell.Geometry(), materialPoint) ==
                                        ElementsGeometry::QueryStatus::Outside) continue;
                                }
                                else
                                {
                                    auto &prepared = localWork.predicate[h].inverse;
                                    if (!prepared)
                                    {
                                        prepared = ElementsGeometry::PreparedP1Point::Prepare(cell.Geometry(), overlay.GeometrySettings());
                                        ++localWork.preparedPointGeometries;
                                    }
                                    const auto contained = prepared->ClassifyPoint(materialPoint);
                                    DNDS_check_throw_info(contained.status==ElementsGeometry::QueryStatus::Inside ||
                                        contained.status==ElementsGeometry::QueryStatus::Boundary || contained.status==ElementsGeometry::QueryStatus::Outside,
                                        "volume donor point is unresolved or its geometry is unsupported, inverted or degenerate");
                                    if (!contained.Contained()) continue;
                                }
                                const auto local=overlay.NativeRow(h);
                                DNDS_check_throw_info(local>=0,"active FG support lacks a native owned-cell row");
                                const auto candidate=std::make_tuple(cell.body,cell.persistentId,overlay.Owner(h),local);
                                if (!best || candidate<*best)
                                {
                                    best=candidate;
                                    approximation=materialPoint.Approximate();
                                }
                            }
                        }
                        else if (bgActive.View()(leaf,0))
                        {
                            best=std::make_tuple(uint32_t(bodies),epoch.BackgroundCells().OwnedRouteCellId(leaf),tree.Rank(),leaf);
                            approximation=point.Approximate();
                        }
                        if (best)
                        {
                            const auto [domain,id,rank,local]=*best;
                            answer[2]=domain; answer[3]=rank; answer[4]=local; answer[5]=id;
                            for (int axis=0;axis<3;++axis) locations.View()(row,axis)=approximation->value[axis];
                            locations.View()(row,3)=approximation->errorUpper;
                        }
                    }
                });
                result.counters.servedCandidates += count;
                for (const auto &localWork : workers)
                {
                    result.counters.receivedBytes += localWork.receivedBytes;
                    result.counters.pointTests += localWork.pointTests;
                    result.counters.boxRejects += localWork.boxRejects;
                    result.counters.preparedPointGeometries += localWork.preparedPointGeometries;
                }
            });
            // Reverse the exact request route: one response per candidate,
            // including explicit no-donor and solid responses. Omitted rows
            // cannot be mistaken for an exhaustive negative search.
            metadata = {};
            points = {};
            const auto back = requestRoute.Route().Reverse();
            TransferColumns(back, replyIds, replyPoints);
            context->LocalStage([&]
                                {
                const auto ids=replyIds.Read();
                const auto locations=replyPoints.Read();
                DNDS_check_throw_info(replyIds.RowCount()==requests.size() && replyPoints.RowCount()==requests.size(),"incomplete volume donor replies");
                for (int peer=0;peer<tree.Size();++peer) if (peer!=tree.Rank())
                {
                    result.counters.sentBytes+=back.SendRows()[size_t(peer)].size()*(6*sizeof(index)+4*sizeof(real));
                    result.counters.receivedBytes+=back.ReceiveRows()[size_t(peer)].size()*(6*sizeof(index)+4*sizeof(real));
                }
                // Credits compact a sorted query stream without reordering.
                // Split only between queries so one worker owns every tie.
                const int parts = int(std::min<size_t>(OMP::DistributedThreads(), 1+requests.size()/512));
                const auto split = [&](index part)
                {
                    size_t row = requests.size()*size_t(part)/size_t(parts);
                    while (row && row<requests.size() && requests[row-1].second.query == requests[row].second.query) ++row;
                    return row;
                };
                OMP::ForSetupRowsWithThreads(0,parts,parts,[&](index part)
                {
                const auto last = split(part+1);
                for (size_t row=split(part);row<last;++row)
                {
                    const auto answer=ids.BorrowRow(row);
                    DNDS_check_throw_info(answer[0]==index(row) && (answer[1]==0 || answer[1]==1),"mismatched volume query reply");
                    const size_t query=window.first+size_t(requests[row].second.query);
                    auto &output=result.locations[query];
                    if (answer[1]) output.solid=true;
                    if (answer[2]<0) continue;
                    DNDS_check_throw_info(uint64_t(answer[2])<=bodies && answer[3]>=0 && answer[3]<tree.Size() && answer[4]>=0 && answer[5]>=0,
                                          "invalid selected volume donor reply");
                    DNDS_check_throw_info((result.queries[query].receiverDomain==bodies) == (uint64_t(answer[2])<bodies),
                                          "volume search attempted a forbidden FG-FG or BG-BG donor");
                    const auto candidate=std::make_tuple(uint32_t(answer[2]),answer[5],int(answer[3]),answer[4]);
                    const auto previous=std::make_tuple(output.donorDomain,output.match.donorCellId,output.match.donorRank,output.match.donorOwnedCell);
                    if (output.donorDomain==UINT32_MAX || candidate<previous)
                    {
                        output.donorDomain=uint32_t(answer[2]);
                        output.match.queryId=result.queries[query].id;
                        output.match.donorCellId=answer[5]; output.match.donorRank=int(answer[3]); output.match.donorOwnedCell=answer[4];
                        for (int axis=0;axis<3;++axis) output.match.donorPoint[axis]=locations.View()(row,axis);
                        output.match.coordinateError=locations.View()(row,3);
                    }
                }
            });
            }); }, traffic);
        }

    public:
        static VolumeDonorPlan Prepare(ActiveAssembly<dim> active, std::vector<VolumeQuery> queries,
                                       real lambda, uint64_t timeId, uint64_t layoutId, size_t pointByteLimit = 65536, bool buildRoutes = true, size_t requestBytes = 8u << 20, size_t replyBytes = 8u << 20)
        {
            const auto &epoch = active.AssemblyEpoch();
            const auto &assembly = epoch.Masks();
            const auto &overlay = assembly.Overlay();
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const auto bodies = epoch.Foreground().size();
            Setup::AgreeControl(context, std::array<uint64_t, 9>{epoch.Id(), RealBits(lambda), timeId, layoutId, bodies, pointByteLimit, buildRoutes, requestBytes, replyBytes});
            std::shared_ptr<State> result;
            std::vector<ElementsGeometry::RigidPose> poses;
            const RootGeometry<dim> root(overlay.Root(), tree.Topology().Height());
            context->LocalStage([&]
                                {
                active.Validate();
                DNDS_check_throw_info(bodies < UINT32_MAX && pointByteLimit > 0 && requestBytes && replyBytes,
                                      "invalid donor domain or exact-point payload limit");
                poses = epoch.Motion().Poses(lambda);
                std::vector<index> ids;
                ids.reserve(queries.size());
                for (const auto &query : queries)
                {
                    DNDS_check_throw_info(query.id >= 0 && query.receiverDomain <= bodies, "invalid volume query identity/domain");
                    ids.push_back(query.id);
                }
                if (!std::is_sorted(ids.begin(), ids.end())) std::sort(ids.begin(), ids.end());
                DNDS_check_throw_info(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "duplicate volume query identity");
                result = std::make_shared<State>();
                result->geometry = std::make_shared<const Geometry>(active, lambda, timeId, layoutId);
                result->queries = std::move(queries);
                result->locations.resize(result->queries.size());
                result->counters.queries = result->queries.size(); });
            size_t first = 0;
            for (;;)
            {
                Window window;
                window.first = first;
                context->LocalStage([&]
                                    { window.Pack(root, result->queries, pointByteLimit, requestBytes); });
                // The maximum wire bound on a nonempty window is the
                // collective termination test, independent of the local size.
                const auto largest = MPI::AllreduceValue<MPI::Reduction::Max>(uint64_t(window.largest), context->Communicator());
                if (!largest)
                    break;
                auto &stats = result->counters;
                ++stats.windows;
                stats.maxWindowPoints = std::max<uint64_t>(stats.maxWindowPoints, window.encoded.size());
                LocateWindow(*result, window, largest, root, poses, pointByteLimit, requestBytes, replyBytes);
                first += window.encoded.size();
            }
            context->LocalStage([&]
                                {
                const auto count = index(result->locations.size());
                const int threads = int(std::min<index>(OMP::DistributedThreads(),1+count/512));
                OMP::ForSetupRowsWithThreads(0,count,threads,[&](index i)
                {
                    auto &location = result->locations[size_t(i)];
                    if (location.solid)
                    {
                        location.donorDomain=UINT32_MAX; location.match={};
                    }
                    else
                    {
                        DNDS_check_throw_info(location.donorDomain!=UINT32_MAX,"required fluid volume query has no active FG-BG donor");
                        // Receiver coordinates are numerical output only.
                        // Keep the donor's certified conversion error intact.
                        const auto &point=result->queries[size_t(i)].point;
                        auto rounded=point.Rounded();
                        // Below 2^500 even the crude norm bound 3*(2^501)^2
                        // fits. Retain the old overflow guard at extreme scale.
                        if (rounded.cwiseAbs().maxCoeff() > 0x1p500)
                            rounded=point.Approximate().value;
                        location.match.receiverPoint=rounded;
                    }
                });
                for (const auto &location : result->locations) result->counters.solidQueries+=location.solid;
                result->counters.fluidQueries=result->locations.size()-result->counters.solidQueries; });
            // A multi-domain consumer may need its own rank translation and one
            // return channel per directed connection.
            if (buildRoutes)
            {
                std::vector<DistributedDonorPointRoute::Input> inputs;
                context->LocalStage([&]
                                    {
                    inputs.reserve(bodies + 1);
                    const auto retained = result->geometry;
                    for (size_t domain = 0; domain <= bodies; ++domain)
                    {
                        std::optional<EntitySpace> donorCells;
                        if (domain == bodies)
                            donorCells = epoch.BackgroundCells().Cells();
                        else if (epoch.Snapshots()[domain])
                            donorCells = epoch.Snapshots()[domain]->cellSpace;
                        inputs.push_back({std::move(donorCells), {}, retained, [retained]
                            { retained->active.Validate(); }, [epoch, domain, bodies](index row)
                            { return domain == bodies ? epoch.BackgroundCells().OwnedRouteCellId(row)
                                                      : epoch.Snapshots()[domain]->cells.at(size_t(row)).persistentId; },
                            {domain, epoch.Id(), timeId, layoutId}, false});
                    }
                    for (const auto &location : result->locations)
                        if (!location.solid)
                            inputs.at(location.donorDomain).matches.push_back(location.match); });
                result->routes = DistributedDonorPointRoute::PrepareBatch(context, std::move(inputs));
            }
            return VolumeDonorPlan(std::move(result));
        }
        void Validate() const { _state->geometry->active.Validate(); }
        void ValidateFor(const ActiveAssembly<dim> &active, real lambda, uint64_t timeId, uint64_t layoutId) const
        {
            Validate();
            DNDS_check_throw_info(_state->geometry->active.Publication() == active.Publication() &&
                                      RealBits(_state->geometry->lambda) == RealBits(lambda) && _state->geometry->time == timeId && _state->geometry->layout == layoutId,
                                  "volume donor plan belongs to another active assembly, time or layout");
        }
        const auto &Queries() const { return _state->queries; }
        const auto &Locations() const { return _state->locations; }
        const auto &Routes() const { return _state->routes; }
        const auto &Counters() const { return _state->counters; }
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
