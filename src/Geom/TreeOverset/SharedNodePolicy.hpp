#pragma once

#include "SharedDistanceField.hpp"
#include "SpatialOverlay.hpp"

namespace DNDS::Geom::TreeOverset
{
    enum class ForegroundPolicy : uint8_t
    {
        Staircase,
        SharedQ1Nodes,
        SharedQ1Boundary
    };

    inline real NodeGuardRadius(real displacement, real clearance)
    {
        const real half = clearance == 0 ? 0 : Q1Arithmetic::Up(clearance / 2);
        return ElementsGeometry::NonnegativeSumUpper(displacement, half);
    }

    struct NodePolicyCounters
    {
        uint64_t guardIncidences = 0, fetchedLeaves = 0, nodeEvaluations = 0, finiteComparisons = 0;
        uint64_t soleCandidate = 0, acceptedMargin = 0, foreignWall = 0, nonfiniteGuard = 0, failedMargin = 0;
        uint64_t boundaryPermission = 0, finiteBoxReject = 0, finitePieceTests = 0;
        uint64_t uniformGapComparisons = 0;
        uint64_t sentBytes = 0, receivedBytes = 0;
        /// Maximum knot-to-target error on compared patches. Arbitrary query
        /// bounds include an additional variation term in PiecewiseQ1.
        real maximumSourceError = 0, maximumGapLipschitz = 0;
        real localSelectionSeconds = 0;
        TraceExchangeCounters exchange;
        SharedFieldCounters field;
        DyadicTree::TreeQueryCounters queries;
    };

    /// The optional all-node policy uses the same frozen BG field for own and
    /// competing scores. It certifies a complete padded AABB of each P1 cell,
    /// which contains Pad(K,mu+tau/2). Empty/unknown finite patches reject;
    /// candidate absence is decided only by complete geometric guard incidence.
    template <int dim>
    Runtime::Array<uint8_t> SelectSharedNodes(const SpatialOverlay<dim> &overlay,
                                              const SharedDistanceField<dim> &field, const std::vector<real> &displacement,
                                              real clearance, NodePolicyCounters &counters,
                                              const Runtime::Array<int64_t> *boundaryBase = nullptr)
    {
        using Field = SharedDistanceField<dim>;
        using Clock = std::chrono::steady_clock;
        const auto &tree = overlay.Tree();
        const auto context = tree.Context();
        const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
        std::vector<size_t> materialRows;
        std::vector<DyadicTree::LatticeBox<dim>> boxes;
        std::vector<real> guardRadii;
        bool reuseHits = true;
        std::vector<ElementsGeometry::QueryBox> guards;
        context->LocalStage([&]
                            {
            field.ValidateFor(tree,overlay.Root(),overlay.Revision());
            for (size_t body = 0; body < overlay.Padding().size(); ++body)
            {
                guardRadii.push_back(NodeGuardRadius(displacement.at(body),clearance));
                reuseHits &= guardRadii.back() <= overlay.Padding()[body];
            }
            for(size_t row=0;row<overlay.Owned().size();++row)
            {
                const auto &cell=overlay.Owned()[row];if(cell.role!=MaterialRole::Foreground) continue;
                materialRows.push_back(row);
                const auto &bounds=overlay.OwnedBounds()[row];
                const auto guard=world.Expand(bounds,guardRadii[cell.body]);
                if (!reuseHits) boxes.push_back(*world.LatticeEnclosure(guard,true));
                guards.push_back(world.NormalizedBounds(guard));
            } });
        Setup::AgreeControl(context, std::array<uint64_t, 3>{reuseHits, bool(boundaryBase), field.eagerExchange});
        std::optional<DyadicTree::LeafQueryResult<dim>> found;
        if (!reuseHits)
        {
            found = tree.IntersectBoxes(boxes);
            counters.queries = found->counters;
        }
        std::vector<Runtime::RowRequest> requests;
        std::vector<typename Field::Key> keys;
        std::vector<std::vector<size_t>> hits(materialRows.size());
        context->LocalStage([&]
                            {
            std::map<typename Field::Key,size_t> unique;
            const auto read=found ? found->leaves.Read() : overlay.ReadOwnedHits();
            for(size_t row=0;row<materialRows.size();++row)
            {
                for(const auto &hit:read.View()[found ? row : materialRows[row]])
                {
                    // Lattice outward rounding can add a layer. Pruning in
                    // normalized coordinates retains all closed guard contacts.
                    if(!world.Intersects(guards[row],world.NormalizedCellBounds(hit.key))) continue;
                    auto [it,inserted]=unique.emplace(hit.key,keys.size());
                    if(inserted){keys.push_back(hit.key);requests.push_back({hit.owner,hit.local,index(it->second)});}
                    hits[row].push_back(it->second);
                }
                DNDS_check_throw_info(!hits[row].empty(),"FG guard has no BG trace support");
                counters.guardIncidences+=hits[row].size();
            } });
        const Runtime::RowTransferPlan route(context, tree.OwnedCount(), index(requests.size()), requests);
        counters.fetchedLeaves = keys.size();
        std::vector<int64_t> owners;
        std::vector<uint8_t> categorical;
        if (boundaryBase)
            context->Preflight(boundaryBase->RowCount() == tree.OwnedCount(), "boundary permission row count differs from BG");
        const bool batchOwner = boundaryBase && !field.eagerExchange;
        const auto halo = Field::Fetch(route, field.owned, context, counters.sentBytes, counters.receivedBytes,
                                       &counters.exchange, batchOwner ? boundaryBase : nullptr, batchOwner ? &owners : nullptr);
        if (boundaryBase && !batchOwner)
        {
            const Runtime::PayloadPlan payload(route, boundaryBase->Layout(), Runtime::ElementSchema::Arithmetic<int64_t>());
            Runtime::Array<int64_t> returned;
            context->LocalStage([&]
                                { returned = Runtime::Array<int64_t>(payload.DestinationLayout()); });
            auto binding = payload.Bind(*boundaryBase, returned);
            auto operation = binding.Begin();
            const auto start = Clock::now();
            operation.Wait();
            counters.exchange.waitSeconds += std::chrono::duration<real>(Clock::now() - start).count();
            ++counters.exchange.transfers;
            context->LocalStage([&]
                                {
                const auto unpack = Clock::now();
                const auto read=returned.Read();owners.resize(keys.size());
                for(size_t hit=0;hit<keys.size();++hit)
                    owners[hit]=read.View()(hit,0);
                counters.exchange.unpackSeconds += std::chrono::duration<real>(Clock::now() - unpack).count();
                const MPIInfo mpi(context->Communicator());
                counters.exchange.localBytes += route.SendRows()[mpi.rank].size()*sizeof(int64_t);
                for(int peer=0;peer<mpi.size;++peer) if(peer!=mpi.rank)
                {
                    counters.sentBytes+=route.SendRows()[peer].size()*sizeof(int64_t);
                    counters.receivedBytes+=route.ReceiveRows()[peer].size()*sizeof(int64_t);
                } });
        }
        Runtime::Array<uint8_t> active;
        context->LocalStage([&]
                            {
            const auto start = Clock::now();
            if (boundaryBase)
            {
                categorical.resize(keys.size());
                for (size_t hit = 0; hit < keys.size(); ++hit)
                    for (const auto &[body, data] : halo[hit])
                        categorical[hit] = categorical[hit] || data.reserved || (data.available && !data.patch.Finite());
            }
            active=Runtime::BuildArrayRows<uint8_t>(overlay.Owned().size(),[](size_t){return size_t(1);},[](size_t,auto out){out[0]=0;},1);
            auto write=active.Write();
            // Sign of the complete Q1 gap for a queried ordered pair on one
            // finite leaf. Mixed signs retain the guard-restricted piece test.
            std::vector<std::map<std::pair<uint32_t,uint32_t>, int>> gapSigns(boundaryBase ? keys.size() : 0);
            for(size_t row=0;row<materialRows.size();++row)
            {
                const auto &cell=overlay.Owned()[materialRows[row]];
                std::set<uint32_t> competitors;
                bool wall = false, hasCompetitor = false;
                for(auto hit:hits[row]) for(const auto &[body,data]:halo[hit]) if(body!=cell.body)
                {
                    hasCompetitor |= data.available;
                    if (!boundaryBase && data.available) competitors.insert(body);
                    wall=wall||data.reserved;
                }
                if(wall){++counters.foreignWall;continue;}
                if(boundaryBase)
                {
                    bool selected=true,boundaryRejected=false;
                    for(auto hit:hits[row])
                    {
                        const auto own=halo[hit].find(cell.body);
                        DNDS_check_throw_info(own!=halo[hit].end() && own->second.available,
                            "complete boundary-policy candidate incidence missed its own FG guard");
                        if(categorical[hit] && owners[hit]!=int64_t(cell.body)) boundaryRejected=true;
                    }
                    if(boundaryRejected){++counters.boundaryPermission;continue;}
                    for(auto hit:hits[row]) if(!categorical[hit])
                    {
                        const auto &own=halo[hit].at(cell.body).patch;
                        for(const auto &[body,data]:halo[hit]) if(body!=cell.body && data.available)
                        {
                            ++counters.finiteComparisons;
                            auto [it,inserted]=gapSigns[hit].try_emplace(std::make_pair(cell.body,body),0);
                            if (inserted)
                            {
                                bool positive=true,nonpositive=true;
                                for (size_t i=0;i<own.values.size();++i)
                                {
                                    const auto gap=Q1Arithmetic::Sub(data.patch.values[i].represented,own.values[i].represented);
                                    positive &= Q1Arithmetic::Finite(gap) && gap.lower>0;
                                    nonpositive &= Q1Arithmetic::Finite(gap) && gap.upper<=0;
                                    counters.maximumSourceError=std::max({counters.maximumSourceError,own.values[i].sourceError,data.patch.values[i].sourceError});
                                }
                                it->second=positive ? 1 : nonpositive ? -1 : 0;
                            }
                            if (it->second)
                            {
                                ++counters.uniformGapComparisons;
                                selected &= it->second>0;
                            }
                            else
                            {
                                const real lower=own.GapLowerOnBox(data.patch,keys[hit],guards[row],tree.Topology().Height(),counters.finitePieceTests);
                                selected &= lower>0;
                            }
                        }
                    }
                    if(!selected) ++counters.finiteBoxReject;
                    else
                    {
                        write.View()(materialRows[row],0)=1;
                        if(!hasCompetitor) ++counters.soleCandidate;
                        else ++counters.acceptedMargin;
                    }
                    continue;
                }
                if(competitors.empty())
                {write.View()(materialRows[row],0)=1;++counters.soleCandidate;continue;}
                // A convex P1 image is within its nodal AABB. Every material
                // point is within max(side) in normalized L-infinity distance
                // of any node; adding the largest one-sided guard padding
                // bounds its full moving/clearance guard. This simple bound
                // is intentionally looser than a simplex Voronoi fill radius.
                const auto bounds = world.NormalizedBounds(overlay.OwnedBounds()[materialRows[row]]);
                real radius=0;
                for(int axis=0;axis<dim;++axis)
                {
                    const real width=Q1Arithmetic::Up(bounds.upper[axis]-bounds.lower[axis]);
                    const real padding=std::max(Q1Arithmetic::Up(bounds.lower[axis]-guards[row].lower[axis]),
                        Q1Arithmetic::Up(guards[row].upper[axis]-bounds.upper[axis]));
                    radius=std::max(radius,Q1Arithmetic::Up(width+padding));
                }
                std::vector<ElementsGeometry::QueryBox> nodes;
                const auto geometry=cell.Geometry();
                for(index node=0;node<geometry.Coordinates().cols();++node)
                    nodes.push_back(world.NormalizedPoint(overlay.Poses().at(cell.body).Apply(
                        ElementsGeometry::GeometryPoint::FromCoordinates(geometry.Coordinates().col(node)))).Bounds());
                bool finite=true,selected=true;
                for(auto competitor:competitors)
                {
                    real lipschitz=0;
                    for(auto hit:hits[row])
                    {
                        const auto own=halo[hit].find(cell.body),other=halo[hit].find(competitor);
                        if(own==halo[hit].end() || other==halo[hit].end() || !own->second.patch.Finite() || !other->second.patch.Finite())
                        {finite=false;break;}
                        lipschitz=std::max(lipschitz,own->second.patch.GapLipschitz(other->second.patch,keys[hit].level));
                        for(const auto &value:own->second.patch.values) counters.maximumSourceError=std::max(counters.maximumSourceError,value.sourceError);
                        for(const auto &value:other->second.patch.values) counters.maximumSourceError=std::max(counters.maximumSourceError,value.sourceError);
                    }
                    if(!finite) break;
                    ++counters.finiteComparisons;
                    counters.maximumGapLipschitz=std::max(counters.maximumGapLipschitz,lipschitz);
                    const real threshold=Q1Arithmetic::Up(lipschitz*radius);
                    for(const auto &node:nodes)
                    {
                        real lower=std::numeric_limits<real>::infinity();bool touched=false;
                        for(auto hit:hits[row])
                        {
                            if(!world.Intersects(node,world.NormalizedCellBounds(keys[hit]))) continue;
                            const auto own=halo[hit].at(cell.body).patch.Evaluate(keys[hit],node,tree.Topology().Height());
                            const auto other=halo[hit].at(competitor).patch.Evaluate(keys[hit],node,tree.Topology().Height());
                            DNDS_check_throw_info(own.finite && other.finite,"finite guard returned an unresolved node enclosure");
                            lower=std::min(lower,Q1Arithmetic::Sub(other.represented,own.represented).lower);
                            touched=true;++counters.nodeEvaluations;
                        }
                        DNDS_check_throw_info(touched,"complete FG node query missed every guard leaf");
                        selected=selected && lower>threshold;
                    }
                }
                if(!finite) ++counters.nonfiniteGuard;
                else if(!selected) ++counters.failedMargin;
                else {write.View()(materialRows[row],0)=1;++counters.acceptedMargin;}
            }
            counters.localSelectionSeconds += std::chrono::duration<real>(Clock::now() - start).count(); });
        return active;
    }
}
