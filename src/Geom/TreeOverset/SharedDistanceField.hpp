#pragma once

#include "PiecewiseQ1.hpp"
#include "RootGeometry.hpp"
#include <set>

namespace DNDS::Geom::TreeOverset
{
    struct SharedFieldCounters
    {
        uint64_t localLeaves = 0, haloLeaves = 0, nodalSlots = 0, actualNodes = 0, constrainedNodes = 0;
        uint64_t sentBytes = 0, receivedBytes = 0;
        unsigned levelRounds = 0;
        DyadicTree::TreeQueryCounters queries;
    };

    /// One frozen represented BG stack. Actual leaf corners retain their
    /// supplied binary nominal value. Other boundary knots use the coarsest
    /// incident leaf's trace; remaining knots are convex corner combinations.
    /// The 3D construction requires face+edge 2:1 (full balance also works).
    /// Storage is local leaves plus requested touching leaves and sparse body
    /// components. Collective level rounds visit actual leaves, never a raster.
    template <int dim>
    class SharedDistanceField
    {
        Cartesian::CartesianRoot<dim> _root;
        uint64_t _epoch = 0;

    public:
        using Patch = PiecewiseQ1<dim>;
        using Key = typename Patch::Key;
        using Node = typename Patch::Node;
        /// Only topology and routing survive between epochs. The source
        /// publication pins the exact tree numbering, including its partition.
        class Layout
        {
            friend class SharedDistanceField;
            DyadicTree::LeafQueryResult<dim> source;
            std::vector<Key> nodes, haloKeys;
            std::vector<std::vector<size_t>> incidence;
            std::optional<Runtime::RowTransferPlan> route;
            std::array<int, 32> levels{};
        };

    private:
        std::shared_ptr<const Layout> _layout;

    public:
        const auto &SearchLayout() const { return _layout; }
        struct Body
        {
            bool available = false, reserved = false;
            Patch patch;
        };
        using Row = std::map<uint32_t, Body>;
        static constexpr unsigned Width = 3 + 4 * Patch::NodeCount;
        std::vector<Row> owned;
        SharedFieldCounters counters;

        void ValidateFor(const DyadicTree::DistributedDyadicTree<dim> &tree,
                         const Cartesian::CartesianRoot<dim> &root, uint64_t epoch = 0) const
        {
            DNDS_check_throw_info(_layout, "missing shared trace layout");
            tree.ValidateFor(_layout->source);
            DNDS_check_throw_info(_root.origin == root.origin && _root.axes == root.axes && _root.side == root.side && _epoch == epoch,
                                  "shared BG trace belongs to a different root or epoch");
        }

        static Runtime::Array<real> Pack(const std::vector<Row> &rows)
        {
            return Runtime::BuildArrayRows<real>(rows.size(), [&](size_t row)
                                                 { return rows[row].size() * Width; }, [&](size_t row, auto output)
                                                 {
                    size_t slot=0;
                    for(const auto &[body,data]:rows[row])
                    {
                        output[slot++]=body;output[slot++]=data.available;output[slot++]=data.reserved;
                        for(const auto &v:data.patch.values)
                        {
                            output[slot++]=v.finite;output[slot++]=v.represented.lower;
                            output[slot++]=v.represented.upper;output[slot++]=v.sourceError;
                        }
                    } });
        }
        template <class View>
        static Row Unpack(const View &input)
        {
            DNDS_check_throw_info(input.size() % Width == 0, "incomplete shared BG trace payload");
            Row result;
            for (size_t base = 0; base < input.size(); base += Width)
            {
                DNDS_check_throw_info(input[base] >= 0 && input[base] <= UINT32_MAX && input[base] == std::floor(input[base]), "invalid BG trace body ID");
                auto [it, inserted] = result.emplace(uint32_t(input[base]), Body{});
                DNDS_check_throw_info(inserted, "duplicate BG trace body");
                auto &data = it->second;
                data.available = input[base + 1] != 0;
                data.reserved = input[base + 2] != 0;
                size_t slot = base + 3;
                for (auto &v : data.patch.values)
                {
                    v.finite = input[slot++] != 0;
                    v.represented.lower = input[slot++];
                    v.represented.upper = input[slot++];
                    v.sourceError = input[slot++];
                    DNDS_check_throw_info(!v.finite || (Q1Arithmetic::Finite(v.represented) && std::isfinite(v.sourceError) && v.sourceError >= 0), "invalid finite BG trace value");
                }
            }
            return result;
        }
        static std::vector<Row> Fetch(const Runtime::RowTransferPlan &route, const std::vector<Row> &source,
                                      const std::shared_ptr<Runtime::CommunicationContext> &context,
                                      uint64_t &sent, uint64_t &received)
        {
            Runtime::Array<real> packed, returned;
            context->LocalStage([&]
                                { packed = Pack(source); });
            const Runtime::PayloadPlan payload(route, packed.Layout(), Runtime::ElementSchema::Arithmetic<real>());
            context->LocalStage([&]
                                { returned = Runtime::Array<real>(payload.DestinationLayout()); });
            auto binding = payload.Bind(packed, returned);
            auto operation = binding.Begin();
            operation.Wait();
            std::vector<Row> result;
            context->LocalStage([&]
                                {
                const auto read=returned.Read();result.reserve(returned.RowCount());
                for(index row=0;row<returned.RowCount();++row) result.push_back(Unpack(read.View()[row]));
                const MPIInfo mpi(context->Communicator());
                for(int peer=0;peer<mpi.size;++peer) if(peer!=mpi.rank)
                {
                    for(auto row:route.SendRows()[peer]) sent+=source.at(size_t(row)).size()*Width*sizeof(real);
                    for(auto row:route.ReceiveRows()[peer]) received+=result.at(size_t(row)).size()*Width*sizeof(real);
                } });
            return result;
        }

    private:
        static std::shared_ptr<const Layout> BuildLayout(const DyadicTree::DistributedDyadicTree<dim> &tree,
                                                         DyadicTree::TreeQueryCounters &queries)
        {
            const auto context = tree.Context();
            DyadicTree::TreeQueryCounters balanceQueries;
            context->Preflight(tree.IsBalanced(dim == 3 ? DyadicTree::BalanceMode::FaceEdge : DyadicTree::BalanceMode::Face, &balanceQueries),
                               "shared Q1 traces require face balance in 2D and face-edge balance in 3D");
            std::shared_ptr<Layout> layout;
            context->LocalStage([&]
                                {
                layout = std::make_shared<Layout>();
                layout->nodes.reserve(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    const auto key = tree.OwnedNode(row);
                    layout->nodes.push_back(key);
                    layout->levels.at(key.level) = 1;
                } });
            const auto neighbors = tree.BoundaryLeafNeighbors(layout->nodes, DyadicTree::BalanceMode::Full);
            layout->source.sourcePublication = neighbors.sourcePublication;
            layout->source.generation = neighbors.generation;
            queries = neighbors.counters;
            queries.routeNodeVisits += balanceQueries.routeNodeVisits;
            queries.localNodeVisits += balanceQueries.localNodeVisits;
            queries.servedQueries += balanceQueries.servedQueries;
            queries.exchange += balanceQueries.exchange;
            std::vector<Runtime::RowRequest> requests;
            context->LocalStage([&]
                                {
                const MPIInfo mpi(context->Communicator());
                const auto read = neighbors.leaves.Read();
                std::map<Key, size_t> haloIndex;
                auto insert = [&](Key key, int owner, index local)
                {
                    auto [it, created] = haloIndex.try_emplace(key, layout->haloKeys.size());
                    if (created)
                    {
                        layout->haloKeys.push_back(key);
                        requests.push_back({owner, local, index(it->second)});
                    }
                    return it->second;
                };
                layout->incidence.resize(layout->nodes.size());
                for (size_t row = 0; row < layout->nodes.size(); ++row)
                {
                    auto &adjacent = layout->incidence[row];
                    adjacent.push_back(insert(layout->nodes[row], mpi.rank, index(row)));
                    for (const auto &neighbor : read.View()[index(row)])
                        adjacent.push_back(insert(neighbor.key, neighbor.owner, neighbor.local));
                } });
            layout->route.emplace(context, tree.OwnedCount(), index(requests.size()), requests);
            MPI::AllreduceInPlace<MPI::Reduction::Max>(layout->levels, context->Communicator());
            return layout;
        }

    public:
        static SharedDistanceField Build(const DyadicTree::DistributedDyadicTree<dim> &tree,
                                         const Cartesian::CartesianRoot<dim> &root, const std::vector<std::vector<BodyDistanceStack<dim>>> &stack,
                                         real sourceLipschitz = 1, uint64_t epoch = 0,
                                         std::shared_ptr<const Layout> layout = {})
        {
            const auto context = tree.Context();
            Setup::AgreeControl(context, std::array<uint64_t, 2>{epoch, bool(layout)});
            std::array<real, dim * dim + dim + 2> controls{};
            context->LocalStage([&]
                                {
                root.Validate();
                DNDS_check_throw_info(std::isfinite(sourceLipschitz) && sourceLipschitz>=0,"invalid distance-target Lipschitz bound");
                size_t slot=0;for(auto value:root.origin) controls[slot++]=value;
                for(auto axis:root.axes) for(auto value:axis) controls[slot++]=value;
                controls[slot++]=root.side;controls[slot]=sourceLipschitz; });
            auto lower = controls, upper = controls;
            MPI::AllreduceInPlace<MPI::Reduction::Min>(lower, context->Communicator());
            MPI::AllreduceInPlace<MPI::Reduction::Max>(upper, context->Communicator());
            context->Preflight(lower == upper, "shared BG trace root/error contract differs between ranks");
            SharedDistanceField result;
            result._root = root;
            result._epoch = epoch;
            if (layout)
                context->LocalStage([&]
                                    { tree.ValidateFor(layout->source); });
            else
                layout = BuildLayout(tree, result.counters.queries);
            result._layout = std::move(layout);
            const auto &nodes = result._layout->nodes;
            std::vector<Row> corners;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(std::isfinite(sourceLipschitz) && sourceLipschitz>=0 && stack.size()==size_t(tree.OwnedCount()),"invalid shared BG source contract");
                corners.resize(stack.size());result.owned.resize(stack.size());
                for(size_t row=0;row<stack.size();++row)
                {
                    for(const auto &entry:stack[row])
                    {
                        auto &data=corners[row][entry.body];data.available=entry.available;data.reserved=entry.reserved;
                        for(unsigned corner=0;corner<(1u<<dim);++corner)
                        {
                            std::array<unsigned,dim> digits;
                            for(int axis=0;axis<dim;++axis) digits[axis]=2*((corner>>axis)&1u);
                            const auto &sample=entry.samples[corner];
                            if(sample.tag==DistanceTag::Finite)
                            {
                                const real error=Q1Arithmetic::Up(std::max(sample.nominal-sample.value.lower,sample.value.upper-sample.nominal));
                                DNDS_check_throw_info(std::isfinite(sample.nominal) && Q1Arithmetic::Finite(sample.value) && error>=0,"invalid shared actual corner");
                                data.patch.values[Patch::Slot(digits)]={true,{sample.nominal,sample.nominal},error};
                            }
                        }
                    }
                } });
            const auto &haloKeys = result._layout->haloKeys;
            const auto &incidence = result._layout->incidence;
            const auto &levels = result._layout->levels;
            const auto &route = *result._layout->route;
            const auto haloCorners = Fetch(route, corners, context, result.counters.sentBytes, result.counters.receivedBytes);
            std::vector<Row> completedHalo;
            const RootGeometry<dim> world(root, tree.Topology().Height());
            for (unsigned level = 0; level < 32; ++level)
            {
                if (!levels[level])
                    continue;
                ++result.counters.levelRounds;
                context->LocalStage([&]
                                    {
                    for(size_t row=0;row<nodes.size();++row) if(nodes[row].level==level)
                    {
                        std::set<uint32_t> bodies;
                        for(auto adjacent:incidence[row]) for(const auto &[body,data]:haloCorners[adjacent]) bodies.insert(body);
                        for(auto body:bodies)
                        {
                            auto &data=result.owned[row][body];
                            if(auto it=corners[row].find(body);it!=corners[row].end())
                            {data.available=it->second.available;data.reserved=it->second.reserved;}
                            std::map<Node,Q1Value> actual;
                            for(auto adjacent:incidence[row])
                            {
                                const auto found=haloCorners[adjacent].find(body);if(found==haloCorners[adjacent].end()) continue;
                                for(unsigned corner=0;corner<(1u<<dim);++corner)
                                {
                                    std::array<unsigned,dim> digits;for(int axis=0;axis<dim;++axis) digits[axis]=2*((corner>>axis)&1u);
                                    const auto slot=Patch::Slot(digits);const auto node=Patch::Position(haloKeys[adjacent],tree.Topology().Height(),slot);
                                    const auto value=found->second.patch.values[slot];
                                    auto [it,inserted]=actual.emplace(node,value);
                                    DNDS_check_throw_info(inserted || (it->second.finite==value.finite && (!value.finite || it->second.represented.lower==value.represented.lower)),"shared actual corner has inconsistent donors/tags");
                                    if(!inserted && value.finite) it->second.sourceError=std::max(it->second.sourceError,value.sourceError);
                                }
                            }
                            for(unsigned slot=0;slot<Patch::NodeCount;++slot)
                            {
                                const auto node=Patch::Position(nodes[row],tree.Topology().Height(),slot);
                                if(auto found=actual.find(node);found!=actual.end())
                                {data.patch.values[slot]=found->second;++result.counters.actualNodes;continue;}
                                std::optional<size_t> coarse;
                                for(auto adjacent:incidence[row])
                                    if(haloKeys[adjacent].level<level && Patch::Contains(haloKeys[adjacent],tree.Topology().Height(),node) &&
                                        (!coarse || haloKeys[adjacent].level<haloKeys[*coarse].level ||
                                        (haloKeys[adjacent].level==haloKeys[*coarse].level && haloKeys[adjacent]<haloKeys[*coarse]))) coarse=adjacent;
                                Key sourceKey=nodes[row];
                                Q1Value value;
                                if(coarse)
                                {
                                    sourceKey=haloKeys[*coarse];
                                    const auto found=completedHalo[*coarse].find(body);
                                    if(found!=completedHalo[*coarse].end())
                                    {
                                        ElementsGeometry::QueryBox point;
                                        for(int axis=0;axis<dim;++axis) point.lower[axis]=point.upper[axis]=std::ldexp(real(node[axis]),-int(tree.Topology().Height())-1);
                                        value=found->second.patch.Evaluate(sourceKey,point,tree.Topology().Height());
                                    }
                                    ++result.counters.constrainedNodes;
                                }
                                else
                                {
                                    const auto digits=Patch::Digits(slot);
                                    std::vector<Q1Value> inputs;
                                    for(unsigned corner=0;corner<(1u<<dim);++corner)
                                    {
                                        std::array<unsigned,dim> ends;bool include=true;
                                        for(int axis=0;axis<dim;++axis){ends[axis]=2*((corner>>axis)&1u);include=include&&(digits[axis]==1 || digits[axis]==ends[axis]);}
                                        if(include)
                                        {
                                            const auto found=actual.find(Patch::Position(nodes[row],tree.Topology().Height(),Patch::Slot(ends)));
                                            inputs.push_back(found==actual.end() ? Q1Value{} : found->second);
                                        }
                                    }
                                    value.finite=std::all_of(inputs.begin(),inputs.end(),[](auto v){return v.finite;});
                                    if(value.finite)
                                    {
                                        const real weight=1/real(inputs.size());
                                        for(auto input:inputs)
                                        {
                                            value.represented=Q1Arithmetic::Add(value.represented,Q1Arithmetic::Mul(input.represented,{weight,weight}));
                                            value.sourceError=std::max(value.sourceError,input.sourceError);
                                        }
                                    }
                                }
                                if(value.finite)
                                {
                                    const auto box=world.CellBounds(sourceKey);real diameter=0;
                                    for(int axis=0;axis<dim;++axis) diameter=Q1Arithmetic::Up(diameter+Q1Arithmetic::Up(box.upper[axis]-box.lower[axis]));
                                    value.sourceError=Q1Arithmetic::Up(value.sourceError+Q1Arithmetic::Up(sourceLipschitz*diameter));
                                    DNDS_check_throw_info(Q1Arithmetic::Finite(value.represented) && std::isfinite(value.sourceError),"nonfinite shared trace constraint");
                                }
                                data.patch.values[slot]=value;
                            }
                        }
                    } });
                bool remaining = false;
                for (unsigned later = level + 1; later < 32; ++later)
                    remaining = remaining || levels[later];
                if (remaining)
                    completedHalo = Fetch(route, result.owned, context, result.counters.sentBytes, result.counters.receivedBytes);
            }
            result.counters.localLeaves = nodes.size();
            result.counters.haloLeaves = haloKeys.size();
            for (const auto &row : result.owned)
                result.counters.nodalSlots += row.size() * Patch::NodeCount;
            return result;
        }
    };
}
