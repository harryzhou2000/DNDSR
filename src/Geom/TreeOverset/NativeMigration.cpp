#include "NativeMigration.hpp"
#include "Geom/Transition/NativeMeshTransition.hpp"
#include "DNDS/MPI/ControlRanks.hpp"

namespace DNDS::Geom::TreeOverset
{
    namespace
    {
        struct Lane
        {
            ReorderInput input;
            std::optional<MeshTransitionHandle> handle;
            std::vector<CompanionEntry> registrations;
        };

        /// One descriptor exchange for the full body table. Translation is
        /// local, including for reversed and partially overlapping subgroups.
        std::vector<NativeMigrationResult> Membership(
            const std::shared_ptr<Runtime::CommunicationContext> &coupling,
            const std::vector<NativeMigrationInput> &inputs, int ghostLayers, bool keepRoutes = false)
        {
            const MPIInfo mpi(coupling->Communicator());
            const auto width = inputs.size();
            std::string description;
            std::vector<int> local, all;
            std::vector<NativeMigrationResult> results;
            coupling->LocalStage([&]
                                 {
                DNDS_check_throw_info(width<=INT_MAX/2 && ghostLayers>0,"invalid native migration batch");
                description=std::to_string(ghostLayers) + "/" + std::to_string(keepRoutes);
                for(const auto &request:inputs)
                    description+="/"+std::to_string(request.body);
                results.resize(width);
                local.assign(2*width,0);
                all.resize(2*width*size_t(mpi.size));
                for(size_t i=0;i<width;++i)
                {
                    const auto &source=inputs[i].source;
                    if(!source) continue;
                    auto &translated=results[i].domainToCoupling;
            const auto domain = source->getMPI();
            local[2*i]=domain.rank+1;
            local[2*i+1]=domain.size;
            translated = MPI::ControlRanks(domain.comm, domain.size, mpi.comm);
                } });
            Setup::AgreeControl(coupling, description);
            if (!width)
                return results;
            DNDS_check_throw_info(MPI::Allgather(local.data(), int(2 * width), MPI_INT, all.data(), int(2 * width), MPI_INT, mpi.comm) == MPI_SUCCESS,
                                  "native migration membership exchange failed");
            coupling->LocalStage([&]
                                 {
                for(size_t i=0;i<width;++i)
                {
                    const auto position=[&](size_t rank){return 2*(rank*width+i);};
                    int count=0;
                    for(int rank=0;rank<mpi.size;++rank)
                        count+=all[position(rank)]!=0;
                    std::vector<int> canonical(count,-1);
                    for(int rank=0;rank<mpi.size;++rank)
                    {
                        const int member=all[position(rank)]-1;
                        if(member<0) continue;
                        DNDS_check_throw_info(all[position(rank)+1]==count && member<count && canonical[member]==-1,
                                              "FG communicator has missing or inconsistent members");
                        canonical[member]=rank;
                    }
                    auto &result=results[i];
                    result.source=inputs[i].source;
                    DNDS_check_throw_info(!result.source || canonical==result.domainToCoupling,"FG communicator rank translation differs");
                    result.domainToCoupling=std::move(canonical);
                } });
            return results;
        }
    }

    std::vector<int> NativeDomainRanks(const std::shared_ptr<Runtime::CommunicationContext> &coupling,
                                       uint64_t bodyId, const std::shared_ptr<UnstructuredMesh> &source)
    {
        return Membership(coupling, {{bodyId, source, {}, {}}}, 1).front().domainToCoupling;
    }

    std::vector<NativeMigrationResult> PrepareNativeMigrations(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling, const std::vector<NativeMigrationInput> &inputs,
        const std::function<void(const char *)> &checkpoint, int ghostLayers,
        OptionalRef<std::vector<Runtime::RowTransferPlan>> cellRoutes)
    {
        DNDS_check_throw_info(coupling, "native overset migration requires a coupling context");
        auto results = Membership(coupling, inputs, ghostLayers, bool(cellRoutes));
        const MPIInfo mpi(coupling->Communicator());
        std::vector<Lane> lanes(inputs.size());
        std::vector<uint64_t> moved(inputs.size());
        coupling->LocalStage([&]
                             {
            for(size_t i=0;i<inputs.size();++i)
            {
                auto &result=results[i];
                auto &lane=lanes[i];
                const auto &source=result.source;
                const auto &targets=inputs[i].targets;
                const auto &fields=inputs[i].fields;
                if(!source)
                {
                    DNDS_check_throw_info(fields.Size()==0 && targets.empty(),"nonmember supplied native fields/targets");
                    continue;
                }
                DNDS_check_throw_info(targets.size()==size_t(source->NumCell()),"native cell target extent mismatch");
            std::vector<int> inverse(size_t(mpi.size), -1);
            for (size_t local = 0; local < result.domainToCoupling.size(); ++local)
                inverse[size_t(result.domainToCoupling[local])] = int(local);
            std::vector<MPI_int> targetDomain;
            targetDomain.reserve(targets.size());
            for (int rank : targets)
            {
                DNDS_check_throw_info(rank >= 0 && rank < mpi.size && inverse[size_t(rank)] >= 0,
                                      "partition target is outside the existing FG communicator");
                targetDomain.push_back(inverse[size_t(rank)]);
                moved[i] += rank != mpi.rank;
            }
            result.fields = fields.Fork(*source);
            lane.registrations = result.fields.Register();
            lane.input.explicitMaps.push_back({EntityKind::Cell, std::move(targetDomain)});
            // An explicit list replaces the node/boundary defaults. Keep the
            // physical periodic side for Bnd. Face and Edge follow an incident
            // cell so a vacated rank cannot keep the entire old cell closure.
            const auto state=source->CurrentNativeState();
            lane.input.follows={{EntityKind::Node,EntityKind::Cell,Adj::Node2Cell},
                                {EntityKind::Bnd,EntityKind::Cell,NativeBoundaryPlacementRelation(*state)}};
            if(state->HasEntities(EntityKind::Face))
                lane.input.follows.push_back({EntityKind::Face,EntityKind::Cell,Adj::Face2Cell});
            if(state->HasEntities(EntityKind::Edge))
                lane.input.follows.push_back({EntityKind::Edge,EntityKind::Cell,Adj::Edge2Cell});
            lane.handle.emplace(source);
            } });
        std::vector<std::optional<PreparedMeshTransition::Request>> requests;
        coupling->LocalStage([&]
                             {
            requests.resize(lanes.size());
            for(size_t i=0;i<lanes.size();++i)
            {
                auto &lane=lanes[i];
                if(lane.handle)
                    requests[i].emplace(PreparedMeshTransition::Request{*lane.handle,lane.input,lane.registrations,ghostLayers});
            } });
        auto prepared = PreparedMeshTransition::PrepareBatch(coupling, requests, checkpoint);
        std::vector<Runtime::RowTransferPlan> routes;
        if (cellRoutes)
        {
            std::vector<Runtime::RowTransferPlan::KnownRows> rows;
            coupling->LocalStage([&]
                                 {
                rows.resize(lanes.size());
                for (size_t i = 0; i < lanes.size(); ++i)
                {
                    auto &slot = rows[i];
                    slot.send.resize(mpi.size);
                    slot.receive.resize(mpi.size);
                    if (!lanes[i].handle) continue;
                    auto local = prepared.At(i).DescribeParentRows(EntityKind::Cell);
                    const auto &peers = results[i].domainToCoupling;
                    DNDS_check_throw_info(local.send.size() == peers.size() && local.receive.size() == peers.size(),
                                          "native cell migration peer count changed");
                    slot.sourceRows = local.sourceRows;
                    slot.destinationRows = local.destinationRows;
                    slot.dependencies = std::move(local.dependencies);
                    for (size_t peer = 0; peer < peers.size(); ++peer)
                    {
                        slot.send[peers[peer]] = std::move(local.send[peer]);
                        slot.receive[peers[peer]] = std::move(local.receive[peer]);
                    }
                } });
            routes = Runtime::RowTransferPlan::KnownBatch(coupling, std::move(rows));
        }
        PreparedMeshTransition::PublishBatch(mpi, prepared);
        for (size_t i = 0; i < lanes.size(); ++i)
            if (lanes[i].handle)
                results[i].mesh = lanes[i].handle->Get();
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{moved.data(), moved.size()}, mpi.comm);
        for (size_t i = 0; i < inputs.size(); ++i)
            results[i].movedCells = moved[i];
        if (cellRoutes)
            *cellRoutes = std::move(routes);
        return results;
    }

    NativeMigrationResult PrepareNativeMigration(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling, uint64_t bodyId,
        std::shared_ptr<UnstructuredMesh> source, const NativeFieldBundle &fields,
        const std::vector<int> &targets, const std::function<void(const char *)> &checkpoint, int ghostLayers)
    {
        auto results = PrepareNativeMigrations(coupling, {{bodyId, std::move(source), fields, targets}}, checkpoint, ghostLayers);
        return std::move(results.front());
    }
}
