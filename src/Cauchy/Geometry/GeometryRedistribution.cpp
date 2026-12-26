#include "Cauchy/Geometry/GeometryRedistribution.hpp"
#include "Geom/Setup/GroupDescriptions.hpp"
#include "Geom/Setup/PreparationBatch.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    struct PreparedGeometryRedistribution::Data
    {
        std::shared_ptr<R::CommunicationContext> control;
        std::vector<std::unique_ptr<Geom::MeshTransitionHandle>> handles;
        std::optional<Geom::PreparedMeshTransition::Batch> unstructured;
        std::vector<std::unique_ptr<CFV::DerivedDataTransfer>> transfers;
        bool published = false;
    };
    PreparedGeometryRedistribution::PreparedGeometryRedistribution(std::unique_ptr<Data> data) : _data(std::move(data)) {}
    PreparedGeometryRedistribution::~PreparedGeometryRedistribution() = default;

    std::unique_ptr<PreparedGeometryRedistribution> PreparedGeometryRedistribution::Prepare(
        const PreparedDomainGeometry &source, const DomainRedistributionInput &input,
        int ghostLayers, std::shared_ptr<R::CommunicationContext> context)
    {
        return PrepareBatch(context, {Request{source, input, ghostLayers, context}});
    }

    std::unique_ptr<PreparedGeometryRedistribution> PreparedGeometryRedistribution::PrepareBatch(
        const std::shared_ptr<R::CommunicationContext> &control,
        const std::vector<std::optional<Request>> &requests)
    {
        DNDS_check_throw_info(control, "geometry redistribution needs an admitted communicator");
        const MPIInfo mpi(control->Communicator());
        const size_t count = requests.size();
        const index width = MPI::AllreduceValue<MPI::Reduction::Max>(index(count), mpi.comm);
        using Transition = Geom::PreparedMeshTransition;
        auto result = std::make_unique<Data>();
        std::vector<std::optional<Transition::Request>> meshRequests;
        std::vector<Geom::Setup::GroupDescription> descriptions;
        const std::vector<Geom::CompanionEntry> fields;
        std::vector<size_t> local;
        int any = 0;
        control->LocalStage([&]
                            {
            DNDS_check_throw_info(index(count)==width && width>0,"geometry redistribution slot counts differ");
            result->control=control;
            result->handles.resize(count);
            result->transfers.resize(count);
            meshRequests.resize(count);
            descriptions.resize(count);
            for(size_t k=0;k<count;++k)
            {
                if(!requests[k]) continue;
                local.push_back(k);
                const auto &[source,input,ghostLayers,domain]=*requests[k];
                source.Validate();
                int relation=MPI_UNEQUAL;
                DNDS_check_throw_info(domain && MPI_Comm_compare(domain->Communicator(),source.Communicator(),&relation)==MPI_SUCCESS &&
                    (relation==MPI_IDENT || relation==MPI_CONGRUENT) && ghostLayers>0,
                    "geometry redistribution communicator or ghost layers differ");
                const MPIInfo group(domain->Communicator());
                const auto *tree=std::get_if<CartesianSfcRedistribution>(&input);
                DNDS_check_throw_info(source.IsCartesian()==bool(tree),"geometry redistribution request kind differs from source");
                const auto label=tree?"tree/"+std::to_string(int(tree->mode))+"/"+std::to_string(int(tree->cutRule)):"unstructured";
                descriptions[k]={group.size,group.rank==0,label+"/"+std::to_string(ghostLayers)};
                if(tree) continue;
                any=1;
                auto &handle=result->handles[k];
                handle=std::make_unique<Geom::MeshTransitionHandle>(source.UnstructuredOwner());
                meshRequests[k].emplace(Transition::Request{*handle,std::get<Geom::ReorderInput>(input),fields,ghostLayers});
            } });
        Geom::Setup::AgreeGroupDescriptions(mpi, descriptions);
        if (MPI::AllreduceValue<MPI::Reduction::Max>(any, mpi.comm))
            result->unstructured.emplace(Transition::PrepareBatch(control, meshRequests));

        // Cartesian tree construction and derived-data plans are still
        // member-group providers. Retain every detached mesh until the solver
        // has prepared its candidate fields, hierarchy and interface packets.
        Geom::Setup::PrepareGroups(control, local, [&](size_t k)
                                   {
            const auto &source=requests[k]->source;
            const auto &input=requests[k]->input;
            const auto ghostLayers=requests[k]->ghostLayers;
            auto &transfer=result->transfers[k];
            if(!source.IsCartesian())
            {
                transfer=std::make_unique<CFV::DerivedDataTransfer>(result->unstructured->At(k));
                return;
            }
            source.VisitSource([&](const auto &geometry)
                               {
                if constexpr (!std::is_same_v<std::decay_t<decltype(geometry)>, ssp<Geom::UnstructuredMesh>>)
                {
                    const auto &request = std::get<CartesianSfcRedistribution>(input);
                    const auto &tree = geometry.space.Mesh().Topology();
                    const auto treeContext = tree.Context();
                    treeContext->LocalStage([&]
                    {
                        DNDS_check_throw_info(ghostLayers == 1, "Cartesian redistribution uses its numerical query closure; explicit ghost layers must be one");
                        DNDS_check_throw_info((request.mode == CartesianSfcRedistribution::Mode::Cuts && request.ownedWeights.empty()) ||
                            (request.mode == CartesianSfcRedistribution::Mode::Weighted && request.cuts.empty()),
                            "choose only explicit SFC cuts or owned positive weights");
                    });
                    const auto cuts = request.mode == CartesianSfcRedistribution::Mode::Weighted
                        ? tree.WeightedCuts(request.ownedWeights, request.cutRule) : request.cuts;
                    std::optional<R::RowTransferPlan> route;
                    auto destinationTree = tree.Repartition(cuts, &route);
                    auto destination = geometry.space;
                    if (route)
                        destination = std::decay_t<decltype(destination)>::Build(geometry.space.Mesh().Rebuilt(std::move(destinationTree)));
                    else
                    {
                        const MPIInfo mpi(treeContext->Communicator());
                        std::vector<std::vector<index>> send(size_t(mpi.size)), receive(size_t(mpi.size));
                        treeContext->LocalStage([&]
                        {
                            send[size_t(mpi.rank)].resize(size_t(tree.OwnedCount()));
                            std::iota(send[size_t(mpi.rank)].begin(), send[size_t(mpi.rank)].end(), index(0));
                            receive[size_t(mpi.rank)] = send[size_t(mpi.rank)];
                        });
                        route.emplace(R::RowTransferPlan::Known(treeContext, tree.OwnedCount(), tree.OwnedCount(), std::move(send), std::move(receive)));
                    }
                    transfer = std::make_unique<CFV::DerivedDataTransfer>(geometry.space, geometry.solid, destination,
                                                                                  std::move(*route), geometry.numbering);
                } }); }, "geometry redistribution failed on another group");
        return std::unique_ptr<PreparedGeometryRedistribution>(new PreparedGeometryRedistribution(std::move(result)));
    }

    CFV::DerivedDataTransfer &PreparedGeometryRedistribution::Transfer() const
    {
        DNDS_check_throw_info(_data && _data->transfers.size() == 1, "select a domain for a redistribution batch");
        return Transfer(0);
    }
    CFV::DerivedDataTransfer &PreparedGeometryRedistribution::Transfer(size_t slot) const
    {
        DNDS_check_throw_info(_data && !_data->published && slot < _data->transfers.size() && _data->transfers[slot],
                              "geometry redistribution slot unavailable");
        return *_data->transfers[slot];
    }
    void PreparedGeometryRedistribution::Publish()
    {
        DNDS_check_throw_info(_data && !_data->published, "geometry redistribution was published or moved");
        if (_data->unstructured)
            Geom::PreparedMeshTransition::PublishBatch(MPIInfo(_data->control->Communicator()), *_data->unstructured);
        // Cartesian owners are immutable. The same controller's candidate
        // Domain swap is their publication; no source facade is mutated here.
        _data->published = true;
    }
}
