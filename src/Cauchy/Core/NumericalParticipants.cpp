#include "NumericalParticipants.hpp"
#include <algorithm>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    NumericalParticipants::NumericalParticipants(std::shared_ptr<R::CommunicationContext> control,
                                                 std::optional<R::Device> local, bool nccl)
        : _control(std::move(control))
    {
        const auto comm = _control->Communicator();
        const MPIInfo mpi(comm);
        const int role = !local ? 0 : local->space == R::MemorySpace::CUDA ? 2
                                                                           : 1;
        std::vector<int> roles(mpi.size);
        MPI_Allgather(&role, 1, MPI_INT, roles.data(), 1, MPI_INT, comm);
        _cuda = std::find(roles.begin(), roles.end(), 2) != roles.end();
        DNDS_check_throw_info(!_cuda || std::find(roles.begin(), roles.end(), 1) == roles.end(), "mixed CPU and CUDA numerical participants");
        DNDS_check_throw_info(!nccl || _cuda, "NCCL requires CUDA participants");
        for (int i = 0; i < mpi.size; ++i)
            if (!_cuda || roles[i])
                _peers.push_back(i);
        if (_peers.size() == roles.size())
            _payload = _control;
        else
        {
            MPI_Comm payload = MPI_COMM_NULL;
            MPI_Comm_split(comm, role ? 0 : MPI_UNDEFINED, mpi.rank, &payload);
            if (role)
                _payload = R::CommunicationContext::Adopt(payload, _control->ChecksCollectivePreflight());
        }
        if (nccl && _payload)
            _provider = R::NCCLTransferProvider::Create(_payload, *local);
    }

    std::optional<R::RowTransferPlan> NumericalParticipants::Compact(const R::RowTransferPlan &route) const
    {
        if (_payload == _control)
            return route;
        std::vector<std::vector<index>> send, receive;
        _control->LocalStage([&]
                             {
            int comparison=MPI_UNEQUAL;
            MPI_Comm_compare(_control->Communicator(),route.Communicator(),&comparison);
            DNDS_check_throw_info(route.Valid() && (comparison==MPI_IDENT || comparison==MPI_CONGRUENT),"numerical route has a different control order");
            DNDS_check_throw_info(_payload || (!route.SourceRows() && !route.DestinationRows()),"control-only rank has numerical rows");
            for (int peer=0;peer<int(route.SendRows().size());++peer)
                if (std::binary_search(_peers.begin(),_peers.end(),peer))
                {
                    send.push_back(route.SendRows()[peer]);
                    receive.push_back(route.ReceiveRows()[peer]);
                }
                else
                    DNDS_check_throw_info(route.SendRows()[peer].empty() && route.ReceiveRows()[peer].empty(),"numerical route refers to a control-only rank"); });
        if (!_payload)
            return {};
        return R::RowTransferPlan::Known(_payload, route.SourceRows(), route.DestinationRows(), std::move(send), std::move(receive));
    }
}
