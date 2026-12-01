#include "NativeMigration.hpp"
#include <numeric>

namespace DNDS::Geom::TreeOverset
{
    NativeMigrationResult PrepareNativeMigration(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling, uint64_t bodyId,
        std::shared_ptr<UnstructuredMesh> source, const NativeFieldBundle &fields,
        const std::vector<int> &targets, const std::function<void(const char *)> &checkpoint, int ghostLayers)
    {
        DNDS_check_throw_info(coupling, "native overset migration requires a coupling context");
        const MPIInfo mpi(coupling->Communicator());
        Setup::AgreeControl(coupling, std::array<uint64_t, 2>{bodyId, uint64_t(ghostLayers)});
        NativeMigrationResult result;
        std::array<uint64_t, 2> membership{};
        coupling->LocalStage([&]
                             {
            DNDS_check_throw_info(ghostLayers > 0, "native migration needs at least one ghost layer");
            result.source = source;
            if (!source)
            {
                DNDS_check_throw_info(fields.Size() == 0 && targets.empty(), "nonmember supplied native fields/targets");
                return;
            }
            const auto domain = source->getMPI();
            membership = {uint64_t(domain.rank + 1), uint64_t(domain.size)};
            std::vector<int> ranks(size_t(domain.size));
            std::iota(ranks.begin(), ranks.end(), 0);
            result.domainToCoupling.resize(size_t(domain.size));
            MPI_Group domainGroup = MPI_GROUP_NULL, couplingGroup = MPI_GROUP_NULL;
            const int first = MPI_Comm_group(domain.comm, &domainGroup), second = MPI_Comm_group(mpi.comm, &couplingGroup);
            int status = MPI_ERR_GROUP;
            if (first == MPI_SUCCESS && second == MPI_SUCCESS)
                status = MPI_Group_translate_ranks(domainGroup, domain.size, ranks.data(), couplingGroup, result.domainToCoupling.data());
            if (domainGroup != MPI_GROUP_NULL) MPI_Group_free(&domainGroup);
            if (couplingGroup != MPI_GROUP_NULL) MPI_Group_free(&couplingGroup);
            DNDS_check_throw_info(status == MPI_SUCCESS &&
                std::none_of(result.domainToCoupling.begin(), result.domainToCoupling.end(), [](int rank) { return rank == MPI_UNDEFINED; }),
                "native FG communicator is not a subgroup of coupling");
            DNDS_check_throw_info(targets.size() == size_t(source->NumCell()), "native cell target extent mismatch"); });
        const auto members = Setup::GatherRankMetadata(coupling, membership);
        ReorderInput input;
        std::optional<MeshTransitionHandle> handle;
        std::vector<CompanionEntry> registrations;
        uint64_t moved = 0;
        coupling->LocalStage([&]
                             {
            size_t count = 0;
            for (const auto &member : members) count += member[0] != 0;
            std::vector<int> inverse(size_t(mpi.size), -1), canonical(count, -1);
            for (int rank = 0; rank < mpi.size; ++rank)
                if (members[size_t(rank)][0])
                {
                    const auto local = members[size_t(rank)][0] - 1;
                    DNDS_check_throw_info(members[size_t(rank)][1] == count && local < count && canonical[size_t(local)] == -1,
                                          "native body communicator membership disagrees");
                    inverse[size_t(rank)] = int(local); canonical[size_t(local)] = rank;
                }
            if (!source) return;
            DNDS_check_throw_info(canonical == result.domainToCoupling, "native body rank translation disagrees");
            std::vector<MPI_int> targetDomain;
            targetDomain.reserve(targets.size());
            for (int rank : targets)
            {
                DNDS_check_throw_info(rank >= 0 && rank < mpi.size && inverse[size_t(rank)] >= 0,
                                      "partition target is outside the existing FG communicator");
                targetDomain.push_back(inverse[size_t(rank)]);
                moved += rank != mpi.rank;
            }
            result.fields = fields.Fork(*source);
            registrations = result.fields.Register();
            input.explicitMaps.push_back({EntityKind::Cell, std::move(targetDomain)});
            handle.emplace(source); });
        // Domain-local collectives run outside LocalStage. Every coupling rank
        // then agrees their terminal result before returning a candidate.
        std::string error;
        try
        {
            if (source)
            {
                auto prepared = PreparedMeshTransition::Prepare(*handle, input, registrations, checkpoint, ghostLayers);
                prepared.Publish(); // private handle + forked field slots only
                result.mesh = handle->Get();
            }
        }
        catch (const std::exception &failure)
        {
            error = failure.what();
        }
        coupling->Preflight(error.empty(), error.empty() ? "native FG preparation failed on another domain member" : error.c_str());
        result.movedCells = MPI::AllreduceValue<MPI::Reduction::Sum>(moved, mpi.comm);
        return result;
    }
}
