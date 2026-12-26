#pragma once

#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Transition/MeshAdjacencyBindings.hpp"

namespace DNDS::Geom::MeshTransitionDetail
{
    /// Complete missing node supports from authoritative owned cones. Both
    /// inverse relations for every ready mesh share one exchange. The
    /// builder keeps the result in scratch unless it was already published.
    template <class Batch>
    void CompleteNodeSupports(Batch &batch, size_t slots)
    {
        constexpr MeshRelation targets[]{MeshRelation::NodeCells, MeshRelation::NodeBoundaries};
        std::vector<std::optional<MeshAdjacencyRead>> reads;
        std::vector<std::optional<AdjacencyRegistry::InverseInput>> inputs;
        int required = 0;
        MPI::LocalStage(batch.control, [&]
                        {
            reads.resize(2 * slots);
            inputs.resize(reads.size());
            for (auto *mesh : batch.members)
                for (size_t j = 0; j < 2; ++j)
                {
                    const auto i = 2 * mesh->slot + j;
                    if (mesh->NeedsSupport(targets[j]))
                    {
                        reads[i].emplace(mesh->ReadCone(j ? MeshRelation::BoundaryNodes : MeshRelation::CellNodes));
                        inputs[i].emplace(AdjacencyRegistry::InverseInput{*reads[i], mesh->mpi});
                        required = 1;
                    }
                } });
        if (!MPI::AllreduceValue<MPI::Reduction::Max>(required, batch.control.comm))
            return;
        auto support = AdjacencyRegistry::InverseBatch(batch.control, batch.context, inputs);
        MPI::LocalStage(batch.control, [&]
                        {
            for (auto *mesh : batch.members)
                for (size_t j = 0; j < 2; ++j)
                    if (auto &rows = support[2 * mesh->slot + j])
                        mesh->InstallSupport(targets[j], rows->Owned()); });
    }
}
