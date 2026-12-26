#pragma once
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"

namespace DNDS::Cauchy
{
    struct DomainSetupTimings;
    struct DomainMeshInput
    {
        const DomainConfig &domain;
        std::shared_ptr<Runtime::CommunicationContext> context;
        DomainSetupTimings &timings;
        Diagnostics::SetupProgress progress;
        bool solverFrame = true;
    };

    /// Stable unstructured slots on the common control group. File providers
    /// return owned data. Permutation, faces, final closure and admission run
    /// once across all meshes. Archive writers request the original file frame.
    std::vector<ssp<Geom::UnstructuredMesh>> ReadDomainMeshes(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<DomainMeshInput>> &inputs);
    /// Default geometry ingress; dispatch stays below the one domain setup loop.
    PreparedDomainGeometry ReadDomainGeometry(const DomainConfig &, const MPIInfo &,
                                              const std::shared_ptr<Runtime::CommunicationContext> &, DomainSetupTimings &, Diagnostics::SetupProgress);
    /// Explicit tree provider for a schedule that already admitted its
    /// unstructured slots. It cannot invoke the one-mesh FG reader.
    PreparedDomainGeometry ReadCartesianDomain(const DomainConfig &,
                                               const std::shared_ptr<Runtime::CommunicationContext> &, DomainSetupTimings &, Diagnostics::SetupProgress);
    /// Load the domain-owned mesh and apply its solver-frame geometry transform once.
    ssp<Geom::UnstructuredMesh> ReadDomainMesh(const DomainConfig &, const MPIInfo &,
                                               const std::shared_ptr<Runtime::CommunicationContext> &, DomainSetupTimings &, Diagnostics::SetupProgress);
    /// Reuse archived nodal vectors or compute them using this domain's no-slip zones.
    ssp<Geom::UnstructuredMesh> EnsureDomainWallDistance(ssp<Geom::UnstructuredMesh>, const DomainSettings &, Diagnostics::SetupProgress);
    /// Collective mesh-only frontend. Each domain writes one H5 archive before solver-frame transforms.
    void WritePartitionedMeshes(const SimulationConfig &, MPI_Comm);
}
