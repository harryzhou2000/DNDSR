#pragma once
#include "PreparedDomainGeometry.hpp"
#include "Cauchy/Config/CartesianMeshSettings.hpp"

namespace DNDS::Cauchy
{
    class DomainPlacement;
    class SimulationConfig;
    /// Phase A settings shared by partition-only and regular ingress.
    CartesianMeshSettings InitialBackgroundSizing(const SimulationConfig &, index background, real time);
    struct BackgroundOrdering
    {
        std::vector<int> ranks;
        ssp<Runtime::CommunicationContext> context;
        BackgroundOrdering(const DomainPlacement &, index background);
    };
    /// Metadata of the actual BG publication. Ingress may have loaded a
    /// different frame, ordering or logical height from a native archive.
    template <int dim>
    struct BackgroundDescription
    {
        Geom::Cartesian::CartesianRoot<dim> root;
        std::array<int32_t, 2 * dim> zones;
        std::array<bool, dim> periodic;
        unsigned height;
        Geom::DyadicTree::SfcOrdering ordering;

        static BackgroundDescription From(const Geom::Cartesian::CartesianTreeMesh<dim> &mesh)
        {
            const auto &tree = mesh.Topology();
            return {mesh.Root(), mesh.BoundaryZones(), mesh.Periodic().enabled, tree.Topology().Height(), tree.Codec().Ordering()};
        }
    };
    Geom::Cartesian::SourceMotion ForegroundSourceMotion(const SimulationConfig &, real begin, real end);
    /// Phase B only. No wall distance, holes, joint cuts or numerical setup.
    std::optional<PreparedDomainGeometry> BuildSizedBackground(const SimulationConfig &, const DomainPlacement &, index background);
}
