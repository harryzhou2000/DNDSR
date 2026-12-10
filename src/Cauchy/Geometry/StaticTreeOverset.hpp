#pragma once

#include "PreparedDomainGeometry.hpp"
#include "Geom/Interface/DistributedDonorPointRoute.hpp"

namespace DNDS::Cauchy
{
    class SimulationConfig;
    class DomainPlacement;

    struct VolumeReceiver
    {
        index cell, face, quadrature;
    };

    /// Numerically directed connection. Donor ranks use simulation numbering.
    struct VolumeConnection
    {
        index donor, receiver;
        std::vector<VolumeReceiver> samples;
        Geom::DistributedDonorPointRoute route;
    };

    struct OversetDiagnostics
    {
        real seconds = 0, imbalanceBefore = 0, imbalance = 0, rhoBefore = 0, rho = 0;
        uint64_t migrated = 0, assemblies = 0;
        index owned = 0, active = 0, receivers = 0, solidSamples = 0;
        bool repartitioned = false;
    };

    std::vector<VolumeConnection> PrepareStaticTreeOverset(
        const SimulationConfig &config, const DomainPlacement &placement,
        std::vector<std::optional<PreparedDomainGeometry>> &sources, OversetDiagnostics &diagnostics);
}
