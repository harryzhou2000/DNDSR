#pragma once

#include "Cauchy/Config/SimulationConfig.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <functional>

namespace DNDS::Cauchy::Bindings
{
    /// Borrow the Python input slots only during Simulation construction.
    /// Slot presence is agreed on control before this lookup. Simulation
    /// admits communicator membership and order for all returned meshes.
    struct PreloadedMeshFactory
    {
        const std::vector<ssp<Geom::UnstructuredMesh>> &meshes;

        DNDS_LOCAL_OPERATOR const ssp<Geom::UnstructuredMesh> &operator()(index slot) const { return meshes[slot]; }

        /// Adapt to Simulation::MeshFactory without passing the communicator
        /// or solver settings into a local lookup. The receiving factory
        /// copies the shared owner while the borrowed vector is live.
        auto ForSimulation() const { return std::bind(*this, std::placeholders::_1); }
    };
}
