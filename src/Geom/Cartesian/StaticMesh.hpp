#pragma once

#include "CartesianMeshSettings.hpp"
#include "CartesianSolid.hpp"
#include "DNDS/Diagnostics/SetupProgress.hpp"

namespace DNDS::Geom::Cartesian
{
    DyadicTree::BalanceMode StaticBalance(const CartesianInput::CartesianMeshSettings &settings);

    template <int dim>
    struct StaticMesh
    {
        CartesianCellSpace<dim> space;
        CartesianSolidMask<dim> solid;
    };

    /// Collective static construction with optional solid-aware refinement.
    template <int dim>
    StaticMesh<dim> BuildStaticMesh(const CartesianInput::CartesianMeshSettings &settings,
                                    const std::shared_ptr<Runtime::CommunicationContext> &context,
                                    Diagnostics::SetupProgress progress = {}, bool profile = false);
}
