#pragma once

#include "StaticMesh.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Refine failed IBM interior faces of a stationary single-body mesh.
    /// Keep the source owner of every descendant until certificates are rebuilt.
    template <int dim>
    void RefineStationaryWall(StaticMesh<dim> &mesh, const CartesianInput::CartesianMeshSettings &settings,
                              Diagnostics::SetupProgress progress = {});
}
