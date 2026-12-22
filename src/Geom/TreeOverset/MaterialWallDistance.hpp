#pragma once

#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// Explicit ingress, in unposed mesh coordinates. An archive is a keyed
    /// sidecar, independent of the source and destination MPI partitions.
    struct WallDistanceInput
    {
        std::string domain;
        std::vector<int> competition, noSlip;
        std::string archive;
        bool read = false;
        real uncertainty = 0;
        WallSearchOptions search;
        int execution = 0;
    };

    struct MaterialWallDistance
    {
        /// Distance and absolute error, optionally followed by the same
        /// pair for the numerical wall set. No infinite values are encoded.
        Runtime::Array<real> nodal;
        /// Owned vectors in the mesh frame for unstructured RANS consumers.
        Runtime::Array<real> numerical;
        static MaterialWallDistance Prepare(UnstructuredMesh &mesh, int dimension, WallDistanceInput input);
    };
}
