#pragma once

#include "Geom/Geometry/WallSearch.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <optional>

namespace DNDS::Geom::WallSearchDetail
{
    struct PointSource
    {
        MPIInfo mpi;
        const WallSelection &wall;
        const std::vector<tPoint> &points;
        int concurrency;
    };

    /// All selections use the same physical dimension. A slot names both
    /// the query set and its only eligible surface. Distinct selections
    /// can share a mesh and can have identical persistent primitive IDs.
    /// Counters describe the joint exchange, including work on nonowners.
    std::vector<NodalWallResult> PointQueryBatch(const Context &control, int dimension,
                                                 const std::vector<std::optional<PointSource>> &sources,
                                                 WallSearchCounters &counters);
}
