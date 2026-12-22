#pragma once

#include "Geom/Boundary/BoundaryGeometry.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"

namespace DNDS::Geom
{
    enum class BoundaryDistribution
    {
        Metis,
        Even,
        ReaderOwned
    };
    struct BoundaryCGNSOptions
    {
        int physicalDimension = 3, readerRank = 0;
        BoundaryDistribution distribution = BoundaryDistribution::Metis;
        /// Empty means import labeled geometry without selecting any solids.
        std::vector<BoundaryWallSelection> walls;
        bool repartition = false;
    };

    /// Process-local file ingress, with serial scratch. Supports unstructured
    /// cellDim=1/physicalDim=2 BAR_2 or cellDim=2/physicalDim=3 TRI_3/QUAD_4.
    /// BC PointList/PointRange must use CellCenter. P2, MIXED, vertex BCs and
    /// connectivity/periodic nodes are explicitly unsupported. Selected patches
    /// are assembled by body, with exact-coordinate seam and oriented incidence
    /// sanity checks; non-self-intersection remains an input assumption.
    BoundaryGeometry ReadBoundaryCGNSSerial(const std::string &path, int physicalDimension,
                                            const std::vector<BoundaryWallSelection> &walls = {});

    /// Collective ingress. Only the designated reader holds serial geometry.
    /// The default cuts source cells with the native METIS graph.
    BoundaryGeometry ReadBoundaryCGNS(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                      std::shared_ptr<Runtime::CommunicationContext> communication = {});
    void WriteBoundaryArchive(const BoundaryGeometry &wall, const std::string &path);
    BoundaryGeometry ReadBoundaryArchive(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                         std::shared_ptr<Runtime::CommunicationContext> communication = {});
}
