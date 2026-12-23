#pragma once

#include "ImmersedSurface.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"

namespace DNDS::Geom::Cartesian
{
    struct StationaryWallCounters
    {
        uint64_t ownedFacets = 0, retainedFacets = 0, bandCenters = 0;
        uint64_t rounds = 0, peakReceived = 0, sentBytes = 0;
    };

    /// Immutable support on the final stationary tree. Local geometry covers
    /// owner boxes plus seven cell sides, including 2h projection and 4h donors.
    /// The original whole-box certificates survive numerical classification.
    class StationaryWallSupport
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit StationaryWallSupport(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        template <int dim>
        static StationaryWallSupport Prepare(const CartesianCellSpace<dim> &space,
                                             CartesianSolidMask<dim> certified,
                                             const PreparedBoundaryQueries &boundary,
                                             index body, int zone, size_t budget);
        const StationaryWallCounters &Counters() const;
        const std::vector<SolidCellRecord> &Centers() const;
        /// Whether the original whole-box certificate requires local side tests.
        bool IsAmbiguousLeaf(index ownedLeaf) const;
        SolidCellKind CertificateKind(index ownedLeaf) const;
        template <int dim>
        void ValidateFaces(const CartesianCellSpace<dim> &space, const CartesianSolidMask<dim> &numerical,
                           int fluxOrder = 1, int reconstructionOrder = 1) const;
        /// Only call for sites on an owned leaf, with range at most 2h.
        WallIntercept Project(const tPoint &point, real range, const tPoint &owner) const;
        /// Classify an ambiguous site on an owned leaf, using retained local
        /// closest-feature pseudonormals. The caller must ensure range <= 2h
        /// for that leaf and that a wall is within range; incomplete support,
        /// tied inconsistent signs and numerically uncertain signs throw.
        /// Exact wall contact is solid. No MPI is performed.
        bool IsFluid(const tPoint &point, real range) const;
        /// Check only retained facets. The caller must route the entire
        /// segment to every intersected tree rank and combine their answers.
        /// Exclude the emitting simplex to allow a rounded centroid origin.
        bool ClearLocalSegment(const tPoint &start, const tPoint &end, index emittingPrimitive) const;
        /// One sample on the rank owning the containing leaf per primitive.
        std::vector<WallIntercept> Quadrature() const;
        std::vector<PhysicalWallCell> OutputCells() const;
    };
}
