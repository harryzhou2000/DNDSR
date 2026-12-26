#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::CFV::Detail
{
    /// Collective preparation of Cartesian metric candidates and their
    /// numerical row routes. Inputs borrow a host space and solid publication
    /// through Build. The enclosing controller keeps every slot in the same
    /// order on idle ranks, using nullopt on logical nonmembers.
    class CartesianMetricPreparation
    {
    public:
        template <int dim>
        struct Geometry
        {
            static constexpr int dimension = dim;
            const Geom::Cartesian::CartesianCellSpace<dim> &space;
            const Geom::Cartesian::CartesianSolidMask<dim> &solid;
        };
        struct Input
        {
            std::variant<Geometry<2>, Geometry<3>> geometry;
            FiniteVolumeMetricOptions options;
            OptionalRef<real> seconds = nullptr;
        };

        /// Local validation and option rebinding only. A recut already
        /// carries the routed destination numbering and mask.
        static FiniteVolumeMetricOptions RecutOptions(const FiniteVolumePlan &source, DerivedDataTransfer &transfer);

        /// Reuse attached numbering, counting and exchanging compact IDs
        /// together only for missing publications. All contexts and row
        /// routes are admitted together before any result is published.
        static std::vector<std::optional<FiniteVolumePlan>> Build(
            const MPIInfo &control, std::vector<std::optional<Input>> slots,
            std::shared_ptr<Runtime::CommunicationContext> context = {});
    };
}
