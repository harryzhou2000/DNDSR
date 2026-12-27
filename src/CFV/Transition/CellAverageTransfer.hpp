#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "Geom/TreeOverset/OversetTransition.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"

namespace DNDS::CFV
{
    /// A collective CPU transfer at one physical pose. Domain numbers are
    /// in Geom order (foregrounds, then background). A Cartesian-only plan
    /// has just domain zero. Integrated quantities use a common physical frame.
    struct MeanTransferCounters
    {
        index copies = 0, restrictions = 0, prolongations = 0;
        index foregroundGains = 0, backgroundGainPieces = 0, backgroundGains = 0;
        index remoteSamples = 0, samples = 0;
        index foregroundLosses = 0, backgroundLossPieces = 0, mixedParents = 0, overlapSlots = 0;
        real coordinateError = 0, closureError = 0;
        int transferOrder = 0, prolongationOrder = 0;
    };

    /// Activation uses the rule certified before handoff. Inherited
    /// Cartesian children have a known parent and may use a higher rule.
    struct TransferQuadrature
    {
        int dimension = 2, order = 2;
        std::vector<Geom::ElementsGeometry::GeometryPoint> Sites(const Geom::TreeOverset::MaterialCell &) const;
    };

    template <int dim>
    class CellAverageTransferPlan
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit CellAverageTransferPlan(std::shared_ptr<const Data> data) : _data(std::move(data)) {}
        // An absent borrow uses the coupling tree's cell space. A borrowed
        // nullopt means the rank is outside the solver's BG subgroup.
        static CellAverageTransferPlan Build(const Geom::Cartesian::CartesianTransition<dim> &,
                                             OptionalRef<const Geom::TreeOverset::OversetTransition<dim>>,
                                             int order, int degree, OptionalRef<const std::optional<Geom::EntitySpace>> background,
                                             bool compact, OptionalRef<const Geom::Cartesian::CartesianCellNumbering> oldNumbering,
                                             OptionalRef<const Geom::Cartesian::CartesianCellNumbering> newNumbering,
                                             OptionalRef<const std::optional<Geom::EntitySpace>> nextBackground = {});

    public:
        using Array = Runtime::Array<real>;
        /// Rank-local sampler. Query order is useful for analytic data on
        /// receivers. Donor order evaluates the actual source fields, one
        /// row per DonorQueryCells entry. The controller returns all donor
        /// values in one batch. Neither callback may post communication.
        enum class SampleOrder
        {
            Query,
            Donor
        };
        using Evaluator = std::function<Array(size_t, const Geom::DistributedDonorPointRoute &)>;
        /// Pass the degree of the sampled BG polynomial for prolongation.
        /// A constant evaluator needs no extra quadrature.
        static CellAverageTransferPlan Prepare(const Geom::Cartesian::CartesianTransition<dim> &change, int order = 2, int degree = 0)
        {
            return Build(change, {}, order, degree, {}, false, {}, {});
        }
        static CellAverageTransferPlan Prepare(const Geom::TreeOverset::OversetTransition<dim> &change, int order = 2)
        {
            return Build(change.Background(), std::cref(change), order, 0, {}, false, {}, {});
        }
        /// When the BG solver lives on a subgroup, pass its old domain
        /// cell space on members and nullopt on other coupling ranks.
        static CellAverageTransferPlan Prepare(const Geom::TreeOverset::OversetTransition<dim> &change, int order,
                                               const std::optional<Geom::EntitySpace> &background)
        {
            return Build(change.Background(), std::cref(change), order, 0, std::cref(background), false, {}, {});
        }
        /// Numberings are present on BG members and empty on absent coupling ranks.
        /// Destination slots outside transition activity are left zero for stage extension.
        static CellAverageTransferPlan Prepare(const Geom::Cartesian::CartesianTransition<dim> &change, int order,
                                               OptionalRef<const Geom::Cartesian::CartesianCellNumbering> oldNumbering,
                                               OptionalRef<const Geom::Cartesian::CartesianCellNumbering> newNumbering, int degree = 0)
        {
            return Build(change, {}, order, degree, {}, true, oldNumbering, newNumbering);
        }
        static CellAverageTransferPlan Prepare(const Geom::TreeOverset::OversetTransition<dim> &change, int order,
                                               const std::optional<Geom::EntitySpace> &background,
                                               const std::optional<Geom::EntitySpace> &nextBackground,
                                               OptionalRef<const Geom::Cartesian::CartesianCellNumbering> oldNumbering,
                                               OptionalRef<const Geom::Cartesian::CartesianCellNumbering> newNumbering, int degree = 0)
        {
            return Build(change.Background(), std::cref(change), order, degree, std::cref(background), true, oldNumbering, newNumbering, std::cref(nextBackground));
        }
        /// Pass host arrays in source owned order. Absent domains have no
        /// array. Without an evaluator use a bounded constant per source.
        /// Holes are never read; unfilled destination slots are zero.
        using Transform = std::function<void(size_t donor, size_t receiver, real *components)>;
        std::vector<Array> Apply(const std::vector<std::optional<Array>> &source, index width,
                                 const Evaluator &evaluate = {}, const Transform &transform = {}) const;
        /// Check each contribution in receiver coordinates before summation.
        /// A single rejected point discards the entire batch on every rank.
        /// The caller may retry with a constant donor on the same plan.
        using Admit = std::function<bool(size_t receiver, const real *components)>;
        std::optional<std::vector<Array>> TryApply(const std::vector<std::optional<Array>> &source, index width,
                                                   const Evaluator &evaluate, const Transform &transform, const Admit &admit,
                                                   SampleOrder order = SampleOrder::Query) const;
        /// Positive unnormalized volumes for material activation rows only.
        const std::vector<std::pair<index, real>> &MaterialVolumes(size_t domain) const;
        /// Transfer integer labels exactly. All active contributors to a
        /// destination must agree, including mixed parents and activation
        /// donors. Used for pressure component identity, never averaged.
        std::vector<Runtime::Array<index>> TransferLabels(
            const std::vector<std::optional<Runtime::Array<index>>> &source, index width) const;
        const MeanTransferCounters &Counters() const;
        const std::vector<uint8_t> &Active(size_t domain) const;
        const std::vector<uint8_t> &Unchanged(size_t domain) const;
        /// True only for a group-wide owner change without AMR or changed
        /// activity. Warm data on such a plan may be copied without sampling.
        bool SameSupports() const;
        Array CopyCompatible(size_t domain, const std::optional<Array> &source, index width) const;
        struct WarmField
        {
            size_t domain;
            std::optional<Array> source;
            index width;
        };
        /// Domains can have different mode counts and limiter histories.
        /// The field descriptor order is common even on nonmembers.
        std::vector<Array> CopyCompatibleBatch(const std::vector<WarmField> &) const;
    };
    extern template class CellAverageTransferPlan<2>;
    extern template class CellAverageTransferPlan<3>;
}
