#pragma once

#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Follow a pure SFC recut with the existing oriented face incidences.
    /// AMR, reordering and changed periodicity require fresh contact discovery.
    /// Slots have the same order on control. Each member retains the source,
    /// the admitted leaf permutation and its destination tree through Build.
    class CartesianSpaceBatch
    {
        struct Member;

    public:
        template <int dim>
        struct Input
        {
            static constexpr int dimension = dim;
            const CartesianCellSpace<dim> &source;
            const Runtime::RowTransferPlan &leaves;
            const DyadicTree::DistributedDyadicTree<dim> &tree;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        using Result = std::optional<std::variant<CartesianCellSpace<2>, CartesianCellSpace<3>>>;

        /// Local projection of a prepared coupling tree onto its ordered
        /// prefix of owners. Discarded ranks must own no leaves and have no
        /// halo traffic. The caller admits the same destination group and
        /// epoch on all ranks and agrees failures on the coupling group.
        /// Returns full leaf geometry sharing the immutable Runtime arrays.
        template <int dim>
        static CartesianCellSpace<dim> OwnerPrefix(
            const CartesianCellSpace<dim> &source, const std::shared_ptr<Runtime::CommunicationContext> &destination);

        /// Exchange face neighbors in one round, then request the new ghost
        /// rows in another. Only local slots return a prepared publication.
        static std::vector<Result> Build(const MPIInfo &control, const std::vector<Slot> &inputs,
                                         std::shared_ptr<Runtime::CommunicationContext> context);
    };
}
