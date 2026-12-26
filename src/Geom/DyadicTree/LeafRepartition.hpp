#pragma once

#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include <variant>

namespace DNDS::Geom::DyadicTree
{
    /// Move authoritative leaf keys for changed cuts in one control-wide
    /// round. Every domain retains its original communicator and SFC order.
    /// This is a pure recut, with no refinement, coarsening or pose change.
    class LeafRepartition
    {
        struct Member;

    public:
        template <int dim>
        struct Request
        {
            static constexpr int dimension = dim;
            const DistributedDyadicTree<dim> &tree;
            const std::vector<uint64_t> &cuts;
        };
        using Input = std::variant<Request<2>, Request<3>>;

        template <int dim>
        struct Result
        {
            DistributedDyadicTree<dim> tree;
            Runtime::RowTransferPlan leaves;
        };
        using Output = std::variant<Result<2>, Result<3>>;

        /// Caller retains source trees and cuts until the batch returns.
        /// Supply nullopt for unchanged slots and absent memberships.
        /// A member with no local leaves still supplies the request.
        static std::vector<std::optional<Output>> PrepareBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<Input>> &inputs);
    };
}
