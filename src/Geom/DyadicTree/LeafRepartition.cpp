#include "Geom/DyadicTree/LeafRepartition.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <numeric>

namespace DNDS::Geom::DyadicTree
{
    namespace
    {
        using Route = Runtime::RowTransferPlan;
        using Routes = std::vector<std::vector<Route>>;

        /// Rows of this rank in one partition that also belong to each
        /// peer in the other. A pure recut preserves global leaf ordinals.
        std::vector<std::vector<index>> Intersections(index begin, index end, const std::vector<index> &other)
        {
            std::vector<std::vector<index>> rows(other.size() - 1);
            for (size_t peer = 0; peer < rows.size(); ++peer)
            {
                const auto first = std::max(begin, other[peer]);
                const auto last = std::min(end, other[peer + 1]);
                if (first < last)
                {
                    rows[peer].resize(size_t(last - first));
                    std::iota(rows[peer].begin(), rows[peer].end(), first - begin);
                }
            }
            return rows;
        }
    }

    struct LeafRepartition::Member : Setup::MeshMember
    {
        const Input &input;
        std::vector<index> source, destination;
        Setup::PartitionOrder order;
        std::tuple<std::vector<Setup::PartitionColumn<uint32_t>>> payloads;
        Runtime::Array<uint32_t> received;
        std::optional<Output> result;

        explicit Member(const Input &request)
            : MeshMember(MPIInfo(std::visit([](const auto &r)
                                            { return r.tree.Context()->Communicator(); }, request))),
              input(request)
        {
            std::visit([&](const auto &r)
                       {
                DNDS_check_throw_info(r.tree.Generation() < UINT64_MAX && r.cuts.size() == size_t(mpi.size) + 1 &&
                                          r.cuts != r.tree.Directory().Cuts(), "expected a changed tree partition");
                (void)SfcPartition(r.cuts, r.tree.Topology().RootEnd());
                source.resize(r.cuts.size());
                for (int i = 0; i < mpi.size; ++i)
                    source[i + 1] = CheckedSize::Add(source[i], r.tree.RankLeafCount(i)); }, input);
        }

        std::string Describe() const
        {
            return std::visit([&](const auto &r)
                              {
                const auto &tree = r.tree;
                auto text = std::to_string(input.index()) + "/" + std::to_string(tree.Generation()) + "/" +
                            std::to_string(tree.Topology().Height()) + "/" + std::to_string(int(tree.Codec().Ordering()));
                for (size_t i = 0; i < source.size(); ++i)
                    text += "/" + std::to_string(source[i]) + "," + std::to_string(tree.Directory().Cuts()[i]) +
                            "," + std::to_string(r.cuts[i]);
                return text; }, input);
        }

        /// A cut inside a local half-open SFC interval must be the start of
        /// a real leaf. Every nonterminal edge has exactly one old owner.
        DNDS_LOCAL_OPERATOR void Contribute(std::vector<index> &offsets, size_t stride) const
        {
            std::visit([&](const auto &r)
                       {
                const auto range = r.tree.Directory().RankInterval(mpi.rank);
                const auto &starts = r.tree._state->starts;
                for (size_t i = 0; i < r.cuts.size(); ++i)
                {
                    const auto cut = r.cuts[i];
                    if (cut == r.tree.Topology().RootEnd())
                        offsets[slot * stride + i] = source.back();
                    else if (range.begin <= cut && cut < range.end)
                    {
                        const auto found = std::lower_bound(starts.begin(), starts.end(), cut);
                        DNDS_check_throw_info(found != starts.end() && *found == cut, "SFC cut would split an indivisible leaf");
                        offsets[slot * stride + i] = source[mpi.rank] + index(found - starts.begin());
                    }
                } }, input);
        }

        DNDS_LOCAL_OPERATOR void MakeRoute(Route::KnownRows &rows, const std::vector<index> &offsets, size_t stride)
        {
            const auto first = offsets.begin() + slot * stride;
            destination.assign(first, first + source.size());
            DNDS_check_throw_info(destination.front() == 0 && destination.back() == source.back() &&
                                      std::is_sorted(destination.begin(), destination.end()),
                                  "incomplete recut leaf offsets");
            const auto rank = mpi.rank;
            rows.sourceRows = source[rank + 1] - source[rank];
            rows.destinationRows = destination[rank + 1] - destination[rank];
            rows.send = Intersections(source[rank], source[rank + 1], destination);
            rows.receive = Intersections(destination[rank], destination[rank + 1], source);
        }

        DNDS_LOCAL_OPERATOR void Pack(const Routes &plans)
        {
            order.Assign(plans.at(slot).at(0), true);
            std::visit([&](const auto &r)
                       { std::get<0>(payloads).push_back(order.Column(r.tree.OwnedKeys(), received)); }, input);
        }

        /// Reconstruct metadata from the agreed offsets and cuts. The same
        /// local key and rank interval checks apply as for FromOwnedArray.
        DNDS_LOCAL_OPERATOR void Publish(const Routes &plans)
        {
            std::visit([&](const auto &r)
                       {
                constexpr int dim = std::decay_t<decltype(r)>::dimension;
                using Tree = DistributedDyadicTree<dim>;
                auto state = Tree::PrepareOwned(r.tree.Context(), r.tree.Codec(), std::move(received), r.tree.Generation() + 1);
                state->rankExtents.resize(size_t(mpi.size));
                for (int i = 0; i < mpi.size; ++i)
                {
                    const auto count = destination[i + 1] - destination[i];
                    if (count)
                        state->rankExtents[i] = {r.cuts[i], r.cuts[i + 1], uint64_t(count)};
                }
                Tree::PrepareDirectory(*state);
                DNDS_check_throw_info(state->directory->Cuts() == r.cuts, "received leaves differ from requested cuts");
                result.emplace(Result<dim>{Tree(std::move(state)), plans.at(slot).at(0)}); }, input);
        }
    };

    std::vector<std::optional<LeafRepartition::Output>> LeafRepartition::PrepareBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<Input>> &inputs)
    {
        Setup::MeshGroup<Member> batch(control, context, inputs);
        if (inputs.empty())
            return {};
        const size_t stride = size_t(control.size) + 1;
        std::vector<index> offsets;
        std::vector<Route::KnownGroup> groups;
        std::vector<std::optional<Output>> results;
        MPI::LocalStage(control, [&]
                        {
            offsets.assign(CheckedSize::Multiply(inputs.size(), stride), -1);
            groups.resize(inputs.size());
            results.resize(inputs.size());
            for (Member &member : batch.members)
                member.Contribute(offsets, stride); });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<index>{offsets.data(), offsets.size()}, control.comm);
        MPI::LocalStage(control, [&]
                        {
            for (Member &member : batch.members)
            {
                auto &group = groups[member.slot];
                group.context = std::visit([](const auto &r)
                                           { return r.tree.Context(); }, member.input);
                member.MakeRoute(group.rows.emplace_back(), offsets, stride);
            } });
        auto plans = Route::KnownGroups(control, std::move(groups));
        using Keys = Setup::MeshPhase<&Member::Pack, Setup::PayloadRound<uint32_t>, &Member::Publish>;
        Setup::RunMeshPhases<Keys>(batch, plans);
        for (Member &member : batch.members)
            results[member.slot] = std::move(member.result);
        return results;
    }
}
