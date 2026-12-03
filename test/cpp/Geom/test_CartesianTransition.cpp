#include "doctest.h"
#include "Geom/Cartesian/CartesianClosure.hpp"
#include "Geom/Cartesian/CartesianTransition.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"

namespace C = DNDS::Geom::Cartesian;
namespace D = DNDS::Geom::DyadicTree;
namespace R = DNDS::Runtime;
using Row = DNDS::index;

template <int dim>
static C::CartesianCellSpace<dim> Space(D::DistributedDyadicTree<dim> tree)
{
    return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, {}));
}

template <int dim>
static void CheckRoute(const C::CartesianOverlap<dim> &map, const D::DistributedDyadicTree<dim> &from,
                       const D::DistributedDyadicTree<dim> &to)
{
    CHECK_FALSE(map.Route().HasCollisions());
    CHECK(map.Route().DestinationRows() == Row(map.Pairs().size()));
    R::Array<uint64_t> source(R::RowLayout::Dense(from.OwnedCount(), 2));
    {
        auto write = source.Write();
        for (Row row = 0; row < from.OwnedCount(); ++row)
        {
            write.View()(row, 0) = from.Codec().Interval(from.OwnedNode(row)).begin;
            write.View()(row, 1) = from.OwnedNode(row).level;
        }
    }
    const R::PayloadPlan plan(map.Route(), source.Layout(), R::ElementSchema::Arithmetic<uint64_t>());
    R::Array<uint64_t> received(plan.DestinationLayout());
    auto binding = plan.Bind(source, received);
    binding.Begin().Wait();
    const auto read = received.Read();
    for (Row row = 0; row < to.OwnedCount(); ++row)
    {
        const auto key = to.OwnedNode(row);
        const auto interval = to.Codec().Interval(key);
        const auto coverage = map.Coverage(row);
        CHECK(coverage.active + coverage.hole == interval.end - interval.begin);
        double volume = 0;
        for (Row slot = map.Offsets()[row]; slot < map.Offsets()[row + 1]; ++slot)
        {
            const auto &pair = map.Pairs()[slot];
            CHECK(pair.destination == row);
            CHECK(pair.migrated == (pair.source.owner != to.Rank()));
            const auto old = from.Codec().Interval(pair.source.key);
            CHECK(old.begin < interval.end);
            CHECK(old.end > interval.begin);
            CHECK(read.View()(slot, 0) == old.begin);
            CHECK(read.View()(slot, 1) == pair.source.key.level);
            volume += map.Volume(slot);
        }
        CHECK(volume == doctest::Approx(std::ldexp(1., -dim * int(key.level))));
    }
}

template <int dim>
static void CheckTransition(D::SfcOrdering order)
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    using Tree = D::DistributedDyadicTree<dim>;
    constexpr auto height = D::DyadicTopology<dim>::MaxHeight;
    const auto coarse = Tree::Uniform(context, height, 0, order);
    const auto fine = Tree::Uniform(context, height, 2, order);
    const auto a = Space(coarse), b = Space(fine);
    C::CellActivity previous{b.Cells(), std::make_shared<int>(1), {}};
    for (Row row = 0; row < fine.OwnedCount(); ++row)
        previous.active.push_back(fine.OwnedNode(row).anchor[0] != 0);
    const C::CartesianTransition<dim> map(b, a, &previous);
    CheckRoute(map.Forward(), fine, coarse);
    CheckRoute(map.Inverse(), coarse, fine);
    map.ValidateFor(b, a, previous.publication);
    CHECK_THROWS(map.ValidateFor(b, a));
    if (coarse.OwnedCount())
    {
        CHECK(map.Forward().Coverage(0).Mixed());
        CHECK(map.Forward().Coverage(0).ActiveFraction() == .75);
        CHECK(map.Forward().GainedSlots().size() == (1u << (2 * dim - 2)));
        CHECK(map.Forward().LostSlots().empty());
    }
    auto flipped = previous;
    flipped.publication = std::make_shared<int>(2);
    for (auto &flag : flipped.active)
        flag = !flag;
    const C::CartesianTransition<dim> changed(b, b, &previous, &flipped);
    CHECK(changed.Forward().Pairs().size() == size_t(fine.OwnedCount()));
    CHECK(changed.Forward().GainedSlots().size() + changed.Forward().LostSlots().size() == size_t(fine.OwnedCount()));
    for (const auto &pair : changed.Forward().Pairs())
        CHECK(pair.SameKey());

    std::vector<double> weights;
    for (Row row = 0; row < fine.OwnedCount(); ++row)
        weights.push_back(fine.OwnedNode(row).anchor[0] == 0 ? 10. : 1.);
    const auto moved = fine.Repartition(fine.WeightedCuts(weights));
    const C::CartesianTransition<dim> pure(b, Space(moved));
    CheckRoute(pure.Forward(), fine, moved);
    for (const auto &pair : pure.Forward().Pairs())
        CHECK(pair.SameKey());

    // A full inactive strip cuts otherwise reachable two-hop paths.
    for (Row row = 0; row < fine.OwnedCount(); ++row)
        previous.active[row] = fine.OwnedNode(row).anchor[0] != (1u << (height - 2));
    const C::CartesianClosure<dim> active(b, D::BalanceMode::Face, 2, {}, &previous);
    active.ValidateFor(b.Cells(), previous.publication);
    CHECK_THROWS(active.ValidateFor(b.Cells(), flipped.publication));
    const auto neighbors = active.ReadNeighbors();
    for (Row row = 0; row < fine.OwnedCount(); ++row)
    {
        if (!previous.active[row])
            CHECK(neighbors.View()[row].empty());
        for (auto neighbor : neighbors.View()[row])
        {
            const auto x = active.CellKey(neighbor.cell).anchor[0];
            CHECK(x != (1u << (height - 2)));
            CHECK((x == 0) == (fine.OwnedNode(row).anchor[0] == 0));
        }
    }
}

TEST_CASE("Distributed overlap maps transport both directions and preserve activity by full dyadic key")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckTransition<2>(order);
        CheckTransition<3>(order);
    }
}

TEST_CASE("Frozen refinement targets move and coarsening vetoes cross ownership cuts")
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const C::CartesianRoot<2> root;
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 1, D::SfcOrdering::Hilbert);
    C::SizeUpdateSettings settings;
    settings.minimumSide = 1. / 64;
    settings.maximumLevel = 6;
    settings.balanceRoundLimit = 6;
    settings.redistributeRefinement = true;
    auto space = Space(tree);
    std::vector<C::LeafRequest> votes(size_t(tree.OwnedCount()));
    for (Row row = 0; row < tree.OwnedCount(); ++row)
        if (!tree.Codec().Interval(tree.OwnedNode(row)).begin)
            votes[row].coarsening = C::CoarseningVote::Veto;
    const C::AdaptationRequests hold(space, 1, votes);
    CHECK_THROWS(C::PrepareDistributedSizeUpdate(tree, root, {}, 1., 2, settings, nullptr, {}, &hold));
    auto same = C::PrepareDistributedSizeUpdate(tree, root, {}, 1., 1, settings, nullptr, {}, &hold);
    CHECK(same.Generation() == tree.Generation());
    for (int step = 0; step < 2; ++step)
    {
        std::vector<C::LeafRequest> targets;
        for (Row row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            const bool selected = (key.anchor[0] < 32) == (step == 0);
            targets.push_back({selected ? 4u : 1u, C::CoarseningVote::Permit});
        }
        C::AdaptationRequests request(space, step, targets);
        C::DistributedSizeUpdateCounters counters;
        auto next = C::PrepareDistributedSizeUpdate(tree, root, {}, 1., step, settings, &counters, {}, &request);
        CHECK(next.IsBalanced(D::BalanceMode::Face));
        CHECK(counters.tree.refinementRounds > 0);
        if (step)
            CHECK(counters.tree.coarseningRounds > 0);
        for (Row row = 0; row < next.OwnedCount(); ++row)
        {
            const auto key = next.OwnedNode(row);
            if ((key.anchor[0] < 32) == (step == 0))
                CHECK(key.level == 4);
        }
        const auto adapted = Space(next);
        const C::CartesianTransition<2> transition(space, adapted);
        const auto decisions = request.Decisions(transition);
        for (size_t i = 0; i < targets.size(); ++i)
        {
            CHECK(decisions[i].minimumFinalLevel >= targets[i].minimumLevel);
            CHECK(decisions[i].maximumFinalLevel <= 4);
        }
        CheckRoute(transition.Forward(), tree, next);
        CheckRoute(transition.Inverse(), next, tree);
        CHECK_THROWS(C::PrepareDistributedSizeUpdate(next, root, {}, 1., step, settings, nullptr, {}, &request));
        tree = next;
        space = adapted;
    }
}
