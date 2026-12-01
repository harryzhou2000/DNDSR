#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "NativeMeshOverlapFixture.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"
#include "Geom/Cartesian/CartesianTreeMesh.hpp"

namespace C = DNDS::Geom::Cartesian;
namespace D = DNDS::Geom::DyadicTree;
namespace G = DNDS::Geom;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

template <int dim>
static void Compare(const D::DistributedDyadicTree<dim> &a, const D::DistributedDyadicTree<dim> &b)
{
    std::vector<std::array<uint32_t, dim>> points;
    for (size_t linear = size_t(mpi.rank); linear < (size_t(1) << (4 * dim)); linear += size_t(mpi.size))
    {
        std::array<uint32_t, dim> point;
        size_t value = linear;
        for (int axis = 0; axis < dim; ++axis)
        {
            point[axis] = uint32_t(4 * (value % 16) + 2);
            value /= 16;
        }
        points.push_back(point);
    }
    const auto aa = a.LocateLeaves(points), bb = b.LocateLeaves(points);
    const auto ra = aa.leaves.Read(), rb = bb.leaves.Read();
    for (size_t row = 0; row < points.size(); ++row)
        CHECK(ra.View()(row, 0).key == rb.View()(row, 0).key);
}

template <int dim>
static void CheckDistributedSizes(D::SfcOrdering order)
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const C::CartesianRoot<dim> root;
    auto original = D::DistributedDyadicTree<dim>::Uniform(context, 6, 0, order);
    C::SizeUpdateSettings settings;
    settings.minimumSide = 1. / 16;
    settings.maximumLevel = 4;
    settings.balanceRoundLimit = 6;
    settings.allowCoarsening = false;
    settings.redistributeRefinement = true;
    C::SizeContribution region;
    for (int axis = 0; axis < dim; ++axis)
    {
        region.support.lower[axis] = .125;
        region.support.upper[axis] = .375;
    }
    region.cap = 1. / 16;
    auto owned = mpi.rank == mpi.size - 1 ? std::vector<C::SizeContribution>{region} : std::vector<C::SizeContribution>{};
    C::DistributedSizeUpdateCounters initialStats;
    const auto initial = C::PrepareDistributedSizeUpdate(original, root, owned, .25, 1, settings, &initialStats);
    auto analytic = [&](const C::SizeContribution &part)
    {
        C::Box<dim> box;
        for (int axis = 0; axis < dim; ++axis)
        {
            box.lower[axis] = part.support.lower[axis];
            box.upper[axis] = part.support.upper[axis];
        }
        return C::BoxSize<dim>(box, part.cap, .25, 1);
    };
    const auto independentlyBuilt = C::InitializeTree<dim>(context, 6, order, root, analytic(region), 1, settings);
    Compare(initial, independentlyBuilt);
    CHECK_NOTHROW(C::CartesianTreeMesh<dim>::Build(initial, root));
    CHECK(initialStats.tree.refinementRounds > 0);
    CHECK(initialStats.field.evaluations > 1);
    const auto sent = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(initialStats.field.exchange.sentBytes, mpi.comm);
    const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(initialStats.field.exchange.receivedBytes, mpi.comm);
    CHECK(sent == received);
    const auto global = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(initial.OwnedCount()), mpi.comm);
    CHECK(initialStats.tree.peakLocalLeaves <= (1u << dim) * ((global + uint64_t(mpi.size) - 1) / uint64_t(mpi.size)));
    settings.allowCoarsening = true;
    C::DistributedSizeUpdateCounters unchangedStats;
    const auto unchanged = C::PrepareDistributedSizeUpdate(initial, root, owned, .25, 1, settings, &unchangedStats);
    CHECK(unchanged.Generation() == initial.Generation());
    CHECK(unchangedStats.tree.refinementRounds == 0);
    CHECK(unchangedStats.tree.coarseningRounds == 0);
    region.support.lower[0] += .5;
    region.support.upper[0] += .5;
    owned = mpi.rank == 0 ? std::vector<C::SizeContribution>{region} : std::vector<C::SizeContribution>{};
    C::DistributedSizeUpdateCounters movedStats;
    const auto moved = C::PrepareDistributedSizeUpdate(initial, root, owned, .25, 2, settings, &movedStats);
    const auto rebuilt = C::InitializeTree<dim>(context, 6, order, root, analytic(region), 1, settings);
    Compare(moved, rebuilt);
    CHECK(movedStats.tree.coarseningRounds > 0);
    CHECK(movedStats.tree.refinementRounds > 0);
    CHECK_NOTHROW(C::CartesianTreeMesh<dim>::Build(moved, root));
    const auto cleared = C::PrepareDistributedSizeUpdate(moved, root, {}, .25, 3, settings);
    const auto clearedCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(cleared.OwnedCount()), mpi.comm);
    CHECK(clearedCount == (uint64_t(1) << (2 * dim)));
    if (mpi.rank == 0)
        owned[0].cap = 1. / 32;
    CHECK_THROWS(C::PrepareDistributedSizeUpdate(moved, root, owned, .25, 4, settings));
    // Failed replacement did not mutate the previous input publication.
    Compare(moved, rebuilt);
}

TEST_CASE("Distributed box size fields follow moving support with bounded local growth")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckDistributedSizes<2>(order);
        CheckDistributedSizes<3>(order);
    }
}

TEST_CASE("Native P1 cell size fields become distributed contributions through exact EntitySpace association")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true, 8);
    const auto cells = fixture.mesh->Entities(G::EntityKind::Cell);
    R::Array<double> values(R::RowLayout::Dense(size_t(cells.NumOwned()), 1, 3));
    {
        const auto read = fixture.mesh->AcquireRead();
        auto write = values.Write();
        G::tSmallCoords coordinates;
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
        {
            read.HostView().GetCoordsOnCell(row, coordinates);
            write.View()(size_t(row), 0) = coordinates.row(0).mean() < .5 ? .125 : .25;
        }
    }
    G::EntityField<double> size(cells, values);
    const auto contributions = C::NativeSizeContributions(*fixture.mesh, size);
    REQUIRE(contributions.size() == size_t(cells.NumOwned()));
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 4, D::SfcOrdering::Morton);
    const auto caps = C::EvaluateDistributedSize(tree, {}, contributions, 1, 1);
    const C::RootQueryGeometry<2> geometry({}, 6);
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        CHECK(caps[size_t(row)] == (geometry.CellBounds(tree.OwnedNode(row)).lower[0] <= .5 ? .125 : .25));
    const auto wrongSpace = fixture.mesh->Entities(G::EntityKind::Node);
    G::EntityField<double> wrong(wrongSpace, R::Array<double>(R::RowLayout::Dense(size_t(wrongSpace.NumOwned()), 1)));
    CHECK_THROWS(C::NativeSizeContributions(*fixture.mesh, wrong));
    CHECK_THROWS(C::NativeSizeContributions(*fixture.mesh, size, -1));
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    DNDS::MPI::Finalize();
    return result;
}
