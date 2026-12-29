#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "NativeMeshOverlapFixture.hpp"
#include "Geom/TreeOverset/ForegroundSnapshot.hpp"
#include "Geom/TreeOverset/FittedWallSampling.hpp"
#include "Geom/TreeOverset/FittedSurface.hpp"

namespace G = DNDS::Geom;
namespace O = DNDS::Geom::TreeOverset;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

TEST_CASE("Foreground capture reuses native material fields with exact association and sparse node ghosts")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true, 8);
    auto &mesh = *fixture.mesh;
    const auto nodes = mesh.Entities(G::EntityKind::Node), cells = mesh.Entities(G::EntityKind::Cell);
    R::Array<double> values(R::RowLayout::Dense(size_t(nodes.NumOwned()), 2, 5));
    R::Array<double> errors(R::RowLayout::Dense(size_t(cells.NumOwned()), 1));
    {
        auto read = mesh.AcquireRead();
        auto write = values.Write(), error = errors.Write();
        for (DNDS::index row = 0; row < nodes.NumOwned(); ++row)
        {
            const auto point = read.HostView().Coord(row);
            write.View()(size_t(row), 0) = 3 * point[0] - 2 * point[1];
            write.View()(size_t(row), 1) = .125;
        }
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
            error.View()(size_t(row), 0) = .25;
    }
    G::EntityField<double> nodal(nodes, values), cellError(cells, errors);
    const auto captured = O::ForegroundSnapshot::Capture(mesh, 17, nodal, cellError, 31);
    CHECK(captured.source == mesh.CurrentNativeState());
    CHECK(captured.cellSpace.SameOrder(cells));
    CHECK(captured.fieldVersion == 31);
    REQUIRE(captured.cells.size() == size_t(cells.NumOwned()));
    for (size_t row = 0; row < captured.cells.size(); ++row)
    {
        const auto &cell = captured.cells[row];
        CHECK(cell.body == 17);
        CHECK(cell.persistentId == captured.source->OriginalEntityId(G::EntityKind::Cell, DNDS::index(row)));
        CHECK(cell.type == G::Elem::Quad4);
        CHECK(cell.faces.wall == 0);
        CHECK(cell.interpolationError == .25);
        const auto coordinates = cell.Geometry().Coordinates();
        for (int node = 0; node < 4; ++node)
        {
            CHECK(cell.distance[node] == 3 * coordinates(0, node) - 2 * coordinates(1, node));
            CHECK(cell.nodalError[node] == .125);
        }
    }
    if (mpi.size > 1)
    {
        // Payloads and version match, but the semantic boundary selector
        // must also agree on coupling ranks without locally owned faces.
        const auto context = R::CommunicationContext::Duplicate(mpi.comm);
        O::ForegroundSnapshot::Input slot{std::ref(mesh), 0, std::cref(nodal), std::cref(cellError), 31, {}, {}, {}};
        if (mpi.rank == 0)
            slot.boundary.wallZones = {G::BC_ID_DEFAULT_WALL};
        CHECK_THROWS(O::ForegroundSnapshot::CaptureBatch(context, {slot}));
        slot.boundary.wallZones = {G::BC_ID_DEFAULT_WALL};
        CHECK_NOTHROW(O::ForegroundSnapshot::CaptureBatch(context, {slot}));
    }
    // Cell values cannot stand in for a nodal descriptor despite sharing a mesh.
    CHECK_THROWS(O::ForegroundSnapshot::Capture(mesh, 17, cellError, cellError, 31));
    {
        auto write = nodal.Write(nodes);
        if (mpi.rank == 0 && nodes.NumOwned())
            write.View()(0, 1) = -1;
    }
    CHECK_THROWS(O::ForegroundSnapshot::Capture(mesh, 17, nodal, cellError, 31));
    // Detached capture remains the same material data after later field edits.
    if (!captured.cells.empty())
        CHECK(captured.cells[0].nodalError[0] == .125);
}

TEST_CASE("Fitted sampler borrows local fields and exchanges only distinct remote numerical rows")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true, 8, context);
    auto &mesh = *fixture.mesh;
    const auto nodes = mesh.Entities(G::EntityKind::Node), cells = mesh.Entities(G::EntityKind::Cell);
    R::Array<double> values(R::RowLayout::Dense(size_t(nodes.NumOwned()), 4));
    R::Array<double> errors(R::RowLayout::Dense(size_t(cells.NumOwned()), 1));
    {
        const auto geometry = mesh.AcquireRead();
        auto set = values.Write(), error = errors.Write();
        for (DNDS::index row = 0; row < nodes.NumOwned(); ++row)
        {
            const auto p = geometry.HostView().Coord(row);
            set.View()(row, 0) = 2 + p[0] + 3 * p[1];
            set.View()(row, 1) = 0;
            set.View()(row, 2) = 4 + p[0] + 2 * p[1];
            set.View()(row, 3) = 0;
        }
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
            error.View()(row, 0) = 0;
    }
    G::EntityField<double> nodal(nodes, values), error(cells, errors);
    O::ForegroundSnapshot::Input slot{std::ref(mesh), 0, std::cref(nodal), std::cref(error), 41, {}, {}, {}};
    const auto tree = G::DyadicTree::DistributedDyadicTree<2>::Uniform(context, 8, 4, G::DyadicTree::SfcOrdering::Morton);
    slot.boundary.wallZones = {999};
    const auto missing = O::ForegroundSnapshot::CaptureBatch(context, {slot});
    const auto invalid = O::SpatialOverlay<2>::Build(tree, {}, missing[0]->cells, {0}, 1);
    CHECK_THROWS(O::FittedSurface<2>::Build(invalid, {0}, 0, 6));

    slot.boundary.wallZones.clear();
    const auto data = O::ForegroundSnapshot::CaptureBatch(context, {slot});
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, data[0]->cells, {0}, 2, {}, {}, {}, 3);
    using Field = O::NumericalWallSet;
    CHECK_THROWS(O::PrepareWallSampling(overlay, missing, {Field::Separate}));
    if (mpi.size > 1)
        CHECK_THROWS(O::PrepareWallSampling(overlay, data, {mpi.rank ? Field::Separate : Field::Empty}));
    const auto physical = O::PrepareWallSampling(overlay, data, {Field::Separate});
    const auto competition = O::PrepareWallSampling(overlay, data, {Field::Competition});
    const auto absent = O::PrepareWallSampling(overlay, data, {Field::Empty});
    const O::RootGeometry<2> world({}, 8);
    for (DNDS::index i = 0; i < tree.OwnedCount(); ++i)
    {
        const auto p = world.ExactSample(tree.OwnedNode(i), 4).Rounded();
        CHECK(physical->sample(i, p).value() == 4 + p[0] + 2 * p[1]);
        CHECK(competition->sample(i, p).value() == 2 + p[0] + 3 * p[1]);
        CHECK_FALSE(absent->sample(i, p).has_value());
    }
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
