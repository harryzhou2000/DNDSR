#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CFV/Transition/CellAverageTransfer.hpp"
#include "../Geom/TreeOversetFixture.hpp"
#include "Geom/TreeOverset/FittedWallSampling.hpp"

namespace C = G::Cartesian;
using Row = DNDS::index;
using Array = R::Array<double>;
static DNDS::MPIInfo world;

static double Affine(const G::tPoint &p)
{
    return 1 + 2 * p.x() + 4 * p.y() + 6 * p.z();
}

template <int dim>
static void CheckDyadic(D::SfcOrdering order)
{
    using Plan = DNDS::CFV::CellAverageTransferPlan<dim>;
    using Tree = D::DistributedDyadicTree<dim>;
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto space = [&](int level)
    {
        const auto tree = Tree::Uniform(context, D::DyadicTopology<dim>::MaxHeight, level, order);
        C::CartesianRoot<dim> frame;
        if (order == D::SfcOrdering::Hilbert)
        {
            frame.axes[0][0] = frame.axes[1][1] = .8;
            frame.axes[0][1] = -.6;
            frame.axes[1][0] = .6;
        }
        return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, frame));
    };
    const auto a = space(0), b = space(2);
    const auto values = [&](const auto &mesh)
    {
        const auto &tree = mesh.Mesh().Topology();
        const C::RootQueryGeometry<dim> root(mesh.Mesh().Root(), tree.Topology().Height());
        return R::BuildArrayRows<double>(tree.OwnedCount(), [](size_t)
                                         { return 1; }, [&](size_t i, auto row)
                                         { row[0] = Affine(root.Sample(tree.OwnedNode(i), 1u << dim)); }, 1);
    };
    const auto compare = [&](const auto &actual, const auto &expected)
    {
        const auto got = actual.Read(), want = expected.Read();
        for (Row i = 0; i < actual.RowCount(); ++i)
            CHECK(got.View()(i, 0) == doctest::Approx(want.View()(i, 0)).epsilon(2e-13));
    };
    const auto parent = values(a), children = values(b);
    const auto split = Plan::Prepare(C::CartesianTransition<dim>(a, b));
    const auto sample = [](size_t, const G::DistributedDonorPointRoute &route)
    {
        return R::BuildArrayRows<double>(route.Size(), [](size_t)
                                         { return 1; }, [&](size_t i, auto out)
                                         { out[0] = Affine(route.Get(i).donorPoint); }, 1);
    };
    const auto fine = split.Apply({parent}, 1, sample);
    compare(fine.front(), children);
    // Query and donor ordinals are distinct, especially when a single
    // coarse owner serves child sites on every rank. Only the controller
    // exchanges donor-side values.
    const auto local = [](size_t, const G::DistributedDonorPointRoute &route)
    {
        const auto xyz = route.DonorQueryPoints().Read();
        return R::BuildArrayRows<double>(route.DonorQueryCells().RowCount(), [](size_t)
                                         { return 1; }, [&](size_t i, auto row)
                                         { row[0] = 1 + 2 * xyz.View()(i, 0) + 4 * xyz.View()(i, 1) + 6 * xyz.View()(i, 2); }, 1);
    };
    const auto routed = split.TryApply({parent}, 1, local, {}, {}, Plan::SampleOrder::Donor);
    REQUIRE(routed.has_value());
    compare(routed->front(), children);
    const auto merge = Plan::Prepare(C::CartesianTransition<dim>(b, a));
    compare(merge.Apply({fine.front()}, 1).front(), parent);
    // Orthogonal rotations preserve the isotropic central second moment
    // h^2/12 and odd central moments vanish. Test individual child means,
    // then their restriction to the original parent on its original owner.
    for (int degree : {2, 3})
    {
        const auto moment = [degree](const G::tPoint &p, double h)
        {
            double mean = 1;
            for (int j = 0; j < dim; ++j)
                mean += (j + 1) * (degree == 2 ? p[j] * p[j] + h * h / 12 : p[j] * (p[j] * p[j] + h * h / 4));
            return mean;
        };
        const auto cellMeans = [&](const auto &mesh, double h)
        {
            const auto &tree = mesh.Mesh().Topology();
            const C::RootQueryGeometry<dim> root(mesh.Mesh().Root(), tree.Topology().Height());
            return R::BuildArrayRows<double>(tree.OwnedCount(), [](size_t)
                                             { return 1; }, [&](size_t i, auto row)
                                             { row[0] = moment(root.Sample(tree.OwnedNode(i), 1u << dim), h); }, 1);
        };
        const auto coarse = cellMeans(a, 1.);
        const auto evaluate = [&](size_t, const auto &route)
        { return R::BuildArrayRows<double>(route.Size(), [](size_t)
                                           { return 1; }, [&](size_t i, auto row)
                                           { row[0] = moment(route.Get(i).donorPoint, 0); }, 1); };
        const auto inherited = Plan::Prepare(C::CartesianTransition<dim>(a, b), 1, degree);
        CHECK(inherited.Counters().transferOrder == 1);
        CHECK(inherited.Counters().prolongationOrder == 2);
        const auto result = inherited.Apply({coarse}, 1, evaluate);
        compare(result.front(), cellMeans(b, .25));
        compare(merge.Apply({result.front()}, 1).front(), coarse);
        if (degree == 2)
        {
            // Negative control. Declaring only P1 permits the old midpoint rule.
            const auto midpoint = Plan::Prepare(C::CartesianTransition<dim>(a, b), 1, 1);
            const auto under = midpoint.Apply({coarse}, 1, evaluate);
            const auto reduced = merge.Apply({under.front()}, 1);
            const auto got = reduced.front().Read(), want = coarse.Read();
            for (Row i = 0; i < coarse.RowCount(); ++i)
                CHECK(want.View()(i, 0) - got.View()(i, 0) == doctest::Approx(dim * (dim + 1) / (2. * 16 * 12)).epsilon(1e-12));
        }
    }

    // A rejected individual site is invisible to a check of the mean.
    // Only one rank injects it, and every rank must discard the trial.
    const auto badPoint = [](size_t, const auto &route)
    {
        return R::BuildArrayRows<double>(route.Size(), [](size_t)
                                         { return 1; }, [&](size_t i, auto row)
                                         { row[0] = world.rank == 0 && i == 0 ? -1. : 4.; }, 1);
    };
    const auto positive = [](size_t, const double *v)
    { return v[0] > 0; };
    CHECK_FALSE(split.TryApply({parent}, 1, badPoint, {}, positive));
    CHECK(split.TryApply({parent}, 1, {}, {}, positive).has_value());
    const auto labels = R::BuildArrayRows<Row>(b.Cells().NumOwned(), [](size_t)
                                               { return 1; }, [&](size_t i, auto row)
                                               { row[0] = (Row(1) << 57) + (world.rank == 0 && i == 0); }, 1);
    CHECK_THROWS(merge.TransferLabels({labels}, 1));
    const auto identity = Plan::Prepare(C::CartesianTransition<dim>(b, b));
    CHECK(identity.SameSupports());
    CHECK_FALSE(split.SameSupports());
    CHECK_THROWS(split.CopyCompatible(0, parent, 1));
    compare(identity.CopyCompatible(0, children, 1), children);
    // Different modal and limiter widths travel in the same ordered packet.
    const auto modes = R::BuildArrayRows<double>(children.RowCount(), [](size_t)
                                                 { return 3; }, [](size_t i, auto row)
                                                 { for (int k = 0; k < 3; ++k) row[k] = 1000 * world.rank + i * 3 + k; }, 3);
    const auto batch = identity.CopyCompatibleBatch({{0, children, 1}, {0, modes, 3}, {0, children, 1}});
    REQUIRE(batch.size() == 3);
    compare(batch[0], children);
    compare(batch[2], children);
    const auto expected = modes.Read();
    const auto restored = batch[1].Read();
    for (Row row = 0; row < children.RowCount(); ++row)
        for (int k = 0; k < 3; ++k)
            CHECK(restored.View()(row, k) == expected.View()(row, k));
    CHECK_THROWS(identity.CopyCompatibleBatch({{0, children, 1}, {0, modes, world.rank == 0 ? 2 : 3}}));
    compare(identity.Apply({children}, 1).front(), children);
    CHECK_THROWS(identity.Apply({children}, 2));
    std::vector<uint8_t> bits(b.Cells().NumOwned(), 1);
    if (!bits.empty() && world.rank == 0)
        bits[0] = 0;
    const C::CellActivity old(b.Cells(), bits);
    CHECK_THROWS(Plan::Prepare(C::CartesianTransition<dim>(b, a, &old)));
}

TEST_CASE("Cartesian averages reproduce affine fields across remote multi-level refinement and restriction")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckDyadic<2>(order);
        CheckDyadic<3>(order);
    }
}

TEST_CASE("Stationary AMR and separating foregrounds sample the retiring assembly without reading holes")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 5, D::SfcOrdering::Morton);
    G::Cartesian::CartesianRoot<2> root;
    root.origin.fill(-.5);
    root.side = 2;
    auto left = Fixture(world), right = Fixture(world);
    O::TreeOversetManager<2> manager(context);
    O::OversetSettings settings;
    settings.margins = {{.125, .125}, 1. / 128, 1. / 128};
    settings.margins.handoff.mode = O::CompetitionMode::Observe;
    settings.margins.handoff.additionalSites = [](const auto &cell)
    { return DNDS::CFV::TransferQuadrature{2, 2}.Sites(cell); };
    settings.margins.handoff.nextGapError = .125;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    std::vector<O::BodyMotion> motion(2);
    std::vector<G::ElementsGeometry::RigidPose> poses;
    for (int i = 0; i < 2; ++i)
    {
        const double sign = i ? 1. : -1.;
        auto &body = motion[i];
        body.referenceRadius = .8;
        body.path.dimension = 2;
        body.path.translation = {sign * .25, 0, 0};
        poses.push_back(G::ElementsGeometry::RigidPose::At(body.path, 1));
        body.path.center = {.5 + sign * .25, .5, 0};
        body.path.translation = {sign * .109375, 0, 0};
        body.path.q1[2] = sign / 256;
    }
    auto first = manager.PrepareInitial(tree, root, {{left.mesh, left.fields}, {right.mesh, right.fields}},
                                        settings, motion, 0, 1, poses);
    const std::vector<std::vector<int32_t>> zones(2, {G::BC_ID_DEFAULT_FAR});
    const auto source = O::ActiveAssembly<2>::Build(first.Commit(false), zones);
    O::BackgroundSizeUpdate size;
    size.backgroundCap = .125;
    size.version = 2;
    size.settings.maximumLevel = 7;
    size.settings.minimumSide = 1. / 64;
    size.settings.balanceRoundLimit = 7;
    size.settings.redistributeRefinement = true;
    auto pending = manager.PrepareNext(motion, 2, size);
    const auto destination = O::ActiveAssembly<2>::Build(pending.Candidate(), zones);
    const O::OversetTransition<2> transition(pending, source, destination, false);
    const auto plan = DNDS::CFV::CellAverageTransferPlan<2>::Prepare(transition);
    const auto &count = plan.Counters();
    const auto total = [&](Row value)
    { return DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(value), world.comm); };
    CHECK(total(count.foregroundGains) > 0);
    CHECK(total(count.backgroundGainPieces) > 0);
    CHECK(total(count.restrictions) > 0);
    CHECK(count.closureError < 1.e-12);
    CHECK(plan.MaterialVolumes(0).size() + plan.MaterialVolumes(1).size() == size_t(count.foregroundGains));
    std::vector<std::optional<Array>> state;
    for (const auto *faces : {&*source.Foreground()[0], &*source.Foreground()[1], &source.Background()})
    {
        const auto read = faces->AcquireRead();
        const auto view = read.HostView();
        state.emplace_back(R::BuildArrayRows<double>(view.ownedCells, [](size_t)
                                                     { return 2; }, [&](size_t i, auto row)
                                                     {
            row[0] = view.IsActive(i) ? 4.5 : NAN;
            row[1] = view.IsActive(i) ? -2. : NAN; }, 2));
    }
    const auto out = plan.Apply(state, 2);
    for (size_t d = 0; d < out.size(); ++d)
    {
        const auto read = out[d].Read();
        for (Row row = 0; row < out[d].RowCount(); ++row)
        {
            CHECK(read.View()(row, 0) == doctest::Approx(plan.Active(d)[row] ? 4.5 : 0.));
            CHECK(read.View()(row, 1) == doctest::Approx(plan.Active(d)[row] ? -2. : 0.));
        }
    }
    // Evaluate an affine polynomial in the old donor's *material*
    // coordinates and check every target independently in the shared
    // world frame. Old hole means are still poisoned. Mixed parents
    // combine direct active pieces with samples from a retiring FG.
    const auto &old = source.AssemblyEpoch(), &next = destination.AssemblyEpoch();
    const auto from = old.Motion().Poses(1.), to = next.Motion().Poses(0.);
    const auto mean = [&](const auto &epoch, const auto &frames, size_t d, Row i)
    {
        if (d == 2)
        {
            const auto &mesh = epoch.BackgroundCells().Mesh();
            const C::RootQueryGeometry<2> geometry(mesh.Root(), mesh.Topology().Topology().Height());
            return Affine(geometry.Sample(mesh.Topology().OwnedNode(i), 4));
        }
        const auto cell = epoch.Snapshots()[d]->cells.at(i);
        const auto xyz = cell.Geometry().Coordinates();
        const G::tPoint centroid = xyz.rowwise().mean();
        return Affine(frames[d].Apply(G::ElementsGeometry::GeometryPoint::FromCoordinates(centroid)).Approximate().value);
    };
    for (size_t d = 0; d < state.size(); ++d)
    {
        auto write = state[d]->Write();
        for (Row i = 0; i < state[d]->RowCount(); ++i)
            if (std::isfinite(write.View()(i, 0)))
                write.View()(i, 0) = mean(old, from, d, i);
    }
    const auto result = plan.Apply(state, 2, [&](size_t d, const auto &route)
                                   { return R::BuildArrayRows<double>(route.Size(), [](size_t)
                                                                      { return 2; }, [&](size_t i, auto row)
                                                                      {
            const auto material = route.Get(i).donorPoint;
            const auto point = d == 2 ? material : from[d].Apply(G::ElementsGeometry::GeometryPoint::FromCoordinates(material)).Approximate().value;
            row[0] = Affine(point);
            row[1] = -2.; }, 2); });
    for (size_t d = 0; d < result.size(); ++d)
    {
        const auto read = result[d].Read();
        for (Row row = 0; row < result[d].RowCount(); ++row)
            CHECK(read.View()(row, 0) == doctest::Approx(plan.Active(d)[row] ? mean(next, to, d, row) : 0.).epsilon(1.e-12));
    }
    CHECK(total(count.mixedParents) > 0);
    pending.Discard();
    CHECK(manager.Current()->Publication() == source.AssemblyEpoch().Publication());
}

TEST_CASE("Mapped FG recovery uses strict interior quadrature and the old active BG")
{
    for (auto type : {G::Elem::Hex8, G::Elem::Prism6})
    {
        const auto context = R::CommunicationContext::Duplicate(world.comm);
        const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 12, 2, D::SfcOrdering::Hilbert);
        const auto fixture = MappedFixture(world, type);
        O::TreeOversetManager<3> manager(context);
        O::OversetSettings settings;
        settings.margins.displacement = {1. / 64};
        settings.margins.buildErodedPermission = settings.margins.retainUncontestedTrace = false;
        settings.margins.handoff.mode = O::CompetitionMode::Observe;
        settings.margins.handoff.additionalSites = [](const auto &cell)
        { return DNDS::CFV::TransferQuadrature{3, 2}.Sites(cell); };
        settings.partition.loadEnabled = settings.partition.localityEnabled = false;
        O::BodyMotion motion;
        motion.referenceRadius = .625;
        motion.path.center = {.5, .5, .5};
        motion.path.translation = {1. / 128, 0, 0};
        // Replay an admissible deferred parent. Its whole support was left on the old BG.
        O::TreeOversetManager<3>::AcceptedInterval saved;
        saved.masks = [](const auto &overlay)
        {
            O::Assembly<3>::AcceptedMask flags;
            flags.foreground.assign(overlay.Owned().size(), 0);
            flags.background.assign(size_t(overlay.Tree().OwnedCount()), 1);
            return flags;
        };
        auto first = manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, settings, {motion}, 0, 1, {}, {}, {}, saved);
        const std::vector<std::vector<int32_t>> zones{{G::BC_ID_DEFAULT_FAR}};
        const auto cold = first.Candidate().Counters().overlays.front();
        CHECK(cold.admission.reused == 0);
        CHECK(cold.admission.mapped[type == G::Elem::Hex8 ? 0 : 1][0] == cold.ownedPrimitives);
        const auto source = O::ActiveAssembly<3>::Build(first.Commit(false), zones);
        auto pending = manager.PrepareNext({motion}, 2);
        const auto warm = pending.Candidate().Counters().overlays.front();
        CHECK(warm.admission.reused == warm.ownedPrimitives);
        const auto destination = O::ActiveAssembly<3>::Build(pending.Candidate(), zones);
        const O::OversetTransition<3> transition(pending, source, destination, false);
        const auto plan = DNDS::CFV::CellAverageTransferPlan<3>::Prepare(transition, 2);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(plan.Counters().foregroundGains), world.comm) == 1);
        std::vector<std::optional<Array>> state;
        for (const auto *faces : {&*source.Foreground()[0], &source.Background()})
        {
            const auto r = faces->AcquireRead();
            const auto view = r.HostView();
            state.emplace_back(R::BuildArrayRows<double>(view.ownedCells, [](size_t)
                                                         { return 1; }, [&](size_t i, auto row)
                                                         { row[0] = view.IsActive(i) ? 4.5 : NAN; }, 1));
        }
        const auto out = plan.Apply(state, 1);
        const auto values = out[0].Read();
        for (Row row = 0; row < out[0].RowCount(); ++row)
            CHECK(values.View()(row, 0) == doctest::Approx(4.5));
    }
}

TEST_CASE("Mapped fitted RANS interpolates the selected wall source at a posed point")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 12, 2, D::SfcOrdering::Morton);
    for (auto type : {G::Elem::Hex8, G::Elem::Prism6})
    {
        const auto fixture = MappedFixture(world, type, true);
        auto snapshot = O::ForegroundSnapshot::Capture(*fixture.mesh, 0, *fixture.fields.Get<double>(*fixture.mesh, "distance"),
                                                       *fixture.fields.Get<double>(*fixture.mesh, "error"), 1);
        O::BodyMotion motion;
        motion.path.translation = {1. / 64, 0, 0};
        const auto pose = G::ElementsGeometry::RigidPose::At(motion.path, 1);
        const auto overlay = O::SpatialOverlay<3>::Build(tree, {}, snapshot.cells, {0}, 1, {pose});
        const auto common = O::PrepareWallSampling<3>(overlay, {snapshot}, {O::NumericalWallSet::Competition});
        const auto distinct = O::PrepareWallSampling<3>(overlay, {snapshot}, {O::NumericalWallSet::Separate});
        const O::RootGeometry<3> root({}, tree.Topology().Height());
        const G::tPoint point{.5625 + 1. / 64, .5625, .5};
        const auto here = root.NormalizedPoint(G::ElementsGeometry::GeometryPoint::FromCoordinates(point));
        uint64_t tested = 0;
        context->LocalStage([&]
                            {
        for (Row i = 0; i < tree.OwnedCount(); ++i)
        {
            const auto box = root.NormalizedCellBounds(tree.OwnedNode(i));
            if (box.lower.isZero()) CHECK_FALSE(common->sample(i,{0,0,0}).has_value());
            if (type==G::Elem::Prism6)
            {
                const G::tPoint miss{.6875+1./64,.6875,.5625};
                if (G::ElementsGeometry::GeometryPoint::FromCoordinates(miss).InBox(box))
                    CHECK_FALSE(common->sample(i,miss).has_value());
            }
            if (!here.InBox(box)) continue;
            const auto a = common->sample(i,point);
            const auto b = distinct->sample(i,point);
            CHECK(a.has_value());
            CHECK(b.has_value());
            const double expected = (100 + (type == G::Elem::Hex8 ? 3.71875 : 2.25)) / 128.;
            if (a) CHECK(*a == doctest::Approx(expected));
            if (b) CHECK(*b == doctest::Approx(expected+4));
            ++tested;
        } });
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(tested, world.comm) == 2);
    }
}

TEST_CASE("Compact Cartesian transfer keeps geometry and numeric rows distinct")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 3, D::SfcOrdering::Morton);
    const auto space = C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(tree, {}));
    std::vector<uint8_t> active(space.Cells().NumOwned()), support(active.size());
    for (Row leaf = 0; leaf < Row(active.size()); ++leaf)
    {
        active[leaf] = leaf % 3 == 1;
        support[leaf] = leaf % 3 != 2;
    }
    const C::CellActivity mask(space.Cells(), active);
    const auto old = C::CartesianCellNumbering::Build(space.Cells(), active);
    const auto next = C::CartesianCellNumbering::Build(space.Cells(), support);
    const C::CartesianTransition<2> transition(space, space, &mask, &mask);
    const auto plan = DNDS::CFV::CellAverageTransferPlan<2>::Prepare(transition, 1, std::cref(old), std::cref(next));
    CHECK_FALSE(plan.SameSupports());
    const auto means = R::BuildArrayRows<double>(old.Cells().NumOwned(), [](size_t)
                                                 { return 1; }, [&](size_t row, auto out)
                                                 { out[0] = 100. + old.CellToLeaf(row); }, 1);
    const auto labels = R::BuildArrayRows<Row>(old.Cells().NumOwned(), [](size_t)
                                               { return 1; }, [&](size_t row, auto out)
                                               { out[0] = (Row(1) << 54) + old.CellToLeaf(row); }, 1);
    const auto result = plan.Apply({means}, 1).front();
    const auto transferredLabels = plan.TransferLabels({labels}, 1).front();
    const auto read = result.Read();
    const auto labelRead = transferredLabels.Read();
    CHECK(result.RowCount() == next.Cells().NumOwned());
    for (Row row = 0; row < result.RowCount(); ++row)
    {
        const auto leaf = next.CellToLeaf(row);
        CHECK(read.View()(row, 0) == (active[leaf] ? 100. + leaf : 0.));
        CHECK(labelRead.View()(row, 0) == (active[leaf] ? (Row(1) << 54) + leaf : -1));
    }
    const auto identity = DNDS::CFV::CellAverageTransferPlan<2>::Prepare(transition, 1, std::cref(old), std::cref(old));
    CHECK(identity.SameSupports());
    const auto warm = identity.CopyCompatible(0, means, 1);
    const auto warmRead = warm.Read();
    for (Row row = 0; row < warm.RowCount(); ++row)
        CHECK(warmRead.View()(row, 0) == 100. + old.CellToLeaf(row));
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    world.setWorld();
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int result = context.run();
    MPI_Finalize();
    return result;
}
