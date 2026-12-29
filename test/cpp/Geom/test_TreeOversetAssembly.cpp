#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/TreeOverset/Assembly.hpp"
#include "Geom/TreeOverset/MotionInterval.hpp"
#include "Geom/TreeOverset/SharedDistanceField.hpp"
#include "Geom/Setup/UniqueRowLookup.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <numeric>
#include <boost/multiprecision/cpp_int.hpp>

namespace G = DNDS::Geom;
namespace O = DNDS::Geom::TreeOverset;
namespace D = DNDS::Geom::DyadicTree;
namespace C = DNDS::Geom::Cartesian;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

TEST_CASE("Unique row fetch serves repeated and sparse requests collectively")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::Setup::UniqueRowLookup lookup;
    context->LocalStage([&]
                        {
        if (mpi.rank == 0)
        {
            const auto a = lookup.Add(mpi.size - 1, 0);
            const auto b = lookup.Add(mpi.size - 1, 0);
            CHECK(a.second);
            CHECK_FALSE(b.second);
            CHECK(a.first == b.first);
        } });
    const auto source = R::BuildArrayRows<int>(1, [](size_t)
                                               { return 1; }, [&](size_t, auto row)
                                               { row[0] = mpi.rank + 10; }, 1);
    const auto route = lookup.Route(context, 1);
    const auto received = G::Setup::Transfer(route, source);
    const auto read = received.Read();
    CHECK(received.RowCount() == (mpi.rank == 0 ? 1 : 0));
    if (mpi.rank == 0)
        CHECK(read.View()(0, 0) == mpi.size - 1 + 10);
}

static O::MaterialCell Triangle(uint32_t body, DNDS::index id,
                                const G::tPoint &a, const G::tPoint &b, const G::tPoint &c)
{
    O::MaterialCell result;
    result.body = body;
    result.persistentId = id;
    result.type = G::Elem::Tri3;
    Eigen::Map<G::tSmallCoords> coordinates(result.coordinates.data(), 3, 3);
    coordinates.col(0) = a;
    coordinates.col(1) = b;
    coordinates.col(2) = c;
    // Intentionally imperfect supplied field. Safety must not depend on its
    // interpretation as an exact distance or on infinitesimal error.
    for (int node = 0; node < 3; ++node)
    {
        result.distance[node] = coordinates(0, node) + .125 * body;
        result.nodalError[node] = .03125;
    }
    result.interpolationError = .015625;
    return result;
}

TEST_CASE("Material wire layout preserves inactive slots and field error bits")
{
    using Payload = O::MaterialPayload;
    static_assert(Payload::Width == 41);
    {
        auto cell = Triangle(3, INT64_MAX, {0, 0, 0}, {1, 0, 0}, {0, 1, 0});
        // This is a wire-format test. Fast math may fold signed-zero
        // arithmetic, so inject and inspect its IEEE-754 representation.
        const uint64_t negativeZero = uint64_t(1) << 63;
        static_assert(sizeof(cell.coordinates[23]) == sizeof(negativeZero));
        std::memcpy(&cell.coordinates[23], &negativeZero, sizeof(negativeZero));
        cell.distance[7] = 83;
        cell.nodalError[7] = .375;
        const auto packed = Payload::Encode(cell);
        CHECK(std::memcmp(&packed[23], &negativeZero, sizeof(negativeZero)) == 0);
        CHECK(packed[31] == 83);
        CHECK(packed[39] == .375);
        CHECK(packed[40] == .015625);
        O::MaterialCell restored;
        Payload::Decode(packed, restored);
        const auto roundTrip = Payload::Encode(restored);
        CHECK(std::memcmp(packed.data(), roundTrip.data(), sizeof(packed)) == 0);
        CHECK_THROWS(Payload::Decode(std::vector<double>{}, restored));
        CHECK_THROWS(Payload::Decode(std::vector<double>(42), restored));
    }
}

/// Mark only actual wall traces on a box collar. For the warped 3D case
/// first invert the given shear independently at each face node.
static void MarkWall(O::MaterialCell &cell, const G::tPoint &lo, const G::tPoint &hi, bool shear = false)
{
    const auto dim = cell.Geometry().GetCapabilities().dimension;
    cell.faces.wall = 0;
    for (int f = 0; f < G::Elem::Element{cell.type}.GetNumFaces(); ++f)
    {
        const auto face = cell.Face(f);
        G::tSmallCoords xyz = face.Geometry().Coordinates();
        if (shear)
            for (int i = 0; i < xyz.cols(); ++i)
                xyz(0, i) -= (xyz(1, i) - .5) * (xyz(2, i) - .5) / 8;
        bool on = false, within = true;
        for (int axis = 0; axis < dim; ++axis)
        {
            on |= (xyz.row(axis).array() == lo[axis]).all() || (xyz.row(axis).array() == hi[axis]).all();
            within &= xyz.row(axis).minCoeff() >= lo[axis] && xyz.row(axis).maxCoeff() <= hi[axis];
        }
        if (within && on)
            cell.faces.wall |= O::MaterialFaces::Bit(f);
    }
}

/// Small independent fixture/oracle, regenerated analytically on test ranks.
/// This intentionally global test vector is never used by the production
/// assembly. Only locally assigned records are submitted to SpatialOverlay.
static std::vector<O::MaterialCell> SquareCollar(uint32_t body, int x0, int x1, int y0, int y1,
                                                 int sx0, int sx1, int sy0, int sy1, int resolution)
{
    std::vector<O::MaterialCell> result;
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x)
        {
            if (x >= sx0 && x < sx1 && y >= sy0 && y < sy1)
                continue;
            const double h = 1. / resolution;
            const G::tPoint a{x * h, y * h, 0}, b{(x + 1) * h, y * h, 0};
            const G::tPoint c{(x + 1) * h, (y + 1) * h, 0}, d{x * h, (y + 1) * h, 0};
            result.push_back(Triangle(body, DNDS::index(result.size()), a, b, c));
            result.push_back(Triangle(body, DNDS::index(result.size()), a, c, d));
            for (size_t i = result.size() - 2; i < result.size(); ++i)
                MarkWall(result[i], {sx0 * h, sy0 * h, 0}, {sx1 * h, sy1 * h, 0});
        }
    return result;
}

static int Owner(const O::MaterialCell &cell, bool scattered)
{
    return scattered ? int((cell.persistentId + 3 * cell.body) % mpi.size) : int(cell.body % uint32_t(mpi.size));
}

static std::vector<O::MaterialCell> Owned(const std::vector<O::MaterialCell> &oracle, bool scattered)
{
    std::vector<O::MaterialCell> result;
    for (const auto &cell : oracle)
        if (Owner(cell, scattered) == mpi.rank)
            result.push_back(cell);
    return result;
}

static uint64_t Sum(uint64_t value)
{
    return DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(value, mpi.comm);
}

static std::vector<int> GlobalFixtureActivity(const O::Assembly<2> &assembly,
                                              const std::vector<O::MaterialCell> &oracle, bool scattered)
{
    std::vector<int> result(oracle.size(), 0);
    const auto read = assembly.ReadForegroundActive();
    size_t local = 0;
    for (size_t row = 0; row < oracle.size(); ++row)
        if (Owner(oracle[row], scattered) == mpi.rank)
            result[row] = read.View()(local++, 0);
    DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(DNDS::MPI::ContiguousView<int>{result.data(), result.size()}, mpi.comm);
    return result;
}

static std::vector<int> GlobalBGActivity(const O::Assembly<2> &assembly, unsigned level)
{
    const unsigned width = 1u << level;
    std::vector<int> result(size_t(width) * width, 0);
    const auto &tree = assembly.Overlay().Tree();
    const auto read = assembly.ReadBackgroundActive();
    const unsigned shift = tree.Topology().Height() - level;
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
    {
        const auto key = tree.OwnedNode(row);
        REQUIRE(key.level == level);
        result[size_t(key.anchor[0] >> shift) + size_t(width) * (key.anchor[1] >> shift)] = read.View()(size_t(row), 0);
    }
    DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(DNDS::MPI::ContiguousView<int>{result.data(), result.size()}, mpi.comm);
    return result;
}

TEST_CASE("Compact overlay matches both directions of an independent adaptive leaf enumeration")
{
    using Id = DNDS::index;
    using Key = D::DyadicNodeKey<2>;
    using Pair = std::pair<uint64_t, Id>;
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    // Represent the independent oracle in integer multiples of 1/256.
    // One level-two box splits into four. The padding includes exact ties.
    std::vector<Key> leaves;
    for (unsigned y = 0; y < 256; y += 64)
        for (unsigned x = 0; x < 256; x += 64)
        {
            const unsigned size = x == 64 && y == 64 ? 32 : 64;
            for (unsigned v = y; v < y + 64; v += size)
                for (unsigned u = x; u < x + 64; u += size)
                {
                    Key key;
                    key.anchor = {u, v};
                    key.level = size == 32 ? 3 : 2;
                    leaves.push_back(key);
                }
        }
    const auto complete = SquareCollar(0, 1, 3, 1, 3, 0, 0, 0, 0, 4);
    const O::RootGeometry<2> world({}, 8);
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 2, order);
        std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
        for (Id i = 0; i < tree.OwnedCount(); ++i)
            flags[size_t(i)] = tree.OwnedNode(i).anchor == std::array<uint32_t, 2>{64, 64};
        tree = tree.RefineOwned(flags);
        for (bool scattered : {false, true})
        {
            auto owned = Owned(complete, scattered);
            if (scattered)
                std::reverse(owned.begin(), owned.end());
            const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, owned, {.125}, 1, {}, {}, {}, 1);
            std::set<Pair> expected, reverse, actual, back;
            std::set<Id> imports;
            for (const auto &key : leaves)
            {
                const uint64_t code = tree.Codec().Interval(key).begin;
                const auto consumer = tree.Directory().Owner(code);
                const int size = 256 >> key.level;
                for (const auto &cell : complete)
                {
                    const Id id = cell.persistentId;
                    const int x = (1 + (id / 2) % 2) * 64, y = (1 + id / 4) * 64;
                    const int u = int(key.anchor[0]), v = int(key.anchor[1]);
                    if (x - 32 > u + size || x + 96 < u || y - 32 > v + size || y + 96 < v)
                        continue;
                    const auto producer = Owner(cell, scattered);
                    if (consumer == mpi.rank)
                    {
                        expected.emplace(code, id);
                        if (consumer != producer)
                            imports.insert(id);
                    }
                    if (producer == mpi.rank)
                        reverse.emplace(code, id);
                }
            }
            overlay.VisitSupport([&](Id leaf, Id h)
                                 {
                const auto code = tree.Codec().Interval(tree.OwnedNode(leaf)).begin;
                const auto cell = overlay.Cell(h);
                CHECK(actual.emplace(code, cell.persistentId).second);
                CHECK(overlay.Owner(h) == Owner(cell, scattered));
                CHECK((size_t(h) < owned.size()) == (overlay.Owner(h) == mpi.rank));
                CHECK(cell.nodalError == complete.at(size_t(cell.persistentId)).nodalError);
                CHECK(cell.distance == complete.at(size_t(cell.persistentId)).distance); });
            for (size_t row = 0; row < owned.size(); ++row)
                overlay.VisitOwnedHits(row, world, [&](const auto &hit)
                                       {
                    const auto code = tree.Codec().Interval(hit.key).begin;
                    CHECK(tree.Directory().Owner(code) == hit.owner);
                    CHECK(back.emplace(code, owned[row].persistentId).second); });
            CHECK(actual == expected);
            CHECK(back == reverse);
            const auto &count = overlay.Counters();
            CHECK(count.remoteGeometryReceivedRows == imports.size());
            CHECK(count.routeRequestRows == imports.size());
            CHECK(count.servedIncidences == expected.size());
            CHECK(count.requestedIncidences == reverse.size());
            CHECK(count.peakPendingRows <= 1);
            CHECK(count.peakReceivedRows <= 1);
            const auto assembly = O::Assembly<2>::Prepare(overlay, {{0}, 0, 0, 6});
            auto active = assembly.ReadForegroundActive();
            for (size_t row = 0; row < owned.size(); ++row)
                CHECK(active.View()(row, 0) == 1);
            for (Id row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto &stack = assembly.DistanceStack().at(size_t(row));
                REQUIRE(stack.size() == 1);
                const auto key = tree.OwnedNode(row);
                for (unsigned j = 0; j < 4; ++j)
                {
                    const int x = int(key.anchor[0]) + (j & 1 ? 256 >> key.level : 0);
                    const int y = int(key.anchor[1]) + (j & 2 ? 256 >> key.level : 0);
                    const auto &sample = stack.front().samples[j];
                    if (x < 64 || x > 192 || y < 64 || y > 192)
                    {
                        CHECK(sample.tag == O::DistanceTag::Exterior);
                        continue;
                    }
                    // Lower persistent ID wins both diagonal and intercell ties.
                    const int column = x > 128, line = y > 128;
                    const Id id = 4 * line + 2 * column + (y - line * 64 > x - column * 64);
                    CHECK(sample.donorId == id);
                    CHECK(sample.tag == O::DistanceTag::Finite);
                    CHECK(sample.nominal == x / 256.);
                    CHECK(sample.value.lower == doctest::Approx(x / 256. - .046875));
                    CHECK(sample.value.upper == doctest::Approx(x / 256. + .046875));
                }
            }
        }
    }
}

TEST_CASE("Competition requires a strict physical win over every reachable rival")
{
    using Risk = O::CompetitionRisk;
    std::vector<O::BodyDistanceStack<3>> stack(3);
    const auto fill = [&](uint32_t body, double distance)
    {
        stack[body].available = true;
        stack[body].body = body;
        for (auto &sample : stack[body].samples)
            sample = {O::DistanceTag::Finite, {distance, distance}, 0, distance};
    };
    G::ElementsGeometry::QueryBox box;
    box.upper[0] = .125;
    fill(0, .25);
    CHECK(O::AssessCompetition(stack, box, 0, {0}, {}) == Risk::None);
    fill(1, .625);
    CHECK(O::AssessCompetition(stack, box, 0, {0, 0}, {}) == Risk::Unknown);
    CHECK(O::AssessCompetition(stack, box, 0, {0, 0}, .125) == Risk::Near);
    CHECK(O::AssessCompetition(stack, box, 0, {.0625, .0625}, 0) == Risk::Near);
    CHECK(O::AssessCompetition(stack, box, 0, {.03125, .03125}, 0) == Risk::None);
    for (auto &sample : stack[1].samples)
        sample.value.lower -= .125;
    CHECK(O::AssessCompetition(stack, box, 0, {0, 0}, 0) == Risk::Near);
    fill(1, 2);
    fill(2, 1);
    for (auto &sample : stack[2].samples)
        sample.tag = O::DistanceTag::Exterior;
    CHECK(O::AssessCompetition(stack, box, 0, {0, 0, 0}, 0) == Risk::Unknown);
    stack[2].available = false;
    CHECK(O::AssessCompetition(stack, box, 0, {0, 0, 0}, 0) == Risk::None);
    stack[0].samples.back().value = {3, 3};
    CHECK(O::AssessCompetition(stack, box, 0, {0, 0, 0}, 0) == Risk::Unknown);
}

TEST_CASE("Competition suppression prevents foreign-only takeover across FG migration and BG refinement")
{
    using Mode = O::CompetitionMode;
    const auto ctx = R::CommunicationContext::Duplicate(mpi.comm);
    const auto oldTree = D::DistributedDyadicTree<2>::Uniform(ctx, 8, 4, D::SfcOrdering::Morton);
    const auto nextTree = D::DistributedDyadicTree<2>::Uniform(ctx, 8, 5, D::SfcOrdering::Hilbert);
    // Force a complete priority reversal on coincident material patches.
    // No bound on the next comparison is promised for this stress case.
    auto material = SquareCollar(0, 1, 7, 1, 7, 0, 0, 0, 0, 8);
    const auto other = SquareCollar(1, 1, 7, 1, 7, 0, 0, 0, 0, 8);
    material.insert(material.end(), other.begin(), other.end());
    const auto overlay = [&](const auto &tree, uint32_t winner, bool scattered)
    {
        auto local = Owned(material, scattered);
        for (auto &cell : local)
            cell.distance.fill(cell.body == winner ? 1. : 2.);
        return O::SpatialOverlay<2>::Build(tree, {}, std::move(local), {0, 0}, 1 + winner);
    };
    const auto old = overlay(oldTree, 0, false), next = overlay(nextTree, 1, true);
    O::AssemblyMargins margins{{0, 0}};
    margins.buildErodedPermission = false;
    CHECK(margins.handoff.mode == Mode::Disabled);
    const auto baseline = O::Assembly<2>::Prepare(old, margins);
    const auto unrestricted = O::Assembly<2>::Prepare(next, margins, {}, &baseline);
    CHECK(Sum(unrestricted.Counters().handoff.gainSites) == 0);
    const auto desired = GlobalFixtureActivity(unrestricted, material, true);
    CHECK(std::accumulate(desired.begin(), desired.end(), 0) == 72);
    CHECK(std::accumulate(desired.begin(), desired.begin() + 72, 0) == 0);
    const auto original = GlobalBGActivity(baseline, 4);
    CHECK(std::accumulate(original.begin(), original.end(), 0) == 112);
    // Unavailable BG forces every gain to defer. Only the rows of body 1
    // were deferred in the previous epoch. Reorder the material cells
    // across ranks while joining by identity.
    {
        const auto uniform = [](size_t n, uint8_t value)
        {
            return R::BuildArrayRows<uint8_t>(n, [](size_t)
                                              { return 1; }, [&](size_t, auto row)
                                              { row[0] = value; }, 1);
        };
        const auto inactive = uniform(old.Owned().size(), 0);
        const auto unavailable = uniform(oldTree.OwnedCount(), 0);
        auto gains = uniform(next.Owned().size(), 1);
        std::vector<size_t> prior, repeated;
        for (size_t row = 0; row < old.Owned().size(); ++row)
            if (old.Owned()[row].body == 1)
                prior.push_back(row);
        O::HandoffCounters counts;
        O::HandoffSettings observe;
        observe.mode = Mode::Observe;
        CHECK_NOTHROW(O::HandoffDetail::ValidateIdentities(ctx, old.Owned()));
        std::vector<O::MaterialCell> duplicate(old.Owned().begin(), old.Owned().end());
        if (mpi.rank == mpi.size - 1)
            duplicate.push_back(material.front());
        CHECK_THROWS(O::HandoffDetail::ValidateIdentities(ctx, duplicate));
        std::vector<O::MaterialCell> changed(next.Owned().begin(), next.Owned().end());
        for (auto &cell : changed)
            if (cell.body == 0 && cell.persistentId == 0)
                cell.persistentId = INT64_MAX;
        const auto invalid = O::SpatialOverlay<2>::Build(nextTree, {}, std::move(changed), {0, 0}, 3);
        CHECK_THROWS(O::FilterForegroundGains(old, inactive, unavailable, invalid, gains, observe, counts));
        auto held = O::FilterForegroundGains(old, inactive, unavailable, next, gains, observe, counts,
                                             O::ForegroundDeferralHistory{prior, repeated});
        CHECK(Sum(held.size()) == 144);
        CHECK(Sum(repeated.size()) == 72);
        CHECK(std::is_sorted(repeated.begin(), repeated.end()));
        for (size_t row : repeated)
            CHECK(next.Owned().at(row).body == 1);
        for (size_t row : prior)
            CHECK(inactive.Read().View()(row, 0) == 0);
    }
    for (auto mode : {Mode::Observe, Mode::Suppress})
    {
        margins.handoff.mode = mode;
        const bool protect = mode == Mode::Suppress;
        const auto first = O::Assembly<2>::Prepare(old, margins);
        const auto &initial = first.Counters();
        CHECK(Sum(initial.handoff.atRiskBackground) == 144);
        CHECK(Sum(initial.handoff.missingBounds) == 144);
        CHECK(Sum(initial.handoff.suppressedBackground) == (protect ? 144 : 0));
        CHECK(Sum(initial.activeBackground) == (protect ? 256 : 112));
        CHECK(GlobalFixtureActivity(first, material, false) == GlobalFixtureActivity(baseline, material, false));
        if (!protect)
            CHECK(GlobalBGActivity(first, 4) == original);
        const auto takeover = O::Assembly<2>::Prepare(next, margins, {}, &first);
        const auto &counts = takeover.Counters().handoff;
        CHECK(Sum(counts.proposedForeground) == 72);
        CHECK(Sum(counts.gainSites) == 288);
        CHECK(Sum(counts.unsupportedSites) == (protect ? 0 : 288));
        CHECK(Sum(counts.deferredForeground) == (protect ? 0 : 72));
        CHECK(takeover.DeferredForegroundRows().size() == counts.deferredForeground);
        for (size_t row : takeover.DeferredForegroundRows())
            CHECK(takeover.Overlay().Owned().at(row).body == 1);
        if (mpi.size > 1)
            CHECK(Sum(counts.remoteLeaves) > 0);
        CHECK(Sum(takeover.Counters().activeForeground) == (protect ? 72 : 0));
        CHECK(Sum(takeover.Counters().activeBackground) == 1024);
        // With observation only, the rejected gains cannot certify new
        // holes. A retry can use the now-open BG, never a same-step gain.
        const auto retry = O::Assembly<2>::Prepare(next, margins, {}, &takeover);
        CHECK(Sum(retry.Counters().handoff.proposedForeground) == (protect ? 0 : 72));
        CHECK(Sum(retry.Counters().handoff.deferredForeground) == 0);
        CHECK(retry.DeferredForegroundRows().empty());
        CHECK(retry.RepeatedDeferralRows().empty());
        CHECK(GlobalFixtureActivity(retry, material, true) == desired);
        CHECK(Sum(first.Counters().activeBackground) == (protect ? 256 : 112));
    }
    margins.handoff.nextGapError = -1;
    CHECK_THROWS(O::Assembly<2>::Prepare(old, margins));
    margins.handoff.nextGapError = 0;
    if (mpi.size > 1)
    {
        margins.handoff.mode = mpi.rank ? Mode::Observe : Mode::Suppress;
        CHECK_THROWS(O::Assembly<2>::Prepare(old, margins));
    }
}

TEST_CASE("Competition defers the whole FG gain for one unsupported site away from its center")
{
    const auto ctx = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(ctx, 8, 4, D::SfcOrdering::Hilbert);
    const auto tri = Triangle(0, 10, {.125, .125, 0}, {.875, .125, 0}, {.125, .875, 0});
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned({tri}, false), {0}, 1);
    const auto rows = overlay.Owned().size();
    const auto uniform = [](size_t n, uint8_t value)
    {
        return R::BuildArrayRows<uint8_t>(n, [](size_t)
                                          { return size_t(1); }, [&](size_t, auto out)
                                          { out[0] = value; }, 1);
    };
    const auto from = uniform(rows, 0);
    O::HandoffSettings settings;
    settings.mode = O::CompetitionMode::Observe;
    auto check = [&](const G::tPoint &point, bool single, uint64_t expected)
    {
        auto bg = uniform(size_t(tree.OwnedCount()), 1);
        {
            auto write = bg.Write();
            for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                const double x = key.anchor[0] / 256., y = key.anchor[1] / 256.;
                if (x <= point[0] && point[0] <= x + 1. / 16 && y <= point[1] && point[1] <= y + 1. / 16)
                    if (!single || (x == point[0] && y == point[1]))
                        write.View()(row, 0) = 0;
            }
        }
        auto proposed = uniform(rows, 1);
        O::HandoffCounters counts;
        O::FilterForegroundGains(overlay, from, bg, overlay, proposed, settings, counts);
        CHECK(Sum(counts.gainSites) == (settings.additionalSites ? 5 : 4));
        CHECK(Sum(counts.unsupportedSites) == expected);
        CHECK(Sum(counts.deferredForeground) == expected);
        if (rows)
            CHECK(proposed.Read().View()(0, 0) == 1 - expected);
    };
    // Center (.375,.375) stays supported. At a vertex any of the four
    // closed incident leaves suffices, even across a partition boundary.
    check({.625, .25, 0}, true, 0);
    check({.625, .25, 0}, false, 1);
    const auto extra = [](G::tPoint point)
    {
        return [point](const O::MaterialCell &)
        { return std::vector<G::ElementsGeometry::GeometryPoint>{G::ElementsGeometry::GeometryPoint::FromCoordinates(point)}; };
    };
    settings.additionalSites = extra({.75, .1875, 0});
    check({.75, .1875, 0}, false, 1);
    settings.additionalSites = extra({.875, .875, 0});
    CHECK_THROWS(check({.625, .25, 0}, false, 1));
}

TEST_CASE("Competition and minimum lifetime never suppress solid-only holes")
{
    const auto ctx = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(ctx, 8, 4, D::SfcOrdering::Hilbert);
    auto material = SquareCollar(0, 1, 7, 1, 7, 3, 5, 3, 5, 8);
    const auto other = SquareCollar(1, 1, 7, 1, 7, 0, 0, 0, 0, 8);
    material.insert(material.end(), other.begin(), other.end());
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(material, true), {0, 0}, 1);
    O::AssemblyMargins margins{{0, 0}};
    margins.backgroundMinActiveIntervals = 4;
    margins.handoff.mode = O::CompetitionMode::Suppress;
    const auto assembly = O::Assembly<2>::Prepare(overlay, margins);
    CHECK(Sum(assembly.Counters().handoff.suppressedBackground) > 0);
    const auto bg = GlobalBGActivity(assembly, 4);
    for (unsigned y = 0; y < 16; ++y)
        for (unsigned x = 0; x < 16; ++x)
            CHECK(bg[y * 16 + x] == !(x >= 6 && x < 10 && y >= 6 && y < 10));
}

TEST_CASE("Corner plurality separates nominal priority from error and handles tags and reservations")
{
    std::map<uint32_t, O::BodyDistanceStack<2>> stack;
    stack[4].available = stack[9].available = true;
    for (unsigned corner = 0; corner < 4; ++corner)
    {
        // Three corners prefer body 9, even though one large negative score
        // would make averaging prefer body 4. Error upper bounds also favor 4.
        stack[4].samples[corner] = {O::DistanceTag::Finite, {-101, 0}, 0, corner ? 0. : -100.};
        stack[9].samples[corner] = {O::DistanceTag::Finite, {-1000, 1000}, 1, -1.};
    }
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == 9);
    stack[4].samples[1].nominal = -1;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == 4); // point tie, then vote tie
    for (unsigned corner = 0; corner < 4; ++corner)
    {
        stack[4].samples[corner] = {O::DistanceTag::Finite, {-100, 100}, 0, corner < 2 ? -1. : 10.};
        stack[9].samples[corner] = {O::DistanceTag::Finite, {-1000, 1000}, 1, 0};
    }
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == 9); // tied votes; finite means decide
    stack[4].samples[2].nominal = stack[4].samples[3].nominal = 1;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == 4); // equal means; stable body identity
    for (auto &[body, data] : stack)
        for (auto &sample : data.samples)
            sample.tag = body == 4 ? O::DistanceTag::Exterior : O::DistanceTag::Unresolved;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == 4); // all abstain
    stack[4].available = false;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == 9); // sole support
    stack[4].reserved = true;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == 4);
    stack[9].reserved = true;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == O::Assembly<2>::MultiplyReserved);
    stack.clear();
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == O::Assembly<2>::BackgroundOnly);
    std::map<uint32_t, O::BodyDistanceStack<3>> octants;
    octants[0].available = octants[1].available = true;
    for (unsigned corner = 0; corner < 8; ++corner)
    {
        octants[0].samples[corner] = {O::DistanceTag::Finite, {}, 0, 0};
        octants[1].samples[corner] = {O::DistanceTag::Finite, {}, 1, corner < 5 ? -1. : 1.};
    }
    CHECK(O::Assembly<3>::BaseLabelFromCornerVotes(octants) == 1);
}

TEST_CASE("Physical gap labels and FG masks do not depend on logical tree address depth")
{
    auto oracle = SquareCollar(0, 0, 8, 0, 8, 9, 10, 9, 10, 8);
    const auto other = SquareCollar(1, 0, 8, 0, 8, 9, 10, 9, 10, 8);
    oracle.insert(oracle.end(), other.begin(), other.end());
    for (auto &cell : oracle)
    {
        for (int node = 0; node < 3; ++node)
            cell.distance[size_t(node)] = cell.body ? 1 - cell.coordinates[size_t(3 * node)] : cell.coordinates[size_t(3 * node)];
        cell.interpolationError = cell.body ? 0 : 2;
    }
    std::vector<int> previousFG, previousBG;
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (unsigned height : {3u, 7u, 30u})
        {
            auto context = R::CommunicationContext::Duplicate(mpi.comm);
            const auto tree = D::DistributedDyadicTree<2>::Uniform(context, height, 3, order);
            const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(oracle, true), {0, 0}, 1);
            const auto assembly = O::Assembly<2>::Prepare(overlay, {{0, 0}, 0, 1. / 32, 6, O::ForegroundPolicy::Staircase});
            const auto base = assembly.ReadBasePermission(), permission = assembly.ReadPermission();
            for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            {
                const unsigned x = tree.OwnedNode(row).anchor[0] >> (height - 3);
                CHECK(base.View()(size_t(row), 0) == (x <= 3 ? 0 : 1));
                CHECK(permission.View()(size_t(row), 0) == (x == 3 || x == 4 ? -1 : x <= 3 ? 0
                                                                                           : 1));
            }
            CHECK(Sum(assembly.Counters().gapCandidatePairs) ==
                  Sum(assembly.Counters().gapPairs + assembly.Counters().gapDistanceRejects));
            if (height == 3)
                CHECK(Sum(assembly.Counters().gapDistanceRejects) > 0);
            const auto fg = GlobalFixtureActivity(assembly, oracle, true), bg = GlobalBGActivity(assembly, 3);
            if (!previousFG.empty())
            {
                CHECK(fg == previousFG);
                CHECK(bg == previousBG);
            }
            previousFG = fg;
            previousBG = bg;
        }
}

TEST_CASE("BG moderator preserves an isolated FG including its far boundary and removes solid interior BG")
{
    const auto oracle = SquareCollar(0, 1, 7, 1, 7, 3, 5, 3, 5, 8);
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        auto context = R::CommunicationContext::Duplicate(mpi.comm);
        const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 4, order);
        const O::AssemblyMargins margins{{1. / 128}, 1. / 256, 1. / 64, 6, O::ForegroundPolicy::Staircase};
        const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(oracle, false), {margins.SupportRadius(0)}, 1);
        std::map<std::pair<int, DNDS::index>, DNDS::index> uniqueGeometry;
        overlay.VisitSupport([&](DNDS::index leaf, DNDS::index h)
                             {
            const auto key = std::make_pair(overlay.Owner(h), overlay.OwnerRow(h));
            CHECK(uniqueGeometry.emplace(key, h).first->second == h);
            CHECK(overlay.Cell(h).persistentId == key.second);
            if (key.first == mpi.rank) CHECK(h == key.second);
            CHECK(leaf >= 0); });
        const auto &stats = overlay.Counters();
        CHECK(stats.routeRequestRows == stats.remoteGeometryReceivedRows);
        CHECK(stats.boundsBytes == overlay.HandleCount() * sizeof(DNDS::Geom::ElementsGeometry::QueryBox));
        CHECK(stats.incidenceBytes == (size_t(tree.OwnedCount()) + 1) * sizeof(size_t) +
                                          stats.servedIncidences * sizeof(DNDS::index));
        CHECK(stats.TableBytes() == stats.boundsBytes + stats.incidenceBytes + stats.importedBytes + stats.reverseBytes);
        // Credit limits split the source across batches. Exhaustion on
        // just the largest rank must reject coherently and permit retry.
        const uint64_t peak = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(stats.TableBytes(), mpi.comm);
        auto capped = [&](uint64_t bytes)
        {
            return O::SpatialOverlay<2>::Build(tree, {}, Owned(oracle, false), {margins.SupportRadius(0)},
                                               1, {}, {}, {}, 3, bytes);
        };
        CHECK_THROWS(capped(peak - 1));
        CHECK(capped(peak).Counters().TableBytes() == stats.TableBytes());
        CHECK(overlay.HandleCount() == overlay.Owned().size() + overlay.Counters().remoteGeometryReceivedRows);
        CHECK(uniqueGeometry.size() == overlay.Counters().uniqueSupportGeometry);
        CHECK(Sum(uint64_t(uniqueGeometry.size())) < Sum(overlay.Counters().servedIncidences));
        if (mpi.size > 1)
            CHECK(Sum(overlay.Counters().geometrySentBytes) < Sum(overlay.Counters().remoteRequestedIncidences) * 41 * sizeof(DNDS::real));
        const auto assembly = O::Assembly<2>::Prepare(overlay, margins);
        const auto fg = GlobalFixtureActivity(assembly, oracle, false);
        for (size_t row = 0; row < oracle.size(); ++row)
            CHECK(fg[row] == 1);
        const auto bg = GlobalBGActivity(assembly, 4);
        for (unsigned y = 0; y < 16; ++y)
            for (unsigned x = 0; x < 16; ++x)
                CHECK(bg[x + 16 * y] == int(!(x >= 3 && x <= 12 && y >= 3 && y <= 12)));
        CHECK(Sum(assembly.Counters().activeForeground) == 64);
        CHECK(Sum(assembly.Counters().activeBackground) == 156);
        // A wider complete search contains extra cells, but cannot change the
        // exact coverage or FG decisions. Exercise strict box rejection while
        // retaining every actual closed contact with the padded query.
        const auto wideOverlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(oracle, false), {.125}, 3);
        const auto wideAssembly = O::Assembly<2>::Prepare(wideOverlay, margins, {}, &assembly);
        CHECK(wideAssembly.Counters().gapLayoutReused);
        CHECK(Sum(wideAssembly.Counters().reusedCornerSamples) > 0);
        CHECK(Sum(wideAssembly.Counters().activeSentBytes) == 4 * Sum(wideOverlay.Counters().remoteGeometrySentRows));
        auto changedGap = margins;
        changedGap.clearance *= 2;
        CHECK_FALSE(O::Assembly<2>::Prepare(wideOverlay, changedGap, {}, &wideAssembly).Counters().gapLayoutReused);
        CHECK(Sum(wideAssembly.Counters().frontierRejects) > 0);
        CHECK(GlobalFixtureActivity(wideAssembly, oracle, false) == fg);
        CHECK(GlobalBGActivity(wideAssembly, 4) == bg);
        CHECK(Sum(assembly.Counters().gapErasedLeaves) == 0);
        CHECK(Sum(overlay.Counters().geometrySentBytes) == Sum(overlay.Counters().geometryReceivedBytes));
        CHECK(Sum(overlay.Counters().headers.sentBytes) == Sum(overlay.Counters().headers.receivedBytes));
        CHECK(Sum(assembly.Counters().voteSentBytes) == Sum(assembly.Counters().voteReceivedBytes));
        CHECK(Sum(assembly.Counters().activeSentBytes) == Sum(assembly.Counters().activeReceivedBytes));
        for (const auto &stack : assembly.DistanceStack())
            for (const auto &body : stack)
                for (const auto &sample : body.samples)
                    if (sample.tag == O::DistanceTag::Finite)
                        CHECK(sample.value.upper - sample.value.lower >= .09375);
        auto bad = margins;
        bad.displacement[0] = .125;
        CHECK_THROWS(O::Assembly<2>::Prepare(overlay, bad));
        CHECK(Sum(assembly.Counters().activeBackground) == 156);
    }
}

TEST_CASE("BG minimum active lifetime follows committed geometric leaves and never delays exposure")
{
    O::AssemblyMargins margins{{0}, 0, 0, 6};
    CHECK(margins.foregroundPolicy == O::ForegroundPolicy::SharedQ1Boundary);
    CHECK(margins.backgroundMinActiveIntervals == 0);
    margins.backgroundMinActiveIntervals = 2;
    auto ctx = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<2>::Uniform(ctx, 5, 2, D::SfcOrdering::Hilbert);
    const auto material = Owned(SquareCollar(0, 0, 4, 0, 4, 1, 3, 1, 3, 4), true);
    auto assemble = [&](const auto &bg, bool present, const O::Assembly<2> *previous)
    {
        return O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(bg, {},
                                                                   present ? material : std::vector<O::MaterialCell>{}, {margins.SupportRadius(0)}, 1),
                                       margins, {}, previous);
    };
    const auto initial = assemble(tree, true, nullptr);
    CHECK(Sum(initial.Counters().activeBackground) == 0);
    const auto exposed = assemble(tree, false, &initial);
    CHECK(Sum(exposed.Counters().activeBackground) == 16);

    // Concentrate the previously split SFC range on the last rank.
    std::vector<uint64_t> cuts(size_t(mpi.size) + 1, 0);
    cuts.back() = tree.Topology().RootEnd();
    const auto moved = tree.Repartition(cuts);
    const auto held = assemble(moved, true, &exposed);
    CHECK(Sum(held.Counters().heldActiveBackground) == 12);
    CHECK(Sum(held.Counters().activeBackground) == 12); // central four leaves are certified solid
    for (DNDS::index i = 0; i < moved.OwnedCount(); ++i)
    {
        CHECK(held.ReadGeometricWitness().View()(i, 0) == 0);
        const auto anchor = moved.OwnedNode(i).anchor;
        const bool active = anchor[0] < 8 || anchor[0] >= 24 || anchor[1] < 8 || anchor[1] >= 24;
        CHECK(held.ReadHoleWitness().View()(i, 0) == (active ? -1 : 0));
        CHECK(held.ReadBackgroundAge().View()(i, 0) == (active ? 2 : 0));
    }
    const auto retry = assemble(moved, true, &exposed);
    CHECK(Sum(retry.Counters().heldActiveBackground) == 12);
    const auto mature = assemble(moved, true, &held);
    CHECK(Sum(mature.Counters().activeBackground) == 0);
    margins.backgroundMinActiveIntervals = 4;
    margins.buildErodedPermission = false;
    auto prior = exposed;
    for (uint32_t step = 1; step <= 4; ++step)
    {
        auto next = assemble(moved, true, &prior);
        CHECK_FALSE(next.HasPermission());
        CHECK_THROWS(next.ReadPermission());
        CHECK(next.Counters().gapPairs == 0);
        CHECK(next.Counters().gapSentBytes == 0);
        CHECK(Sum(next.Counters().heldActiveBackground) == (step < 4 ? 12 : 0));
        prior = next;
    }
    const auto lost = assemble(moved, false, &prior);
    for (DNDS::index row = 0; row < moved.OwnedCount(); ++row)
        CHECK(lost.ReadBackgroundAge().View()(row, 0) == 1);
    margins.backgroundMinActiveIntervals = 0;
    const auto immediate = assemble(moved, true, &lost);
    CHECK(Sum(immediate.Counters().activeBackground) == 0);
    CHECK_THROWS(immediate.ReadBackgroundAge());
    margins.backgroundMinActiveIntervals = 2;
    margins.buildErodedPermission = true;
    CHECK(assemble(moved, true, &immediate).HasPermission());
    CHECK(Sum(assemble(moved, false, &mature).Counters().activeBackground) == 16);

    std::vector<uint8_t> refine(size_t(moved.OwnedCount()));
    for (DNDS::index row = 0; row < moved.OwnedCount(); ++row)
        refine[size_t(row)] = moved.OwnedNode(row).anchor[0] == 24 && moved.OwnedNode(row).anchor[1] == 24;
    const auto split = moved.RefineOwned(refine);
    const auto adapted = assemble(split, true, &exposed);
    CHECK(Sum(adapted.Counters().activeBackground) == 11); // four new child keys start with geometric holes
    for (DNDS::index row = 0; row < split.OwnedCount(); ++row)
        if (split.OwnedNode(row).level == 3)
            CHECK(adapted.ReadBackgroundActive().View()(row, 0) == 0);
}

TEST_CASE("Distance samples retain exact nonunit BG coordinates through FG interpolation")
{
    using Exact = boost::multiprecision::cpp_rational;
    namespace Q = G::ElementsGeometry;
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 3, D::SfcOrdering::Morton);
    C::CartesianRoot<2> root;
    root.side = .1;
    root.origin = {.3, .3};
    auto cell = Triangle(0, 0, {.3125, .3125, 0}, {.375, .3125, 0}, {.3125, .375, 0});
    cell.nodalError.fill(0);
    cell.interpolationError = 0;
    for (int node = 0; node < 3; ++node)
        cell.distance[size_t(node)] = cell.coordinates[size_t(3 * node)];
    const std::vector<O::MaterialCell> owned = mpi.rank == 0 ? std::vector<O::MaterialCell>{cell} : std::vector<O::MaterialCell>{};
    const auto overlay = O::SpatialOverlay<2>::Build(tree, root, owned, {0}, 1);
    const auto assembly = O::Assembly<2>::Prepare(overlay, {{0}, 0, 0, 6});
    const O::RootGeometry<2> world(root, tree.Topology().Height());
    CHECK_FALSE(world.IsUnitFrame());
    uint64_t finite = 0, distinguished = 0;
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
    {
        const auto key = tree.OwnedNode(row);
        for (const auto &body : assembly.DistanceStack()[size_t(row)])
            for (unsigned sample = 0; sample < body.samples.size(); ++sample)
            {
                if (body.samples[sample].tag != O::DistanceTag::Finite)
                    continue;
                ++finite;
                Exact normalized = key.anchor[0];
                if (sample == 4)
                    normalized += Exact(tree.Topology().Side(key)) / 2;
                else if (sample & 1u)
                    normalized += tree.Topology().Side(key);
                normalized /= tree.Topology().LatticeSize();
                const Exact expected = Exact(.3) + Exact(.1) * normalized;
                const auto &value = body.samples[sample].value;
                CHECK(bool(Exact(value.lower) <= expected));
                CHECK(bool(expected <= Exact(value.upper)));
                // Deliberate negative control: interpolation at a rounded BG
                // point need not enclose the true field at the original point.
                const auto rounded = cell.Geometry().PointCell(world.Sample(key, sample));
                if (rounded.Contained())
                {
                    const auto previous = Q::InterpolateScalar(rounded, cell.distance.data(), cell.nodalError.data(), 3, 0);
                    distinguished += Exact(previous.lower) > expected || Exact(previous.upper) < expected;
                }
                const auto encoded = world.ExactSample(key, sample).CanonicalEncoding();
                CHECK(encoded.substr(0, encoded.find('\n')) == expected.str());
            }
    }
    CHECK(Sum(finite) > 0);
    CHECK(Sum(distinguished) > 0);
}

TEST_CASE("Mixed planar Quad4 and Tri3 collars retain exact distributed BG cover decisions")
{
    const auto triangles = SquareCollar(0, 1, 7, 1, 7, 3, 5, 3, 5, 8);
    std::vector<O::MaterialCell> mixed;
    for (size_t pair = 0; pair < triangles.size(); pair += 2)
    {
        if ((pair / 2) % 2)
        {
            mixed.push_back(triangles[pair]);
            mixed.back().persistentId = DNDS::index(mixed.size() - 1);
            mixed.push_back(triangles[pair + 1]);
            mixed.back().persistentId = DNDS::index(mixed.size() - 1);
            continue;
        }
        auto quad = triangles[pair];
        quad.type = G::Elem::Quad4;
        quad.persistentId = DNDS::index(mixed.size());
        for (int axis = 0; axis < 3; ++axis)
            quad.coordinates[size_t(9 + axis)] = triangles[pair + 1].coordinates[size_t(6 + axis)];
        quad.distance[3] = triangles[pair + 1].distance[2];
        quad.nodalError[3] = triangles[pair + 1].nodalError[2];
        MarkWall(quad, {.375, .375, 0}, {.625, .625, 0});
        mixed.push_back(quad);
    }
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (bool scattered : {false, true})
        {
            const auto context = R::CommunicationContext::Duplicate(mpi.comm);
            const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 4, order);
            const O::AssemblyMargins margins{{1. / 128}, 1. / 256, 1. / 64, 6};
            const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(mixed, scattered), {margins.SupportRadius(0)}, 1);
            const auto assembly = O::Assembly<2>::Prepare(overlay, margins);
            const auto foreground = GlobalFixtureActivity(assembly, mixed, scattered);
            for (size_t row = 0; row < mixed.size(); ++row)
                CHECK(foreground[row] == 1);
            const auto background = GlobalBGActivity(assembly, 4);
            for (unsigned y = 0; y < 16; ++y)
                for (unsigned x = 0; x < 16; ++x)
                    CHECK(background[x + 16 * y] == int(!(x >= 3 && x <= 12 && y >= 3 && y <= 12)));
            CHECK(Sum(assembly.Counters().activeBackground) == 156);
        }
}

static bool ContainsTranslated(const O::MaterialCell &cell, G::tPoint point, const G::tPoint &translation)
{
    point -= translation;
    const auto coords = cell.Geometry().Coordinates();
    // This independent cross-product oracle uses only dyadic inputs, whose
    // products fit exactly in binary64 for this finite test fixture.
    auto cross = [](const G::tPoint &a, const G::tPoint &b, const G::tPoint &p)
    { return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]); };
    const double a = cross(coords.col(0), coords.col(1), point);
    const double b = cross(coords.col(1), coords.col(2), point);
    const double c = cross(coords.col(2), coords.col(0), point);
    return (a >= 0 && b >= 0 && c >= 0) || (a <= 0 && b <= 0 && c <= 0);
}

TEST_CASE("Near-contact assembly is partition independent with a simultaneous BG gap and fixed-mask translations")
{
    for (auto policy : {O::ForegroundPolicy::Staircase, O::ForegroundPolicy::SharedQ1Nodes, O::ForegroundPolicy::SharedQ1Boundary})
    {
        auto oracle = SquareCollar(0, 2, 10, 4, 12, 4, 8, 6, 10, 16);
        const auto other = SquareCollar(1, 6, 14, 4, 12, 8, 12, 6, 10, 16);
        oracle.insert(oracle.end(), other.begin(), other.end());
        std::vector<int> referenceFG, referenceBG;
        const O::AssemblyMargins margins{{1. / 256, 1. / 256}, 1. / 512, 1. / 128, 6, policy};
        for (bool scattered : {false, true})
        {
            auto context = R::CommunicationContext::Duplicate(mpi.comm);
            const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 5,
                                                                   scattered ? D::SfcOrdering::Hilbert : D::SfcOrdering::Morton);
            const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(oracle, scattered),
                                                             {margins.SupportRadius(0), margins.SupportRadius(1)}, 2);
            const auto assembly = O::Assembly<2>::Prepare(overlay, margins);
            const auto fg = GlobalFixtureActivity(assembly, oracle, scattered), bg = GlobalBGActivity(assembly, 5);
            if (scattered)
            {
                CHECK(fg == referenceFG);
                CHECK(bg == referenceBG);
            }
            else
            {
                referenceFG = fg;
                referenceBG = bg;
            }
            CHECK(Sum(assembly.Counters().activeForeground) > 0);
            CHECK(Sum(assembly.Counters().activeForeground) < 192);
            CHECK(Sum(assembly.Counters().gapErasedLeaves) > 0);
            // All selected boxes, expanded by each forward motion budget, have
            // strict clearance from the other FG. Also exclude the foreign solid.
            for (size_t a = 0; a < oracle.size(); ++a)
                if (fg[a])
                    for (size_t b = 0; b < oracle.size(); ++b)
                        if (oracle[a].body != oracle[b].body && fg[b])
                        {
                            const auto aa = O::RootGeometry<2>::Expand(oracle[a].Geometry().Bounds(), margins.displacement[oracle[a].body]);
                            const auto bb = O::RootGeometry<2>::Expand(oracle[b].Geometry().Bounds(), margins.displacement[oracle[b].body]);
                            const double gap = std::max({aa.lower[0] - bb.upper[0], bb.lower[0] - aa.upper[0], aa.lower[1] - bb.upper[1], bb.lower[1] - aa.upper[1]});
                            CHECK(gap > margins.clearance);
                        }
            for (size_t a = 0; a < oracle.size(); ++a)
                if (fg[a])
                {
                    const auto aa = O::RootGeometry<2>::Expand(oracle[a].Geometry().Bounds(), 2. / 256);
                    const double left = oracle[a].body ? .25 : .5;
                    CHECK((aa.upper[0] < left || aa.lower[0] > left + .25 ||
                           aa.upper[1] < .375 || aa.lower[1] > .625));
                }
            // Sample three admitted translations with the exact same masks. Solid
            // points are excluded by the represented translated solid, not by phi.
            for (int phase : {-1, 0, 1})
                for (int y = 1; y < 64; ++y)
                    for (int x = 1; x < 64; ++x)
                    {
                        const G::tPoint point{double(x) / 64, double(y) / 64, 0};
                        const double delta = phase / 256.;
                        const bool solid = point[1] >= .375 && point[1] <= .625 &&
                                           ((point[0] >= .25 + delta && point[0] <= .5 + delta) ||
                                            (point[0] >= .5 - delta && point[0] <= .75 - delta));
                        bool foreground = false;
                        for (size_t row = 0; row < oracle.size(); ++row)
                        {
                            if (!fg[row])
                                continue;
                            const G::tPoint translation{(oracle[row].body ? -1 : 1) * phase / 256., 0, 0};
                            if (ContainsTranslated(oracle[row], point, translation))
                            {
                                foreground |= fg[row] != 0;
                            }
                        }
                        const bool background = bg[size_t(x / 2) + 32 * size_t(y / 2)] != 0;
                        CHECK((solid || foreground || background));
                    }
        }
    }
}

TEST_CASE("Three-dimensional volume support and empty domains use the same complete protocol")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 6, 3, D::SfcOrdering::Hilbert);
    std::vector<O::MaterialCell> owned;
    std::array<int, 3> permutation{0, 1, 2};
    DNDS::index id = 0;
    do
    {
        O::MaterialCell cell;
        cell.type = G::Elem::Tet4;
        cell.persistentId = id++;
        Eigen::Map<G::tSmallCoords> coords(cell.coordinates.data(), 3, 4);
        coords.col(0).setConstant(.25);
        coords.col(1) = coords.col(0);
        coords(permutation[0], 1) = .75;
        coords.col(2) = coords.col(1);
        coords(permutation[1], 2) = .75;
        coords.col(3).setConstant(.75);
        if ((coords.col(1) - coords.col(0)).cross(coords.col(2) - coords.col(0)).dot(coords.col(3) - coords.col(0)) < 0)
            coords.col(1).swap(coords.col(2));
        if (cell.persistentId % mpi.size == mpi.rank)
            owned.push_back(cell);
    } while (std::next_permutation(permutation.begin(), permutation.end()));
    const O::AssemblyMargins margins{{1. / 256}, 1. / 256, 1. / 128, 6, O::ForegroundPolicy::Staircase};
    const auto overlay = O::SpatialOverlay<3>::Build(tree, {}, owned, {margins.SupportRadius(0)}, 3);
    const auto assembly = O::Assembly<3>::Prepare(overlay, margins);
    CHECK(Sum(assembly.Counters().activeForeground) == 6);
    CHECK(Sum(assembly.Counters().activeBackground) == 512 - 8);
    auto nodeMargins = margins;
    nodeMargins.foregroundPolicy = O::ForegroundPolicy::SharedQ1Nodes;
    const auto nodeOverlay = O::SpatialOverlay<3>::Build(tree, {}, owned, {nodeMargins.SupportRadius(0)}, 5);
    const auto nodeAssembly = O::Assembly<3>::Prepare(nodeOverlay, nodeMargins);
    CHECK(Sum(nodeAssembly.Counters().activeForeground) == 6);
    CHECK(Sum(nodeAssembly.Counters().activeBackground) == 512 - 8);
    auto boundaryMargins = nodeMargins;
    boundaryMargins.foregroundPolicy = O::ForegroundPolicy::SharedQ1Boundary;
    const auto boundaryAssembly = O::Assembly<3>::Prepare(nodeOverlay, boundaryMargins);
    CHECK(Sum(boundaryAssembly.Counters().activeForeground) == 6);
    CHECK(Sum(boundaryAssembly.Counters().activeBackground) == 512 - 8);
    // Independent fully finite field fixture for the 3D node/gradient branch.
    // Both guards compete; a constant common gap admits only body zero.
    auto pair = owned;
    for (auto cell : owned)
    {
        cell.body = 1;
        pair.push_back(cell);
    }
    // Same tetrahedra on both bodies. A finite, well-separated pair
    // permits the eight interior holes. Without a next-selection bound
    // all eight are held open, including for a later winner reversal.
    {
        auto policy = boundaryMargins;
        policy.displacement.push_back(1. / 256);
        policy.handoff.mode = O::CompetitionMode::Suppress;
        auto make = [&](uint32_t winner)
        {
            auto material = pair;
            for (auto &cell : material)
                cell.distance.fill(cell.body == winner ? .25 : 1.);
            return O::SpatialOverlay<3>::Build(tree, {}, std::move(material),
                                               {policy.SupportRadius(0), policy.SupportRadius(1)}, 10 + winner);
        };
        const auto initial = make(0);
        policy.handoff.nextGapError = 0;
        const auto stable = O::Assembly<3>::Prepare(initial, policy);
        CHECK(Sum(stable.Counters().activeBackground) == 504);
        CHECK(Sum(stable.Counters().handoff.atRiskBackground) == 0);
        policy.handoff.nextGapError.reset();
        const auto protectedMask = O::Assembly<3>::Prepare(initial, policy);
        CHECK(Sum(protectedMask.Counters().handoff.suppressedBackground) == 8);
        CHECK(Sum(protectedMask.Counters().activeBackground) == 512);
        const auto changed = O::Assembly<3>::Prepare(make(1), policy, {}, &protectedMask);
        CHECK(Sum(changed.Counters().handoff.gainSites) == 30);
        CHECK(Sum(changed.Counters().handoff.deferredForeground) == 0);
        CHECK(Sum(changed.Counters().activeForeground) == 6);
    }
    const auto pairOverlay = O::SpatialOverlay<3>::Build(tree, {}, pair,
                                                         {nodeMargins.SupportRadius(0), nodeMargins.SupportRadius(0)}, 6);
    std::vector<std::vector<O::BodyDistanceStack<3>>> stack(size_t(tree.OwnedCount()));
    for (auto &row : stack)
        for (uint32_t body = 0; body < 2; ++body)
        {
            O::BodyDistanceStack<3> data;
            data.body = body;
            data.available = true;
            for (auto &sample : data.samples)
                sample = {O::DistanceTag::Finite, {DNDS::real(body) - .125, DNDS::real(body) + .125}, 0, DNDS::real(body)};
            row.push_back(data);
        }
    for (bool reverse : {false, true})
    {
        auto duplicate = stack;
        if (mpi.rank == 0 && !duplicate.empty())
        {
            auto &row = duplicate.front();
            row.front().reserved = true;
            row.emplace_back();
            if (reverse)
                std::reverse(row.begin(), row.end());
        }
        CHECK_THROWS(O::SharedDistanceField<3>::Build(tree, {}, duplicate, 1, pairOverlay.Revision()));
    }
    const auto field = O::SharedDistanceField<3>::Build(tree, {}, stack, 1, pairOverlay.Revision());
    O::NodePolicyCounters counts;
    const auto selected = O::SelectSharedNodes(pairOverlay, field, std::vector<DNDS::real>{1. / 256, 1. / 256}, 1. / 128, counts);
    const auto readSelected = selected.Read();
    for (size_t row = 0; row < pair.size(); ++row)
        CHECK((readSelected.View()(row, 0) != 0) == (pair[row].body == 0));
    CHECK(Sum(counts.acceptedMargin) == 6);
    CHECK(Sum(counts.failedMargin) == 6);
    const auto foreign = O::SharedDistanceField<3>::Build(tree, {}, stack, 1, pairOverlay.Revision(), field.SearchLayout());
    CHECK_THROWS(field.ValidateOwners(foreign.Owners()));
    CHECK_NOTHROW(field.ValidateOwners(field.Owners()));
    CHECK_THROWS(field.ValidateFor(tree, {}, pairOverlay.Revision() + 1));
    O::NodePolicyCounters boxCounts;
    const auto boxSelected = O::SelectSharedNodes(pairOverlay, field,
                                                  std::vector<DNDS::real>{1. / 256, 1. / 256}, 1. / 128, boxCounts, O::ForegroundPolicy::SharedQ1Boundary);
    const auto readBox = boxSelected.Read();
    for (size_t row = 0; row < pair.size(); ++row)
        CHECK(readBox.View()(row, 0) == readSelected.View()(row, 0));
    CHECK(Sum(boxCounts.finiteBoxReject) == 6);
    CHECK(Sum(boxCounts.uniformGapComparisons) > 0);
    CHECK(Sum(boxCounts.uniformGapComparisons) == Sum(boxCounts.finiteComparisons));
    CHECK(Sum(boxCounts.finitePieceTests) == 0);

    // The affine competitor changes sign inside a BG leaf and inside every
    // tetrahedron's padded guard. Neither body can win its entire guard.
    auto crossingStack = stack;
    for (size_t row = 0; row < crossingStack.size(); ++row)
    {
        const auto leaf = tree.OwnedNode(DNDS::index(row));
        for (unsigned corner = 0; corner < 8; ++corner)
        {
            const auto latticeX = leaf.anchor[0] + (corner & 1u) * tree.Topology().Side(leaf);
            const DNDS::real value = DNDS::real(latticeX) / DNDS::real(tree.Topology().LatticeSize()) - 17. / 32;
            crossingStack[row][1].samples[corner] = {O::DistanceTag::Finite, {value, value}, 0, value};
        }
    }
    const auto crossingField = O::SharedDistanceField<3>::Build(tree, {}, crossingStack, 1, pairOverlay.Revision());
    O::NodePolicyCounters crossingCounts;
    const auto crossing = O::SelectSharedNodes(pairOverlay, crossingField, std::vector<DNDS::real>{1. / 256, 1. / 256},
                                               1. / 128, crossingCounts, O::ForegroundPolicy::SharedQ1Boundary);
    const auto readCrossing = crossing.Read();
    for (size_t row = 0; row < pair.size(); ++row)
        CHECK(readCrossing.View()(row, 0) == 0);
    CHECK(Sum(crossingCounts.finiteBoxReject) == 12);
    CHECK(Sum(crossingCounts.uniformGapComparisons) > 0);
    CHECK(Sum(crossingCounts.finitePieceTests) > 0);
    // Boundary components are nonfinite but use one common owner, never a
    // different self-preference for each of the two overlapping FG guards.
    auto taggedStack = stack;
    for (auto &row : taggedStack)
        for (auto &body : row)
            for (auto &sample : body.samples)
                sample = {};
    const auto taggedField = O::SharedDistanceField<3>::Build(tree, {}, taggedStack, 1, pairOverlay.Revision());
    O::NodePolicyCounters taggedCounts;
    const auto taggedSelected = O::SelectSharedNodes(pairOverlay, taggedField,
                                                     std::vector<DNDS::real>{1. / 256, 1. / 256}, 1. / 128, taggedCounts, O::ForegroundPolicy::SharedQ1Boundary);
    const auto readTagged = taggedSelected.Read();
    for (size_t row = 0; row < pair.size(); ++row)
        CHECK(readTagged.View()(row, 0) == readSelected.View()(row, 0));
    CHECK(Sum(taggedCounts.boundaryPermission) == 6);
    C::CartesianRoot<3> rotatedRoot;
    rotatedRoot.side = 4;
    rotatedRoot.origin = {.5, -2, -1};
    rotatedRoot.axes = {{{.6, -.8, 0}, {.8, .6, 0}, {0, 0, 1}}};
    const auto rotatedOverlay = O::SpatialOverlay<3>::Build(tree, rotatedRoot, pair,
                                                            {nodeMargins.SupportRadius(0), nodeMargins.SupportRadius(0)}, 7);
    const auto rotatedField = O::SharedDistanceField<3>::Build(tree, rotatedRoot, stack, 1, rotatedOverlay.Revision());
    O::NodePolicyCounters rotatedCounts;
    const auto rotatedSelected = O::SelectSharedNodes(rotatedOverlay, rotatedField,
                                                      std::vector<DNDS::real>{1. / 256, 1. / 256}, 1. / 128, rotatedCounts);
    const auto readRotated = rotatedSelected.Read();
    for (size_t row = 0; row < pair.size(); ++row)
        CHECK(readRotated.View()(row, 0) == readSelected.View()(row, 0));
    O::NodePolicyCounters rotatedBoxCounts;
    const auto rotatedBox = O::SelectSharedNodes(rotatedOverlay, rotatedField,
                                                 std::vector<DNDS::real>{1. / 256, 1. / 256}, 1. / 128, rotatedBoxCounts, O::ForegroundPolicy::SharedQ1Boundary);
    const auto readRotatedBox = rotatedBox.Read();
    for (size_t row = 0; row < pair.size(); ++row)
        CHECK(readRotatedBox.View()(row, 0) == readSelected.View()(row, 0));
    const auto empty = O::SpatialOverlay<3>::Build(tree, {}, {}, {}, 4);
    const auto bgOnly = O::Assembly<3>::Prepare(empty, {});
    CHECK(Sum(bgOnly.Counters().activeBackground) == 512);
    CHECK(Sum(bgOnly.Counters().activeForeground) == 0);
}

template <int dim>
static void CheckRestrictedQ1Gap()
{
    O::PiecewiseQ1<dim> own, other;
    for (unsigned slot = 0; slot < own.NodeCount; ++slot)
    {
        const auto digits = own.Digits(slot);
        const double x = digits[0] * .5, y = digits[1] * .5;
        double value = x - .5 + x * y / 4;
        if constexpr (dim == 3)
            value -= digits[2] * .5 / 8;
        own.values[slot] = {true, {0, 0}, .125};
        other.values[slot] = {true, {value, value}, .125};
    }
    G::ElementsGeometry::QueryBox guard;
    guard.lower = G::tPoint{.75, .25, .25};
    guard.upper = G::tPoint{1, .75, .75};
    uint64_t pieces = 0;
    const double exact = dim == 2 ? .296875 : .203125;
    const auto lower = own.GapLowerOnBox(other, D::DyadicNodeKey<dim>{}, guard, 7, pieces);
    CHECK(lower <= exact);
    // A positive coefficient range may terminate before computing the tight
    // restricted minimum. The contract requires a positive lower enclosure.
    CHECK(lower > 0);
    CHECK(pieces > 0);
    // The entire leaf includes negative gaps; only the restricted guard is
    // accepted. A whole-leaf range cannot supply this positive certificate.
    guard.lower[0] = 0;
    CHECK(own.GapLowerOnBox(other, D::DyadicNodeKey<dim>{}, guard, 7, pieces) < 0);
    other.values[0].finite = false;
    CHECK_THROWS(own.GapLowerOnBox(other, D::DyadicNodeKey<dim>{}, guard, 7, pieces));
}

TEST_CASE("Restricted Q1 guard bounds retain multilinear extrema in two and three dimensions")
{
    CheckRestrictedQ1Gap<2>();
    CheckRestrictedQ1Gap<3>();
    std::map<uint32_t, O::BodyDistanceStack<2>> stack;
    stack[0].available = stack[1].available = true;
    stack[0].selfNomination = .2;
    stack[1].selfNomination = .1;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack) == 0);
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack, true) == 1);
    stack[0].reserved = true;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack, true) == 0);
    stack[1].reserved = true;
    CHECK(O::Assembly<2>::BaseLabelFromCornerVotes(stack, true) == O::Assembly<2>::MultiplyReserved);
}

TEST_CASE("Original warped Hex8 collar assembles across curved faces on distributed owners")
{
    std::vector<O::MaterialCell> oracle;
    for (int z = 2; z < 6; ++z)
        for (int y = 2; y < 6; ++y)
            for (int x = 2; x < 6; ++x)
            {
                O::MaterialCell cell;
                cell.persistentId = DNDS::index(oracle.size());
                cell.type = G::Elem::Hex8;
                if (x >= 3 && x < 5 && y >= 3 && y < 5 && z >= 3 && z < 5)
                    continue;
                Eigen::Map<G::tSmallCoords> nodes(cell.coordinates.data(), 3, 8);
                const auto standard = G::Elem::GetStandardCoord(cell.type);
                for (int node = 0; node < 8; ++node)
                {
                    nodes.col(node) = G::tPoint{(x + (standard(0, node) + 1) / 2) / 8, (y + (standard(1, node) + 1) / 2) / 8, (z + (standard(2, node) + 1) / 2) / 8};
                    nodes(0, node) += (nodes(1, node) - .5) * (nodes(2, node) - .5) / 8;
                    cell.distance[node] = nodes(0, node);
                    cell.nodalError[node] = 1. / 1024;
                }
                cell.interpolationError = 1. / 512;
                MarkWall(cell, {.375, .375, .375}, {.625, .625, .625}, true);
                oracle.push_back(cell);
            }
    for (auto ordering : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (bool scattered : {false, true})
        {
            auto context = R::CommunicationContext::Duplicate(mpi.comm);
            const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 20, 3, ordering);
            const O::AssemblyMargins margins{{1. / 128}, 1. / 256, 1. / 64, 6};
            G::ElementsGeometry::P1VolumePreparationSettings geometry;
            geometry.faces.maximumDeviation = 1. / 1024;
            const auto owned = Owned(oracle, scattered);
            const auto overlay = O::SpatialOverlay<3>::Build(tree, {}, owned, {margins.SupportRadius(0)}, 1, {}, geometry);
            const auto assembly = O::Assembly<3>::Prepare(overlay, margins);
            CHECK(Sum(assembly.Counters().activeForeground) == 56);
            CHECK(Sum(assembly.Counters().activeBackground) == 504);
            CHECK(Sum(assembly.Counters().preparedMapped) > 0);
            CHECK(Sum(assembly.Counters().surface.wallFaces) == 24);
            CHECK(Sum(assembly.Counters().selectedFaces) == 96);
            CHECK(Sum(assembly.Counters().residualFaceTests) > 0);
            const auto foreground = assembly.ReadForegroundActive(), background = assembly.ReadBackgroundActive();
            for (size_t row = 0; row < owned.size(); ++row)
                CHECK(bool(foreground.View()(row, 0)));
            O::BodyMotion motion;
            motion.referenceRadius = .5;
            motion.path.center = {.5, .5, .5};
            motion.path.translation = {1. / 256, 0, 0};
            const auto interval = O::MotionInterval<3>::Admit(assembly, {motion}, 0, 1);
            const O::RootGeometry<3> world({}, tree.Topology().Height());
            for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto box = world.CellBounds(tree.OwnedNode(row));
                const bool expected = box.lower[0] >= .375 && box.upper[0] <= .625 &&
                                      box.lower[1] >= .375 && box.upper[1] <= .625 && box.lower[2] >= .375 && box.upper[2] <= .625;
                CHECK(!bool(background.View()(size_t(row), 0)) == expected);
                if (!expected)
                    continue;
                // Independent inverse of the original global graph map, with
                // every corner of the overlap-padded box at all three test poses.
                const auto padded = box.Expanded(margins.overlap);
                for (double time : {0., .5, 1.})
                    for (unsigned corner = 0; corner < 8; ++corner)
                    {
                        const double px = (corner & 1) ? padded.upper[0] : padded.lower[0];
                        const double py = (corner & 2) ? padded.upper[1] : padded.lower[1];
                        const double pz = (corner & 4) ? padded.upper[2] : padded.lower[2];
                        const double materialX = px - time / 256 - (py - .5) * (pz - .5) / 8;
                        CHECK(materialX > .25);
                        CHECK(materialX < .75);
                        CHECK(py > .25);
                        CHECK(py < .75);
                        CHECK(pz > .25);
                        CHECK(pz < .75);
                    }
            }
            for (size_t row = 0; row < owned.size(); ++row)
            {
                const G::tPoint center = owned[row].Geometry().Coordinates().rowwise().mean();
                CHECK(interval.PointCell(row, center + G::tPoint{1. / 512, 0, 0}, .5).Contained());
            }
            auto capped = geometry;
            capped.maximumBoundaryTriangles = 4;
            const auto incomplete = O::SpatialOverlay<3>::Build(tree, {}, owned, {margins.SupportRadius(0)}, 2, {}, capped);
            // Original mapped faces are independent of an obsolete volume tessellation budget.
            const auto same = O::Assembly<3>::Prepare(incomplete, margins);
            CHECK(Sum(same.Counters().activeBackground) == 504);
            CHECK(Sum(assembly.Counters().activeBackground) == 504);
        }
}

TEST_CASE("Fitted setup rejects asymmetric metadata beyond the first body and permits retry")
{
    if (mpi.size < 2)
        return;
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const bool last = mpi.rank == mpi.size - 1;
    // Both concatenations spell abc. Record boundaries must still match.
    G::Setup::ControlRecord lengths;
    lengths.Append(std::string(last ? "a" : "ab"));
    lengths.Append(std::string(last ? "bc" : "c"));
    CHECK_THROWS(lengths.Agree(context));
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 3, D::SfcOrdering::Morton);
    const auto cell = Triangle(0, 0, {.25, .5, 0}, {.75, .5, 0}, {.5, .75, 0});
    const O::AssemblyMargins margins{{1. / 128, 1. / 128}, 1. / 256, 1. / 64, 6};
    const std::vector<DNDS::real> pads{margins.SupportRadius(0), margins.SupportRadius(1)};
    auto different = pads;
    if (last)
        different.back() = std::nextafter(pads.back(), 1.);
    CHECK_THROWS(O::SpatialOverlay<2>::Build(tree, {}, Owned({cell}, true), different, 1));
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned({cell}, true), pads, 1);
    auto altered = margins;
    if (last)
        altered.displacement.back() /= 2;
    CHECK_THROWS(O::Assembly<2>::Prepare(overlay, altered));
    const auto assembly = O::Assembly<2>::Prepare(overlay, margins);
    O::BodyMotion body;
    body.path.dimension = 2;
    body.path.center = {.5, .5, 0};
    body.referenceRadius = .25;
    auto second = body;
    if (last)
        second.revision = 1;
    CHECK_THROWS(O::MotionInterval<2>::Admit(assembly, {body, second}, 0, 1));
    if (last)
        second.path.dimension = 3;
    CHECK_THROWS(O::MotionInterval<2>::Admit(assembly, {body, second}, 0, 1));
    CHECK_NOTHROW(O::MotionInterval<2>::Admit(assembly, {body, body}, 0, 1));
}

TEST_CASE("Motion admission falls back to exact vertices when a box protrudes beyond the ball")
{
    const auto cell = Triangle(0, 0, {.25, .5, 0}, {.75, .5, 0}, {.5, .75, 0});
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 3, D::SfcOrdering::Morton);
    const O::AssemblyMargins margins{{1. / 128}, 1. / 256, 1. / 64, 6};
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned({cell}, true), {margins.SupportRadius(0)}, 1);
    const auto assembly = O::Assembly<2>::Prepare(overlay, margins);
    O::BodyMotion body;
    body.path.dimension = 2;
    body.path.center = {.5, .5, 0};
    body.referenceRadius = .25;
    CHECK_FALSE(cell.Geometry().Bounds().CertifiedInsideBall(body.path.center, body.referenceRadius));
    CHECK_NOTHROW(O::MotionInterval<2>::Admit(assembly, {body}, 0, 1));
    body.referenceRadius = std::nextafter(.25, 0.);
    CHECK_THROWS(O::MotionInterval<2>::Admit(assembly, {body}, 0, 1));
}

TEST_CASE("Continuous rotation admission keeps predefined masks and rejects invalid budgets or publication reuse")
{
    const auto oracle = SquareCollar(0, 1, 7, 1, 7, 3, 5, 3, 5, 8);
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 4, D::SfcOrdering::Hilbert);
    const O::AssemblyMargins margins{{1. / 128}, 1. / 256, 1. / 64, 6};
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(oracle, true), {margins.SupportRadius(0)}, 7);
    const auto assembly = O::Assembly<2>::Prepare(overlay, margins);
    O::BodyMotion body;
    body.referenceRadius = .625;
    body.path.dimension = 2;
    body.path.center = {.5, .5, 0};
    body.path.q0[2] = .25;
    body.path.q1[2] = .25 + 1. / 320;
    body.path.translation[0] = 1. / 512;
    const auto interval = O::MotionInterval<2>::Admit(assembly, {body}, 3, 4);
    CHECK(interval.BeginTimeId() == 3);
    CHECK(interval.EndTimeId() == 4);
    CHECK(interval.ReferenceAssembly().Publication() == assembly.Publication());
    const auto oldFG = GlobalFixtureActivity(assembly, oracle, true);
    const auto oldBG = GlobalBGActivity(assembly, 4);
    G::ElementsGeometry::PreparedSimplex::VertexCache preparedVertices;
    for (double lambda : {0., .25, .5, .75, 1.})
    {
        const auto poses = interval.Poses(lambda);
        for (size_t row = 0; row < overlay.Owned().size(); ++row)
        {
            const auto enclosure = interval.CellBounds(row, lambda);
            const auto &cell = overlay.Owned()[row];
            const auto prepared = G::ElementsGeometry::PreparedSimplex::Prepare({cell.Geometry(), poses.at(cell.body)}, preparedVertices);
            CHECK(prepared.Bounds().lower == enclosure.lower);
            CHECK(prepared.Bounds().upper == enclosure.upper);
            const auto guard = O::RootGeometry<2>::Expand(cell.Geometry().Bounds(), margins.displacement[0]);
            CHECK((guard.lower.array() <= enclosure.lower.array()).all());
            CHECK((guard.upper.array() >= enclosure.upper.array()).all());
        }
        // Exact posed point tests on an independent sparse set of BG-hole
        // centers complement the analytic whole-interval admission bound.
        for (size_t row = size_t(mpi.rank); row < oldBG.size(); row += size_t(mpi.size))
            if (!oldBG[row] && row % 7 == 0)
            {
                const G::tPoint point{(double(row % 16) + .5) / 16, (double(row / 16) + .5) / 16, 0};
                const auto reference = poses[0].Inverse(G::ElementsGeometry::GeometryPoint::FromCoordinates(point));
                bool covered = reference.InBox({{.375, .375, 0}, {.625, .625, 0}});
                for (size_t source = 0; source < oracle.size(); ++source)
                    if (oldFG[source])
                        covered |= body.path.PointCell(oracle[source].Geometry(), point, lambda).Contained();
                CHECK(covered);
            }
    }
    CHECK(GlobalFixtureActivity(assembly, oracle, true) == oldFG);
    CHECK(GlobalBGActivity(assembly, 4) == oldBG);
    auto overBudget = body;
    overBudget.path.q1[2] = 1;
    CHECK_THROWS(O::MotionInterval<2>::Admit(assembly, {overBudget}, 3, 4));
    auto tooSmall = body;
    tooSmall.referenceRadius = .125;
    CHECK_THROWS(O::MotionInterval<2>::Admit(assembly, {tooSmall}, 3, 4));
    auto disagree = body;
    if (mpi.size > 1 && mpi.rank == mpi.size - 1)
        disagree.path.translation[1] = 1. / 1024;
    if (mpi.size > 1)
        CHECK_THROWS(O::MotionInterval<2>::Admit(assembly, {disagree}, 3, 4));
    CHECK_THROWS(O::MotionInterval<2>::Admit(assembly, {body}, 4, 4));
    const auto replacement = O::Assembly<2>::Prepare(overlay, margins);
    CHECK_THROWS(interval.ValidateFor(replacement));
    CHECK_NOTHROW(interval.ValidateFor(assembly));
}

TEST_CASE("Stationary assembly accepts exact current poses and continues motion in the same material frame")
{
    namespace Q = G::ElementsGeometry;
    const auto material = SquareCollar(0, 1, 5, 2, 6, 2, 4, 3, 5, 8);
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 4, D::SfcOrdering::Morton);
    const O::AssemblyMargins margins{{1. / 128}, 1. / 256, 1. / 64, 6};
    Q::RigidCayleyPath initial;
    initial.dimension = 2;
    initial.center = {.5, .5, 0};
    initial.q1[2] = 1;
    initial.translation[0] = 1. / 16;
    const auto pose = Q::RigidPose::At(initial, 1);
    auto explicitWorld = material;
    for (auto &cell : explicitWorld)
        for (int node = 0; node < 3; ++node)
        {
            const auto x = cell.coordinates[size_t(3 * node)], y = cell.coordinates[size_t(3 * node + 1)];
            cell.coordinates[size_t(3 * node)] = 1.0625 - y;
            cell.coordinates[size_t(3 * node + 1)] = x;
        }
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(material, true), {margins.SupportRadius(0)}, 10, {pose});
    const auto assembly = O::Assembly<2>::Prepare(overlay, margins);
    const auto oracle = O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(
                                                    tree, {}, Owned(explicitWorld, true), {margins.SupportRadius(0)}, 10),
                                                margins);
    CHECK(GlobalFixtureActivity(assembly, material, true) == GlobalFixtureActivity(oracle, explicitWorld, true));
    CHECK(GlobalBGActivity(assembly, 4) == GlobalBGActivity(oracle, 4));
    O::BodyMotion movement;
    movement.referenceRadius = .625;
    movement.path.dimension = 2;
    movement.path.center = {.5625, .5, 0};
    movement.path.q1[2] = 1. / 512;
    const auto interval = O::MotionInterval<2>::Admit(assembly, {movement}, 10, 11);
    const auto nextPoses = interval.Poses(1);
    const auto next = O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(
                                                  tree, {}, Owned(material, true), {margins.SupportRadius(0)}, 11, nextPoses),
                                              margins);
    CHECK(next.Overlay().Poses()[0].CanonicalEncoding() == pose.Then(Q::RigidPose::At(movement.path, 1)).CanonicalEncoding());
    for (size_t row = 0; row < overlay.Owned().size(); ++row)
    {
        CHECK(overlay.Owned()[row].coordinates == next.Overlay().Owned()[row].coordinates);
        const auto realCell = next.Overlay().Owned()[row];
        const auto end = interval.CellBounds(row, 1), start = next.Overlay().Geometry(realCell).Bounds();
        CHECK(end.lower == start.lower);
        CHECK(end.upper == start.upper);
    }
    CHECK_THROWS(interval.ValidateFor(next));
    if (mpi.size > 1)
    {
        const auto rankPose = mpi.rank == mpi.size - 1 ? Q::RigidPose() : pose;
        CHECK_THROWS(O::SpatialOverlay<2>::Build(tree, {}, Owned(material, true), {margins.SupportRadius(0)}, 12, {rankPose}));
    }
    Q::RigidCayleyPath offPlane;
    offPlane.q1[0] = 1;
    CHECK_THROWS(O::SpatialOverlay<2>::Build(tree, {}, Owned(material, true), {margins.SupportRadius(0)}, 12, {Q::RigidPose::At(offPlane, 1)}));
}

TEST_CASE("Q1 point and box errors include physical variation and preserve structural endpoint zeros")
{
    using Patch = O::PiecewiseQ1<2>;
    const Patch::Key key{};
    for (double side : {1., 8.})
    {
        Patch patch;
        C::CartesianRoot<2> root;
        root.side = side;
        patch.variationPerUnit = Patch::VariationPerUnit(root, 1);
        for (unsigned slot = 0; slot < Patch::NodeCount; ++slot)
        {
            const double value = side * std::abs(.5 * Patch::Digits(slot)[0] - .25);
            patch.values[slot] = {true, {value, value}, 0};
        }
        G::ElementsGeometry::QueryBox line;
        line.lower = line.upper = G::tPoint{.25, 0, 0};
        const auto mid = patch.Evaluate(key, line, 6);
        REQUIRE(mid.finite);
        CHECK(mid.represented.Contains(side / 4));
        CHECK(mid.sourceError >= side / 4);
        CHECK(mid.TargetBounds().Contains(0));
        line.upper[0] = .75;
        const auto interval = patch.Evaluate(key, line, 6).TargetBounds();
        CHECK(interval.Contains(0));
        CHECK(interval.Contains(side / 2));
        line.lower = line.upper = G::tPoint{.5, .5, 0};
        CHECK(patch.Evaluate(key, line, 6).sourceError == 0);
    }
    for (double x : {0., .5, 1.})
    {
        Patch patch;
        for (auto &value : patch.values)
            value = {true, {1, 1}, .125};
        // At x=.5 the left piece abuts a finite right piece. Moving the
        // query by just one ULP toward any tagged knot must require it.
        const unsigned tagged = x == .5 ? 0 : 1;
        patch.values[Patch::Slot({tagged, 0})] = {};
        G::ElementsGeometry::QueryBox line;
        line.lower = line.upper = G::tPoint{x, .25, 0};
        const auto value = patch.Evaluate(key, line, 6);
        REQUIRE(value.finite);
        CHECK(value.represented.Contains(1));
        if (x == 0)
            line.upper[0] = std::nextafter(x, 1.);
        else
            line.lower[0] = std::nextafter(x, 0.);
        const auto mixed = patch.Evaluate(key, line, 6);
        CHECK_FALSE(mixed.finite);
        CHECK_THROWS(mixed.TargetBounds());
    }
}

TEST_CASE("Batched categorical owners select the same FG and BG as separate eager transfers")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 3, D::SfcOrdering::Hilbert);
    auto material = SquareCollar(0, 1, 5, 1, 7, 2, 3, 3, 5, 8);
    const auto other = SquareCollar(1, 3, 7, 1, 7, 5, 6, 3, 5, 8);
    material.insert(material.end(), other.begin(), other.end());
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(material, true), {0, 0}, 1);
    O::AssemblyMargins margins{{0, 0}};
    const auto compact = O::Assembly<2>::Prepare(overlay, margins);
    margins.eagerTraceExchange = true;
    const auto eager = O::Assembly<2>::Prepare(overlay, margins);
    CHECK(GlobalFixtureActivity(compact, material, true) == GlobalFixtureActivity(eager, material, true));
    CHECK(GlobalBGActivity(compact, 3) == GlobalBGActivity(eager, 3));
    CHECK(compact.Counters().nodes.exchange.transfers == 1);
    CHECK(eager.Counters().nodes.exchange.transfers == 2);
    CHECK(compact.Counters().nodes.sentBytes == eager.Counters().nodes.sentBytes);
    margins.buildErodedPermission = false;
    margins.backgroundMinActiveIntervals = 4;
    const auto withoutGap = O::Assembly<2>::Prepare(overlay, margins);
    margins.buildErodedPermission = true;
    margins.eagerTraceExchange = false;
    const auto withGap = O::Assembly<2>::Prepare(overlay, margins);
    CHECK_FALSE(withoutGap.HasPermission());
    CHECK(withGap.HasPermission());
    CHECK(GlobalFixtureActivity(withGap, material, true) == GlobalFixtureActivity(withoutGap, material, true));
    CHECK(withoutGap.Counters().nodes.guardIncidences == withGap.Counters().nodes.guardIncidences);
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
    {
        CHECK(withGap.DecisionMode(row) == withoutGap.DecisionMode(row));
        CHECK(withGap.ReadBasePermission().View()(row, 0) == withoutGap.ReadBasePermission().View()(row, 0));
        CHECK(withGap.ReadGeometricWitness().View()(row, 0) == withoutGap.ReadGeometricWitness().View()(row, 0));
        CHECK(withGap.ReadHoleWitness().View()(row, 0) == withoutGap.ReadHoleWitness().View()(row, 0));
        CHECK(withGap.ReadBackgroundAge().View()(row, 0) == withoutGap.ReadBackgroundAge().View()(row, 0));
    }
}

TEST_CASE("Foreground guard diagnostics retain competitors in the half-clearance band")
{
    O::AssemblyMargins margins{{1. / 256}, 0, 1. / 256};
    const G::ElementsGeometry::QueryBox bounds{{.25, .25, 0}, {.5, .5, 0}};
    const G::ElementsGeometry::QueryBox other{{.505, .25, 0}, {.625, .5, 0}};
    CHECK(margins.GuardRadius(0) >= 3. / 512);
    CHECK(O::RootGeometry<2>::Intersects(O::RootGeometry<2>::Expand(bounds, margins.GuardRadius(0)), other));
    margins.foregroundPolicy = O::ForegroundPolicy::Staircase;
    CHECK_FALSE(O::RootGeometry<2>::Intersects(O::RootGeometry<2>::Expand(bounds, margins.GuardRadius(0)), other));
}

TEST_CASE("Actual hanging corners retain explicit and absent tags on the coarse and fine traces")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 1, D::SfcOrdering::Hilbert);
    std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        refine[size_t(row)] = tree.OwnedNode(row).anchor == std::array<uint32_t, 2>{32, 0};
    tree = tree.RefineOwned(refine);
    std::vector<std::vector<O::BodyDistanceStack<2>>> stack(size_t(tree.OwnedCount()));
    const O::RootGeometry<2> world({}, 6);
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
    {
        const auto key = tree.OwnedNode(row);
        for (uint32_t body = 0; body < 2; ++body)
        {
            if (body == 1 && key.level == 2)
                continue;
            O::BodyDistanceStack<2> data;
            data.body = body;
            data.available = true;
            for (unsigned corner = 0; corner < 4; ++corner)
            {
                const auto point = world.Sample(key, corner);
                data.samples[corner] = {O::DistanceTag::Finite, {1, 1}, 1, 1};
                if (point[0] == .5 && point[1] == .25)
                    data.samples[corner] = {};
            }
            stack[size_t(row)].push_back(data);
        }
    }
    using Field = O::SharedDistanceField<2>;
    const auto field = Field::Build(tree, {}, stack);
    uint64_t count = 0;
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        for (unsigned slot = 0; slot < Field::Patch::NodeCount; ++slot)
            if (Field::Patch::Position(tree.OwnedNode(row), 6, slot) == Field::Node{64, 32})
            {
                ++count;
                for (uint32_t body = 0; body < 2; ++body)
                    CHECK_FALSE(field.Owned()[size_t(row)].at(body).patch.values[slot].finite);
            }
    CHECK(Sum(count) == 3);
}

template <int dim>
static void CheckSharedTrace(D::SfcOrdering order)
{
    using Tree = D::DistributedDyadicTree<dim>;
    using Field = O::SharedDistanceField<dim>;
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = Tree::Uniform(context, 6, 1, order);
    std::array<uint32_t, dim> point;
    point.fill(31);
    for (unsigned pass = 0; pass < 2; ++pass)
    {
        std::vector<uint8_t> flags(size_t(tree.OwnedCount()), 0);
        const auto code = tree.Codec().Encode(point);
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            flags[size_t(row)] = tree.Codec().Interval(tree.OwnedNode(row)).Contains(code);
        tree = tree.RefineOwned(flags);
    }
    tree = tree.Balance(dim == 3 ? D::BalanceMode::FaceEdge : D::BalanceMode::Face, 6, nullptr, true);
    C::CartesianRoot<dim> root;
    root.side = 2;
    root.origin[0] = .125;
    const O::RootGeometry<dim> world(root, 6);
    std::vector<std::vector<O::BodyDistanceStack<dim>>> stack(size_t(tree.OwnedCount()));
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        for (uint32_t body = 0; body < 2; ++body)
        {
            O::BodyDistanceStack<dim> data;
            data.body = body;
            data.available = true;
            for (unsigned corner = 0; corner < (1u << dim); ++corner)
            {
                const auto x = world.Sample(tree.OwnedNode(row), corner);
                const double value = x.squaredNorm() + body;
                data.samples[corner] = {O::DistanceTag::Finite, {value - .125, value + .125}, 1, value};
            }
            stack[size_t(row)].push_back(data);
        }
    const auto field = Field::Build(tree, root, stack, 10);
    const auto eager = Field::Build(tree, root, stack, 10, 0, field.SearchLayout(), true);
    CHECK(field.Counters().exchange.transfers <= eager.Counters().exchange.transfers);
    CHECK(Sum(field.Counters().exchange.localBytes) < Sum(eager.Counters().exchange.localBytes));
    if (mpi.size > 1)
        CHECK(Sum(field.Counters().sentBytes) < Sum(eager.Counters().sentBytes));
    CHECK(Sum(field.Counters().sentBytes) == Sum(field.Counters().receivedBytes));
    for (size_t row = 0; row < stack.size(); ++row)
        for (const auto &[body, data] : field.Owned()[row])
        {
            const auto &reference = eager.Owned()[row].at(body).patch;
            CHECK(data.patch.variationPerUnit >= 20);
            for (unsigned slot = 0; slot < Field::Patch::NodeCount; ++slot)
            {
                const auto &a = data.patch.values[slot], &b = reference.values[slot];
                CHECK(a.finite == b.finite);
                CHECK(a.represented.lower == b.represented.lower);
                CHECK(a.represented.upper == b.represented.upper);
                CHECK(a.sourceError == b.sourceError);
            }
        }
    CHECK_NOTHROW(field.ValidateFor(tree, root));
    CHECK_THROWS(field.ValidateFor(tree, root, 1));
    auto wrongRoot = root;
    wrongRoot.side *= 2;
    CHECK_THROWS(field.ValidateFor(tree, wrongRoot));
    const auto otherTree = Tree::Uniform(context, 6, 1, order);
    CHECK_THROWS(field.ValidateFor(otherTree, root));
    CHECK_THROWS(Field::Build(otherTree, root, stack, 10, 1, field.SearchLayout()));
    auto changed = stack;
    for (auto &row : changed)
        for (auto &body : row)
            for (auto &sample : body.samples)
            {
                sample.nominal += 1;
                sample.value.lower += 1;
                sample.value.upper += 1;
            }
    const auto reused = Field::Build(tree, root, changed, 10, 1, field.SearchLayout());
    CHECK(reused.SearchLayout() == field.SearchLayout());
    CHECK(reused.Counters().queries.routeNodeVisits == 0);
    CHECK_NOTHROW(reused.ValidateFor(tree, root, 1));
    for (size_t row = 0; row < changed.size(); ++row)
        CHECK(reused.Owned()[row].at(0).patch.values[0].represented.lower == changed[row][0].samples[0].nominal);
    if (mpi.size > 1)
        CHECK_THROWS(Field::Build(tree, root, stack, mpi.rank ? 10 : 9));
    CHECK(field.Counters().localLeaves == uint64_t(tree.OwnedCount()));
    CHECK(field.Counters().levelRounds > 1);
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
    {
        const auto &body = field.Owned()[size_t(row)].at(0);
        CHECK(body.patch.Finite());
        for (unsigned corner = 0; corner < (1u << dim); ++corner)
        {
            std::array<unsigned, dim> digits;
            for (int axis = 0; axis < dim; ++axis)
                digits[axis] = 2 * ((corner >> axis) & 1u);
            const auto &v = body.patch.values[Field::Patch::Slot(digits)];
            CHECK(v.represented.lower == stack[size_t(row)][0].samples[corner].nominal);
            CHECK(v.represented.upper == v.represented.lower);
            CHECK(v.sourceError >= .125);
        }
        CHECK(body.patch.GapLipschitz(field.Owned()[size_t(row)].at(1).patch, tree.OwnedNode(row).level) < 1e-10);
    }
    std::vector<D::DyadicNodeKey<dim>> keys;
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        keys.push_back(tree.OwnedNode(row));
    const auto neighbors = tree.BoundaryLeafNeighbors(keys, dim == 3 ? D::BalanceMode::FaceEdge : D::BalanceMode::Face);
    const auto read = neighbors.leaves.Read();
    std::vector<R::RowRequest> requests;
    std::vector<std::pair<size_t, D::DyadicNodeKey<dim>>> pairs;
    for (size_t query = 0; query < keys.size(); ++query)
        for (const auto &neighbor : read.View()[DNDS::index(query)])
        {
            requests.push_back({neighbor.owner, neighbor.local, DNDS::index(requests.size())});
            pairs.emplace_back(query, neighbor.key);
        }
    const R::RowTransferPlan route(context, tree.OwnedCount(), DNDS::index(requests.size()), requests);
    uint64_t sent = 0, received = 0;
    const auto halo = field.FetchRows(route, sent, received);
    uint64_t edgeTransitions = 0, faceTransitions = 0;
    for (size_t pair = 0; pair < pairs.size(); ++pair)
    {
        const auto &[query, other] = pairs[pair];
        const auto &key = keys[query];
        const auto a = world.NormalizedCellBounds(key), b = world.NormalizedCellBounds(other);
        // Grid vertices plus quarter points on split faces and edge-only contacts.
        unsigned count = 1;
        for (int axis = 0; axis < dim; ++axis)
            if (std::max(a.lower[axis], b.lower[axis]) < std::min(a.upper[axis], b.upper[axis]))
                count *= 5;
        if (key.level != other.level)
        {
            if (dim == 3 && count == 5)
                ++edgeTransitions;
            else
                ++faceTransitions;
        }
        CHECK(halo[pair].at(0).patch.variationPerUnit >= 20);
        for (unsigned sample = 0; sample < count; ++sample)
        {
            auto digit = sample;
            G::ElementsGeometry::QueryBox x;
            for (unsigned axis = 0; axis < unsigned(dim); ++axis)
            {
                const double lo = std::max(a.lower[axis], b.lower[axis]), hi = std::min(a.upper[axis], b.upper[axis]);
                x.lower[axis] = x.upper[axis] = lo + (hi - lo) * (digit % 5) / 4;
                if (lo != hi)
                    digit /= 5;
            }
            const auto left = field.Owned()[query].at(0).patch.Evaluate(key, x, 6);
            const auto right = halo[pair].at(0).patch.Evaluate(other, x, 6);
            REQUIRE(left.finite);
            REQUIRE(right.finite);
            CHECK(left.represented.lower <= right.represented.upper);
            CHECK(right.represented.lower <= left.represented.upper);
        }
    }
    CHECK(Sum(faceTransitions) > 0);
    if constexpr (dim == 3)
        CHECK(Sum(edgeTransitions) > 0);
    // Tags never become a large finite sentinel; a missing actual corner
    // invalidates the corresponding finite patch, while preserving others.
    for (auto &row : stack)
        row[0].samples[0].tag = O::DistanceTag::Unresolved;
    // Use a separate uniform mesh so this deliberately changed corner pattern
    // has a consistent shared-node identity on every incident leaf.
    auto taggedTree = Tree::Uniform(context, 6, 0, order);
    std::vector<std::vector<O::BodyDistanceStack<dim>>> tagged(size_t(taggedTree.OwnedCount()));
    if (taggedTree.OwnedCount())
    {
        O::BodyDistanceStack<dim> body;
        body.body = 0;
        for (auto &sample : body.samples)
            sample = {O::DistanceTag::Finite, {0, 0}, 0, 0};
        body.samples[0].tag = O::DistanceTag::Solid;
        tagged[0].push_back(body);
    }
    const auto taggedField = Field::Build(taggedTree, root, tagged);
    if (taggedTree.OwnedCount())
        CHECK_FALSE(taggedField.Owned()[0].at(0).patch.Finite());
}

TEST_CASE("Shared piecewise Q1 preserves actual corners and encloses adaptive common traces")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckSharedTrace<2>(order);
        CheckSharedTrace<3>(order);
    }
}

TEST_CASE("Mixed prism and brick shell has the same relative boundary as its reflected full shell")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    using E = G::ElementsGeometry::GeometryPoint;
    using Overlay = O::SpatialOverlay<3>;
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 10, 3, D::SfcOrdering::Hilbert);
    const O::RootGeometry<3> world({}, tree.Topology().Height());
    for (bool half : {true, false})
    {
        std::vector<O::MaterialCell> material;
        const int z0 = half ? 0 : 4;
        for (int z = half ? 0 : -2; z < 2; ++z)
            for (int y = 2; y < 6; ++y)
                for (int x = 2; x < 6; ++x)
                {
                    const bool center = x >= 3 && x < 5 && y >= 3 && y < 5;
                    if (center && z >= -1 && z < 1)
                        continue;
                    const bool split = (x == 3 && y == 3) || (x == 2 && y == 4);
                    for (int part = 0; part <= int(split); ++part)
                    {
                        auto &c = material.emplace_back();
                        c.persistentId = DNDS::index(material.size() - 1);
                        c.type = split ? G::Elem::Prism6 : G::Elem::Hex8;
                        const int count = split ? 3 : 4;
                        const int first[] = {0, 1, 2, 3}, second[] = {0, 2, 3};
                        for (int j = 0; j < 2 * count; ++j)
                        {
                            const int slot = part ? second[j % count] : first[j % count];
                            c.coordinates[3 * j] = (x + (slot == 1 || slot == 2)) / 8.;
                            c.coordinates[3 * j + 1] = (y + (slot >= 2)) / 8.;
                            c.coordinates[3 * j + 2] = (z0 + z + (j >= count)) / 8.;
                        }
                        MarkWall(c, {.375, .375, (z0 - 1) / 8.}, {.625, .625, (z0 + 1) / 8.});
                        for (int f = 0; f < G::Elem::Element{c.type}.GetNumFaces(); ++f)
                        {
                            const auto face = c.Face(f);
                            const auto nodes = face.Geometry().Coordinates();
                            const auto bit = O::MaterialFaces::Bit(f);
                            if (half && nodes.row(2).isZero(0))
                                c.faces.symmetry |= bit;
                            else if ((nodes.row(0).array() == .25).all() || (nodes.row(0).array() == .75).all() ||
                                     (nodes.row(1).array() == .25).all() || (nodes.row(1).array() == .75).all() ||
                                     (nodes.row(2).array() == (z0 + 2) / 8.).all() || (nodes.row(2).array() == (z0 - 2) / 8.).all())
                                c.faces.exterior |= bit;
                        }
                    }
                }
        const O::FittedSymmetry seam = half ? O::FittedSymmetry{4, 4, 0} : O::FittedSymmetry{};
        const auto owned = Owned(material, true);
        const auto overlay = Overlay::Build(tree, {}, owned, {0}, 1, {}, {}, {seam}, 1);
        O::AssemblyMargins margins{{0}};
        margins.buildErodedPermission = false;
        margins.retainUncontestedTrace = false;
        const auto assembly = O::Assembly<3>::Prepare(overlay, margins);
        const auto &surface = assembly.Regions();
        CHECK(Sum(assembly.Counters().activeForeground) == material.size());
        CHECK(Sum(surface.Counters().wallFaces) == (half ? 13 : 26));
        CHECK(Sum(assembly.Counters().selectedFaces) == (half ? 50 : 100));
        CHECK(overlay.Counters().peakPendingRows <= 1);
        CHECK(overlay.Counters().peakReceivedRows <= 1);
        const auto bg = assembly.ReadBackgroundActive();
        for (DNDS::index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
        {
            const auto key = tree.OwnedNode(leaf);
            const auto center = world.ExactSample(key, 8);
            const auto x = center.Rounded();
            const double z = x[2] - z0 / 8.;
            const bool physical = std::abs(x[0] - .5) < .125 && std::abs(x[1] - .5) < .125 && std::abs(z) < .125;
            const bool filled = std::abs(x[0] - .5) < .25 && std::abs(x[1] - .5) < .25 && std::abs(z) < .25;
            CHECK(surface.ContainsSolid(leaf, center, overlay.Poses()) == physical);
            CHECK(!bg.View()(leaf, 0) == filled);
            if (physical)
                CHECK(surface.ContainsSolid(leaf, E::FromCoordinates({x[0], x[1], z0 / 8.}), overlay.Poses()));
        }
        if (half)
        {
            // Perturb every incident copy of a seam vertex, including
            // the duplicated vertices of adjacent prism and brick rows.
            auto perturbed = owned;
            constexpr double drift = 0x1p-36;
            for (auto &c : perturbed)
                for (int n = 0; n < G::Elem::Element{c.type}.GetNumNodes(); ++n)
                    if (c.coordinates[3 * n + 2] == 0)
                        c.coordinates[3 * n + 2] = drift;
            const auto logical = Overlay::Build(tree, {}, perturbed, {0}, 6, {}, {}, {{4, 4, 2 * drift}});
            const auto repaired = O::Assembly<3>::Prepare(logical, margins);
            const auto snapped = repaired.ReadBackgroundActive();
            CHECK(Sum(repaired.Counters().selectedFaces) == 50);
            CHECK(Sum(uint64_t(repaired.Regions().Counters().seamError > 0)) > 0);
            for (DNDS::index i = 0; i < tree.OwnedCount(); ++i)
                CHECK(bg.View()(i, 0) == snapped.View()(i, 0));
            for (size_t row = 0; row < perturbed.size(); ++row)
                CHECK(logical.Cell(row).coordinates == perturbed[row].coordinates);
            CHECK_THROWS(O::Assembly<3>::Prepare(Overlay::Build(tree, {}, perturbed, {0}, 7, {}, {}, {seam}), margins));
            CHECK_THROWS(O::FittedSurface<3>::Build(overlay, {.001}, 0, 6));
            if (mpi.size > 1)
                CHECK_THROWS(O::FittedSurface<3>::Build(overlay, {0}, 0, mpi.rank ? 6 : 5));
            // An undeclared seam, a seam on the wrong plane and an open
            // interior edge must all fail without poisoning the next batch.
            CHECK_THROWS(O::Assembly<3>::Prepare(Overlay::Build(tree, {}, owned, {0}, 2), margins));
            CHECK_THROWS(O::Assembly<3>::Prepare(Overlay::Build(tree, {}, owned, {0}, 3, {}, {}, {{5, 4, 0}}), margins));
            auto broken = material;
            auto wall = std::find_if(broken.begin(), broken.end(), [](const auto &c)
                                     { return c.faces.wall != 0; });
            REQUIRE(wall != broken.end());
            wall->faces.wall = 0;
            CHECK_THROWS(O::Assembly<3>::Prepare(Overlay::Build(tree, {}, Owned(broken, true), {0}, 4, {}, {}, {seam}), margins));
            CHECK_NOTHROW(O::Assembly<3>::Prepare(overlay, margins));
        }
    }
}

TEST_CASE("All selected masks use a single boundary and inactive wall parents still exclude physical points")
{
    const auto ctx = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(ctx, 8, 3, D::SfcOrdering::Morton);
    std::vector<O::MaterialCell> cells;
    std::vector<int> id(64, -1);
    for (int y = 2; y < 5; ++y)
        for (int x = 2; x < 5; ++x)
        {
            if (x == 3 && y == 3)
                continue;
            id[x + 8 * y] = int(cells.size());
            auto &cell = cells.emplace_back();
            cell.type = G::Elem::Quad4;
            cell.persistentId = id[x + 8 * y];
            cell.coordinates = {x / 8., y / 8., 0., (x + 1) / 8., y / 8., 0., (x + 1) / 8., (y + 1) / 8., 0., x / 8., (y + 1) / 8., 0.};
            MarkWall(cell, {.375, .375, 0}, {.5, .5, 0});
        }
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(cells, true), {0}, 1);
    const auto surface = O::FittedSurface<2>::Build(overlay, {0}, 0, 6);
    const auto membership = overlay.ReadLeafSupport();
    const O::RootGeometry<2> world({}, 8);
    for (unsigned mask = 0; mask < 256; ++mask)
    {
        if (mpi.size > 1 && mask != 255 && mask % 17 != 0)
            continue;
        const auto active = R::BuildArrayRows<uint8_t>(overlay.Owned().size(), [](size_t)
                                                       { return 1; }, [&](size_t i, auto dst)
                                                       { dst[0] = (mask >> overlay.Owned()[i].persistentId) & 1; }, 1);
        O::SupportCounters cost;
        const auto flags = O::SupportBoundary<2>::Publish(overlay, *surface, active, cost);
        const auto read = flags.Read();
        std::vector<O::SupportBoundary<2>::Candidate> cover;
        for (DNDS::index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
        {
            const auto key = tree.OwnedNode(leaf);
            const int i = int(key.anchor[0] / 32 + key.anchor[1] / 32 * 8);
            const bool solid = i == 27;
            const bool expected = solid || (id[i] >= 0 && (mask & (1u << id[i])));
            O::SupportBoundary<2>::Evaluate(overlay, *surface, world, leaf, membership.BorrowRow(size_t(leaf)),
                                            read.View(), {0}, 6, cover, cost);
            const bool covered = !cover.empty() && cover.front().witness && !cover.front().blocked;
            CHECK(covered == expected);
            if (!mask)
                CHECK(surface->ContainsSolid(leaf, world.ExactSample(key, 4), overlay.Poses()) == solid);
        }
        if (!mask || mask == 255)
            CHECK(Sum(cost.selectedFaces) == (mask ? 12 : 4));
    }
}

TEST_CASE("Rotated leaf cannot use an exterior vertex of an overfetched interior parent as a witness")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 12, 3, D::SfcOrdering::Morton);
    C::CartesianRoot<2> root;
    root.side = 8;
    root.origin = {1, 1};
    root.axes = {{{.6, -.8}, {.8, .6}}};
    // In local axes the leaf (3,3) is [-.5,.5]^2. The entire thin
    // six-triangle patch has u >= .63. Its two interior triangles are
    // routed to this leaf by the inverse image of their world AABBs.
    // Their vertices lie in the leaf's world AABB, but the actual patch
    // is disjoint and its outer faces need not reach this rank.
    const auto point = [](double u, double v) -> G::tPoint
    { return {.3 + .6 * u - .8 * v, 5.9 + .8 * u + .6 * v, 0}; };
    const auto a = point(.68, -.25), b = point(.68, .25);
    const auto l = point(.65, 0), r = point(.71, 0);
    const std::vector<O::MaterialCell> cells{
        Triangle(0, 0, a, b, l), Triangle(0, 1, a, r, b),
        Triangle(0, 2, a, l, point(.63, -.125)), Triangle(0, 3, l, b, point(.63, .125)),
        Triangle(0, 4, r, a, point(.73, -.125)), Triangle(0, 5, b, r, point(.73, .125))};
    const auto overlay = O::SpatialOverlay<2>::Build(tree, root, Owned(cells, true), {0}, 1);
    const auto assembly = O::Assembly<2>::Prepare(overlay, {{0}});
    CHECK(Sum(assembly.Counters().activeForeground) == cells.size());
    CHECK(Sum(assembly.Counters().selectedFaces) == 8);
    const auto rows = overlay.ReadLeafSupport();
    for (DNDS::index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
        if (tree.OwnedNode(leaf).anchor == std::array<uint32_t, 2>{1536, 1536})
            CHECK(rows.BorrowRow(size_t(leaf)).size() == 2);
    const auto flags = GlobalBGActivity(assembly, 3);
    CHECK(flags[3 + 3 * 8] == 1);
    CHECK(std::count(flags.begin(), flags.end(), 1) == 64);

    // The converse still certifies the same leaf via its exact center.
    // All four vertices of this patch are outside the leaf's world AABB.
    O::MaterialCell patch;
    patch.persistentId = 0;
    patch.type = G::Elem::Quad4;
    patch.coordinates = {-.5, 5.1, 0, 1.1, 5.1, 0, 1.1, 6.7, 0, -.5, 6.7, 0};
    const auto enclosing = O::SpatialOverlay<2>::Build(tree, root, Owned({patch}, true), {0}, 2);
    const auto covered = GlobalBGActivity(O::Assembly<2>::Prepare(enclosing, {{0}}), 3);
    CHECK(covered[3 + 3 * 8] == 0);
    CHECK(std::count(covered.begin(), covered.end(), 1) == 63);
}

TEST_CASE("Nested fitted walls preserve a fluid cavity even in leaves with no FG candidates")
{
    // One body. The material runs around the outside of its outer wall
    // and the inside of its inner wall. The intervening annulus is solid.
    auto cells = SquareCollar(0, 2, 14, 2, 14, 3, 13, 3, 13, 16);
    for (auto cell : SquareCollar(0, 5, 11, 5, 11, 6, 10, 6, 10, 16))
    {
        cell.persistentId = DNDS::index(cells.size());
        MarkWall(cell, {5. / 16, 5. / 16, 0}, {11. / 16, 11. / 16, 0});
        cells.push_back(cell);
    }
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const O::RootGeometry<2> root({}, 8);
    for (const unsigned level : {0u, 6u})
    {
        const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, level, D::SfcOrdering::Hilbert);
        const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(cells, true), {0}, 1);
        const auto assembly = O::Assembly<2>::Prepare(overlay, {{0}});
        CHECK(Sum(assembly.Counters().activeForeground) == cells.size());
        CHECK(Sum(assembly.Counters().selectedFaces) == 4 * (12 + 4));
        const auto active = assembly.ReadBackgroundActive();
        const auto rows = overlay.ReadLeafSupport();
        uint64_t emptySolid = 0, emptyCavity = 0;
        for (DNDS::index leaf = 0; leaf < tree.OwnedCount(); ++leaf)
        {
            if (level == 0)
            {
                // The single box cuts both wall components and both far
                // boundaries. Its center is fluid even though rays pass
                // through the excluded annulus. Both wall ties are solid.
                CHECK(active.View()(leaf, 0) == 1);
                for (int x = 0; x <= 16; ++x)
                {
                    const auto p = G::ElementsGeometry::GeometryPoint::FromCoordinates({x / 16., .5, 0});
                    const bool solid = (3 <= x && x <= 5) || (11 <= x && x <= 13);
                    CHECK(assembly.Regions().ContainsSolid(leaf, p, overlay.Poses()) == solid);
                }
                continue;
            }
            const auto key = tree.OwnedNode(leaf);
            const auto inSquare = [&](unsigned lo, unsigned hi)
            {
                for (int d = 0; d < 2; ++d)
                    if (key.anchor[d] < 16 * lo || key.anchor[d] >= 16 * hi)
                        return false;
                return true;
            };
            const bool solid = inSquare(3, 13) && !inSquare(5, 11);
            const bool cavity = inSquare(6, 10);
            CHECK(assembly.Regions().ContainsSolid(leaf, root.ExactSample(key, 4), overlay.Poses()) == solid);
            CHECK(bool(active.View()(leaf, 0)) == (!inSquare(2, 14) || cavity));
            if (rows.BorrowRow(size_t(leaf)).size() == 0)
            {
                emptySolid += solid;
                emptyCavity += cavity;
            }
        }
        if (level == 6)
        {
            CHECK(Sum(emptySolid) > 0);
            CHECK(Sum(emptyCavity) > 0);
        }
    }
}

TEST_CASE("An enclosed nonconvex wall resolves both sides in one BG leaf and follows relative motion")
{
    const auto ctx = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(ctx, 8, 0, D::SfcOrdering::Hilbert);
    // A U-shaped excluded set, open at the top. There is no common
    // interior point that sees all the edges in the two arms and notch.
    const auto internal = [](int x, int y)
    {
        return x >= 3 && x < 9 && y >= 3 && y < 9 && (y < 5 || x < 5 || x >= 7);
    };
    std::vector<O::MaterialCell> cells;
    for (int y = 2; y < 10; ++y)
        for (int x = 2; x < 10; ++x)
        {
            if (internal(x, y))
                continue;
            auto &cell = cells.emplace_back();
            cell.type = G::Elem::Quad4;
            cell.persistentId = DNDS::index(cells.size() - 1);
            cell.coordinates = {x / 16., y / 16., 0., (x + 1) / 16., y / 16., 0., (x + 1) / 16., (y + 1) / 16., 0., x / 16., (y + 1) / 16., 0.};
            const bool wall[] = {internal(x, y - 1), internal(x + 1, y), internal(x, y + 1), internal(x - 1, y)};
            for (int f = 0; f < 4; ++f)
                if (wall[f])
                    cell.faces.wall |= O::MaterialFaces::Bit(f);
        }
    const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, Owned(cells, false), {.04}, 1, {}, {}, {}, 1);
    const auto assembly = O::Assembly<2>::Prepare(overlay, {{.04}});
    CHECK(Sum(assembly.Counters().activeBackground) == 1);
    O::BodyMotion motion;
    motion.referenceRadius = 1;
    motion.path.dimension = 2;
    motion.path.center = {.5, .5, 0};
    motion.path.translation = {1. / 32, 0, 0};
    const auto interval = O::MotionInterval<2>::Admit(assembly, {motion}, 0, 1);
    if (tree.OwnedCount())
        for (double lambda : {0., .5, 1.})
        {
            const auto poses = interval.Poses(lambda);
            for (int y = 1; y < 12; ++y)
                for (int x = 1; x < 12; ++x)
                {
                    const auto query = G::ElementsGeometry::GeometryPoint::FromCoordinates({(x + .5) / 16. + lambda / 32, (y + .5) / 16., 0.});
                    CHECK(assembly.Regions().ContainsSolid(0, query, poses) == internal(x, y));
                }
            const auto on = G::ElementsGeometry::GeometryPoint::FromCoordinates({5. / 16 + lambda / 32, 6. / 16, 0});
            CHECK(assembly.Regions().ContainsSolid(0, on, poses));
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
