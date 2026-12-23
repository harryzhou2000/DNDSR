#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Geometry/WallSearch.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <algorithm>
#include <cmath>

namespace G = DNDS::Geom;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;
using P = G::tPoint;

static P Point(double x, double y, double z = 0) { return P(x, y, z); }
static G::WallPatch Patch(DNDS::index id, P a, P b, P c = P::Zero())
{
    G::WallPatch p;
    p.source = id;
    p.xyz.col(0) = a;
    p.xyz.col(1) = b;
    p.xyz.col(2) = c;
    return p;
}
static P Segment(P p, P a, P b)
{
    P e = b - a;
    double t = std::clamp((p - a).dot(e) / e.squaredNorm(), 0., 1.);
    return a + t * e;
}
// Independent projection and edge minimization oracle, including triangle boundaries.
static P Closest(P p, const G::WallPatch &f, int vertices)
{
    P a = f.xyz.col(0), b = f.xyz.col(1), c = f.xyz.col(2);
    P best = Segment(p, a, b);
    if (vertices == 2)
        return best;
    for (P q : {Segment(p, b, c), Segment(p, c, a)})
        if ((p - q).squaredNorm() < (p - best).squaredNorm())
            best = q;
    P u = b - a, v = c - a, w = p - a;
    double uu = u.dot(u), uv = u.dot(v), vv = v.dot(v);
    double det = uu * vv - uv * uv;
    double s = (w.dot(u) * vv - w.dot(v) * uv) / det;
    double t = (w.dot(v) * uu - w.dot(u) * uv) / det;
    if (s >= 0 && t >= 0 && s + t <= 1)
    {
        P q = a + s * u + t * v;
        if ((p - q).squaredNorm() < (p - best).squaredNorm())
            best = q;
    }
    return best;
}

static void Exercise(const std::vector<G::WallPatch> &all, int vertices)
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection source;
    source.name = "oracle";
    source.vertices = vertices;
    // Shift owners, leaving empty owners when there are more ranks than facets.
    for (size_t i = 0; i < all.size(); ++i)
        if (int((i + 1) % mpi.size) == mpi.rank)
            source.patches.push_back(all[i]);
    std::vector<P> points;
    // Some ranks serve only: they must participate in all collective rounds.
    if (mpi.rank == 0)
    {
        points = {Point(.25, .25, .8), Point(.5, .5, .000000001), Point(2, 1, .3), Point(-.2, .4, -.1)};
        for (int i = 0; i < 64; ++i)
            points.push_back(Point(.25, .25, .8));
    }
    for (int execution : {0, 1, 2})
        for (int prefix : {0, 2})
            for (int depth : {1, 2})
            {
                G::WallSearchOptions options;
                options.prefixDepth = prefix;
                options.replyDepth = depth;
                options.requestBytes = 8;
                options.replyBytes = 208;
                auto result = G::WallSearchDetail::Distributed(context, source, points, options, execution);
                REQUIRE(result.owned.size() == points.size());
                CHECK(result.counters.peakOwnerBytes <= uint64_t(options.replyBytes));
                CHECK(result.counters.acquiredFacets <= all.size() - source.patches.size());
                for (size_t i = 0; i < points.size(); ++i)
                {
                    double minimum = 1e100;
                    for (const auto &f : all)
                        minimum = std::min(minimum, (points[i] - Closest(points[i], f, vertices)).norm());
                    const auto &hit = result.owned[i];
                    CHECK(hit.Available());
                    CHECK(hit.distance == doctest::Approx(hit.displacement.norm()).epsilon(1e-12));
                    CHECK(hit.distance == doctest::Approx(minimum).epsilon(1e-10));
                    CHECK(hit.Certified());
                    CHECK(std::abs(hit.distance - minimum) <= hit.absoluteError + 1e-12);
                    if (vertices == 2 && points[i][1] == .5)
                        CHECK(hit.source == 3);
                    auto found = std::find_if(all.begin(), all.end(), [&](const auto &f)
                                              { return f.source == hit.source && f.piece == hit.piece; });
                    REQUIRE(found != all.end());
                    CHECK((hit.displacement - (points[i] - Closest(points[i], *found, vertices))).norm() < 1e-10);
                }
            }
}

TEST_CASE("Distributed wall search agrees with independent segment and triangle projection")
{
    Exercise({Patch(7, Point(0, 0), Point(1, 0)), Patch(3, Point(0, 1), Point(1, 1))}, 2);
    // Warped fan represented by actual triangles, not a planar polygon approximation.
    P a = Point(0, 0, 0), b = Point(1, 0, 0), c = Point(1, 1, .2), d = Point(0, 1, 0), m = Point(.5, .5, .05);
    Exercise({Patch(40, a, b, m), Patch(10, b, c, m), Patch(30, c, d, m), Patch(20, d, a, m)}, 3);
}

TEST_CASE("Empty wall and collective invalid controls permit retry")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection source;
    source.vertices = 2;
    std::vector<P> points{Point(.2, .3)};
    G::WallSearchOptions options;
    options.requestBytes = 0;
    CHECK_THROWS(G::WallSearchDetail::Distributed(context, source, points, options, 0));
    options.requestBytes = 8;
    auto result = G::WallSearchDetail::Distributed(context, source, points, options, 0);
    REQUIRE(result.owned.size() == 1);
    CHECK_FALSE(result.owned[0].Available());
    CHECK(result.owned[0].absoluteError == -1);
}

TEST_CASE("Arbitrary point wall search accepts empty local batches and reuses identical selections")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection wall{"first", 2, {}};
    if (mpi.rank == mpi.size - 1)
        wall.patches.push_back(Patch(42, Point(0, 0), Point(1, 0)));
    auto duplicate = wall;
    duplicate.name = "second";
    std::vector<P> points;
    if (mpi.rank == 0)
        points = {Point(.25, .5), Point(2, 0)};
    G::WallSearchOptions options;
    options.backend = "distributedBVH";
    const auto results = G::SearchWallDistance(context, {wall, duplicate}, points, options);
    const auto batched = G::SearchWallDistance(context, {wall}, points, options, 0, 1);
    REQUIRE(results.size() == 2);
    CHECK(results[1].name == "second");
    CHECK(results[1].counters.rounds == 0);
    REQUIRE(results[0].owned.size() == points.size());
    REQUIRE(results[1].owned.size() == points.size());
    REQUIRE(batched.size() == 1);
    REQUIRE(batched[0].owned.size() == points.size());
    for (size_t i = 0; i < points.size(); ++i)
    {
        CHECK(results[0].owned[i].Certified());
        CHECK(results[0].owned[i].source == 42);
        CHECK(results[0].owned[i].distance == doctest::Approx(i == 0 ? .5 : 1.));
        CHECK(results[1].owned[i].distance == results[0].owned[i].distance);
        CHECK(batched[0].owned[i].distance == results[0].owned[i].distance);
        CHECK(batched[0].owned[i].source == results[0].owned[i].source);
    }
    if (mpi.size > 1 && mpi.rank == 0)
        CHECK(batched[0].counters.refetchedFacets == 1);
}

TEST_CASE("Streamed wall batches preserve exact ties across a bounded remote cache")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    G::WallSelection wall{"coincident", 2, {}};
    if (mpi.rank == mpi.size - 1)
        for (int i = 23; i > 0; --i)
            wall.patches.push_back(Patch(i, Point(0, 0), Point(1, 0)));
    std::vector<P> points;
    if (mpi.rank == 0)
        points = {Point(.25, .5), Point(.75, 0)};
    G::WallSearchOptions options;
    options.backend = "distributedBVH";
    options.prefixDepth = 0;
    options.replyBytes = 2 * 13 * 8;
    const auto rows = G::SearchWallDistance(context, {wall}, points, options, 0, 1);
    if (mpi.rank == 0)
    {
        const auto &result = rows.front();
        REQUIRE(result.owned.size() == 2);
        CHECK(result.owned[0].source == 1);
        CHECK(result.owned[1].source == 1);
        CHECK(result.owned[0].distance == .5);
        CHECK(result.owned[1].distance == 0);
        if (mpi.size > 1)
        {
            CHECK(result.counters.peakRemoteFacets == 2);
            CHECK(result.counters.acquiredFacets == 46);
            CHECK(result.counters.refetchTrackingEvictions > 0);
        }
    }
}

TEST_CASE("Wall uncertainty covers translated subcell distances and stable tied witnesses")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const double origin = std::ldexp(1., 26);
    const double adjacent = std::nextafter(origin, std::numeric_limits<double>::infinity());
    const auto a = Point(origin, origin), b = Point(origin + 1, origin);
    for (int shift : {0, 1})
    {
        G::WallSelection source{"translated", 2, {}};
        for (int id : {9, 2})
            if ((id + shift) % mpi.size == mpi.rank)
            {
                auto &p = source.patches.emplace_back();
                p.source = id;
                p.xyz.col(0) = a;
                p.xyz.col(1) = b;
            }
        const std::vector<P> samples{Point(origin + .5, adjacent), a};
        const auto out = G::WallSearchDetail::Distributed(context, source, samples, {}, 0);
        REQUIRE(out.owned.size() == 2);
        for (size_t i = 0; i < 2; ++i)
        {
            const auto &hit = out.owned[i];
            CHECK(hit.Certified());
            CHECK(hit.source == 2);
            CHECK(std::abs(hit.distance - (i == 0 ? adjacent - origin : 0.)) <= hit.absoluteError);
        }
    }
    G::NodalWallHit absent;
    absent.AddError(1.);
    CHECK(absent.absoluteError == G::NodalWallHit::unavailable);
    CHECK_FALSE(absent.Certified());
    absent.absoluteError = -2;
    CHECK_THROWS(absent.AddError(0.));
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
