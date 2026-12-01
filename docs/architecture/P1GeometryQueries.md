# CPU P1 element predicates and cover certificates

`Geom/Elements/Geometry/P1Queries.hpp` extends the existing Elements registry
through `GeometryQueryTraits<T>`. `P1GeometryView` borrows column-major `[3,node]`
coordinates; retain their owning mesh/read scope through use. It rejects every
P2 type, unknown types, incorrect arity and nonfinite coordinates. It never
converts a higher-order element into a first-order one.

All P1 registry types expose nodal convex bounds, shape-function reference
evaluation and Jacobian evaluation. Certified point/cell, cell/box and clipping
operations currently support `Line2`, `Tri3` and `Tet4`. General mapped `Quad4`,
`Hex8`, `Prism6` and `Pyramid5` report `Unsupported` for these predicates; no
corner/center sampling is mistaken for a whole-cell geometry certificate.
Tetrahedra require positive orientation. Surface triangles support either
orientation in 3D, and degeneracy is tested exactly. Mesh aspect-ratio admission
is separate from nondegeneracy.

## Represented geometry and errors

Predicates and intersection constructions use Boost exact rational arithmetic
on the supplied binary floating-point coordinates. This establishes the result
for that represented geometry; it does not certify a different curved wall or
an ideal motion trajectory. Public measure and interpolation enclosures round
outward and compare their endpoints against the rational result. The predicate
translation unit explicitly disables fast-math reassociation/finite assumptions.

`DNDS_GEOM_EXACT_BACKEND=AUTO` uses GMP rational arithmetic when its headers
and library are available, otherwise the portable Boost C++ rational backend.
`GMP` requires that dependency; `CPP` selects the portable implementation
explicitly. Both use eager expressions, exact rational comparisons and checked
outward conversion. `ExactArithmeticBackend()` reports the compiled choice.
This choice changes arithmetic cost, not a tolerance or geometric predicate.

`AffineImageBounds` and `AffinePreimageBounds` enclose the actual affine map
represented by the coefficients. The latter computes an exact inverse and
rejects a singular matrix; approximate orthogonality is not a substitute.
`Diameter` encloses the maximum nodal distance and `NonnegativeSumUpper`
safely combines nonnegative geometric margins.

`RigidCayleyPath` evaluates exact rational rigid poses and inverse donor-point
queries over a continuous path. It exposes outward geometry enclosures and a
uniform support-radius displacement bound. See the
[motion admission contract](TreeOverset.md#continuous-rigid-motion) for the
path definition and the forward/inverse bound. It does not infer motion from
unbounded endpoint interpolation or silently convert a rounded render mesh
into an exact geometric witness.

`RigidPose::At` caches one exact isometry. `Then` composes it without rewriting
material coordinates. `PosedGeometryView` borrows the original element and
retains that pose for point tests, clipping and union coverage. Both ordinary
world points and points expressed in another exact pose can be tested; the
second form avoids intermediate world-coordinate rounding at shared faces.
Canonical pose encodings contain the exact rational coefficients, permitting
distributed agreement without relying on a hash. Composition keeps a fixed
number of coefficients, but their bit lengths remain part of arithmetic cost.

`PreparedSimplex::Prepare` takes an owning exact snapshot of one P1 simplex
and optional rigid pose. It caches validation, material/world coordinates,
material halfspaces, outward bounds, and the rigidly preserved measure for
supported volume cells. Copies share immutable data. Later changes to the
input coordinates do not change that snapshot; preparing a new geometry or
pose requires a new snapshot. Point, clipping and union queries reuse it
without revalidating or transforming the same nodes for each BG cell.
Query-specific clipped polytopes and mixed-pose halfspaces remain temporary
local scratch. Unsupported, degenerate and inverted statuses remain explicit.

Clipping skips a box plane only when the cached outward bounds prove that
the whole simplex satisfies that halfspace. A whole-contained cell reuses
its exact measure. Closed contacts and all unresolved exact tests are
preserved. Exact identity poses bypass transform arithmetic; an approximately
identity matrix does not qualify. These shortcuts change work, not geometric
admission or interpolation-error bounds.

`PointCell` distinguishes inside, boundary, outside, unsupported, degenerate
and inverted geometry. It returns approximate reference coordinates plus
outward enclosures for barycentric weights. For an embedded segment or
triangle, being slightly off its represented line/plane is outside, not an
implicit projection tolerance.

`ClipCellBox` preserves closed contacts, including point/edge intersections
with zero measure. `Covered` means every corner of the query box lies inside
the accepted convex simplex. A rounded zero clipped measure does not mean
there was no geometric contact. `SweptBounds(radius)` pads nodal bounds outward
for a supplied bound on **every** material point's displacement throughout the
interval. Endpoint poses alone do not establish that bound.

`InterpolateScalar` combines enclosed shape weights, nodal values/errors and a
separate supplied bound on the difference between the nodal FE field and the
intended continuous field. Thus exact coordinates/predicates cannot remove
FG-to-BG interpolation uncertainty. Infinity tags for solid/exterior regions
are not valid numeric interpolation inputs; classification and finite values
must remain separate in TreeOverset.

## Local union coverage

`CertifySimplexUnionBox` first clips each local simplex once. If the summed
exact measure is below the box measure, subadditivity proves absence of
coverage even for overlapping input. If the measures are equal, it checks
candidate pairs for positive intersection measure, using conservative bounds,
an exact separating-face test, then clipping for unresolved pairs. A separating
face puts one whole simplex in the nonnegative halfspace and the other's
vertices in the nonpositive halfspace. Convexity confines the intersection to
the plane, which has zero volume. Face normals alone need not find every 3D
separation; clipping still handles unresolved pairs. Zero-measure shared faces
are allowed. Only after
that local disjointness check does an exact measure sum certify coverage.
It never assumes disjointness from a caller flag or a mesh-type name.

Positive overlap or excess summed measure uses the general path: subtract each
convex simplex from the remaining query box using exact halfspaces. Prepared
halfspaces are reused. It supports XY-plane Tri3 unions in 2D and Tet4
unions in 3D. Duplicate or overlapping supplied support is allowed: no
disjoint-interior assumption is smuggled into a summed-volume check. A
positive-measure box is required.

The certificate is complete when no positive-measure remainder survives. The
input is a finite union of closed simplexes; any missing point of a closed
full-dimensional box would have an open relative neighborhood of positive
measure. This is why removing zero-measure subtraction fragments is valid for
this coverage question. It would not justify a lower-dimensional target-box
certificate, which this operation rejects.

The resource cap bounds retained convex pieces. Reaching it returns
`Uncertain`, which cannot justify a BG hole. Query support must still be
complete: the kernel cannot detect omitted remote cells. Computation and
storage depend on the local supplied support and retained pieces; use the
overset regularity/incidence contracts to bound those inputs. No distributed
search, numbering, mesh ownership or MPI is hidden in these scalar kernels.

The early subadditivity rejection can decide absence even when general
subtraction would hit its piece cap. Partition preparation uses O(K) local
scratch for K supplied cells. The simple local sweep can perform O(K²) scalar
box comparisons; counters report those comparisons, exact overlap tests and
whether a partition certificate was used. A tighter cost needs a local
incidence bound. No global mesh or unchecked nonoverlap assumption is added.
`boxPlaneClips` counts performed box-plane clips; `wholeContainedCells`
counts cells whose cached bounds avoided every box-plane clip.

Maintained tests cover analytic clipping areas/volumes, boundary tangencies,
subnormal-coordinate signs, inverted/degenerate input, all P2 refusals,
interpolation error, outward sweep padding, six-tetrahedron cube coverage,
duplicate support and an overlap-plus-gap case that defeats naive area sums.
Mapped-cell inclusion adapters and distance-to-boundary certificates remain
separate implementation work. [TreeOverset](TreeOverset.md) routes complete
distributed FG support and carries finite field errors into the BG stack.
