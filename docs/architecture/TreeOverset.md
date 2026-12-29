# CPU tree overset assembly

## FG hole policies and shared BG scores

The default FG policy B is `SharedQ1Boundary`. Select `Staircase` for A.
Both policies feed the same solid-union-selected-FG BG coverage test.

`SharedQ1Boundary` combines one common whole-leaf permission for tagged or
reserved BG leaves with strict shared-score bounds on finite leaves. A leaf
is categorical if any geometrically available component lacks a complete
finite patch, or any solid reservation is present. All receivers see the same
mode and base owner. A unique reservation takes precedence; multiple
reservations reject FG. Otherwise the usual corner plurality chooses the
owner. An all-abstaining tie may use the minimum supplied FG nodal nomination
per candidate, then body ID. This is a shared priority heuristic, not a new
distance value at a BG query point and not requester-specific self preference.

Every selected cell certifies its complete outward AABB guard padded by
`mu+clearance/2`. Each touched categorical leaf must permit its body. For a
finite leaf, every locally possible competitor must have a strictly positive
gap over every guard/subpiece intersection. `GapLowerOnBox` bounds these
restricted multilinear pieces by outward evaluations of their box corners,
with the coefficient range as an additional bound. This is local arithmetic
on fetched BG data; no FG-interior donor search is performed. It avoids
charging a complete-cell sampling radius and does not continue numerical
scores through solid or exterior tags. Closed contacts are included.

If two moving FG cells approach within the requested clearance, their guards
share a midpoint. A common categorical owner or opposite strict finite
preferences exclude simultaneous acceptance there. Foreign-solid reservation
and the BG cover certificate remain independent obligations. The selector
does not assume that a whole boundary-crossing leaf is geometrically solid.

The manager uses `SupportRadius` to include the cover and guard padding.
Callers constructing a `SpatialOverlay` directly must also use that radius.

`SharedDistanceField` constructs four bilinear pieces in 2D or eight trilinear
pieces in 3D. Its 9/27 knots preserve the nominal value and error of each
actual leaf corner. A tagged corner, including one with no sample for the
body, stays unresolved on every incident leaf. Other boundary knots restrict
the coarsest incident trace. The remaining synthetic knots average the
appropriate geometric corners. A nonzero basis weight needs a finite input.
The exact clipped dyadic endpoints identify zero weights before interval
arithmetic. A query extending even one ULP off a trace includes that side.

The manager promotes face-only sizing to face-edge 2:1 for either shared
policy in 3D. It preserves full balance requests and checks the actual
octree on initial admission and after adaptation. A standalone field also
checks actual balance. Face 2:1 suffices in 2D. A reusable layout pins the
tree publication and ownership, while each field binds the root and epoch.

Each source leaf has at most one record per body. Construction rejects
duplicates before evaluating the corner patches. The field owns the immutable
trace rows and one categorical label per owned leaf. Reusing a search layout
creates a fresh label identity. A foreign label handle fails validation even
when the two fields share their tree, revision and row count. Only the
internal trace construction route exchanges partial corner records.

`Assembly::ForegroundGuard` returns the physical box used by the FG selector
for an owned material row. `AssemblyMargins::GuardRadius` uses displacement
for A and outward displacement plus half-clearance for either shared policy.
`DecisionMode` distinguishes the staircase, all-node control, categorical
owner and finite-gap cases. Read the eroded permission for the staircase
and the base permission for a categorical decision. A finite-gap decision
uses the intersection of the individual guard and leaf. Its outcome depends
on that guard, so a single leaf owner cannot describe it.

`PiecewiseQ1::Evaluate` encloses the exact represented score in
`Q1Value::represented`. The FG interpolation adapter supplies each actual
corner's inverse-map, nodal and interpolation error. A synthetic knot or
query at q inherits the participating knot errors and adds physical target
variation. For each clipped piece the largest
`knotError(v) + variationPerUnit * max_q ||q - v||₁` bounds the convex
blend over the entire query box. Coordinates in this expression are
normalized. The outward coefficient includes the physical Lipschitz bound
L, root side and maximum absolute column sum of the root axes. Assembly
uses L=1 on finite support. A standalone field accepts an explicit L.
Manually created patches default to a unit root and L=1. Set
`variationPerUnit` with `PiecewiseQ1::VariationPerUnit` for other frames.
`Q1Value::TargetBounds()` expands the represented interval by this
`sourceError`. Strict gap tests compare the common represented scores.

`SelectSharedNodes` searches complete padded cell AABBs through the BG tree,
fetches only requested sparse field components, excludes foreign swept-solid
reservations, and accepts a sole possible body without a distance test. The original
`SharedQ1Nodes` comparison policy additionally requires each competing patch
to be finite. It tests every node against a variation margin derived from
the normalized cell bounds, guard padding and Q1 edge slopes. Repaired B
uses the restricted subpiece bounds above and avoids constructing these
per-cell nodal margins.

The selected FG masks feed the existing solid-union-FG BG cover certificates
and motion interval. A distance test alone never creates a BG hole. Unknown
finite data reject FG or the operation; no search miss becomes a certificate.
The A permission/gap calculation is enabled for diagnostics by default.
Set `AssemblyMargins::buildErodedPermission=false` to skip the gap query and
label exchange in B. Wall reservation and the common base owner remain
mandatory. Check `HasPermission()` before `ReadPermission()`, which rejects
a missing diagnostic. Staircase A always builds the eroded permission.

`AssemblyCounters::nodes` reports guard/point queries, selection time,
acceptance/rejection reasons and maxima for compared knot errors
(`maximumSourceError`) and gradients. The field and selection each report
logical remote payload bytes and separate `exchange` counters for local
bytes, payload transfers, packing, waiting and unpacking. Wait measures
the payload operation's `Wait()` call. Route setup is separate.

The default compact exchange sends actual corner data once. A topology
handshake unions the nonzero coarse basis slots needed by each peer per
remote leaf. Only those slots travel as occupied levels complete. Local
constraints read resolved patches directly. The final guard fetch includes
the categorical owner on the field route. `AssemblyMargins::eagerTraceExchange`
selects full halo refreshes and a separate owner transfer for comparison.
Both paths scan local leaves across occupied levels. Storage scales with
local and requested/served incidences under bounded body multiplicity,
contact grading and two-sided FG/BG size and aspect-ratio bounds. Each
active routing level also uses O(P) rank metadata.
The maintained tests cover shared traces and finite/unknown behavior in both
dimensions, partition changes, root/epoch mismatch rejection and fixed-mask
motion. Research runs, scripts and media live in the independent plan repo.

`Geom/TreeOverset` implements distributed reference-time assembly over a
`DyadicTree::DistributedDyadicTree<2/3>`. Its current certified geometry adapter
accepts XY `Tri3`/planar convex `Quad4` in 2D, positive `Tet4` and certified
original `Hex8`/`Prism6`/`Pyramid5` in 3D. Mapped volumes require the explicit
[whole-map and boundary budgets](P1VolumeCoverage.md); unresolved preparation
rejects coherently. Cauchy consumes the geometric donor routes through the
[shared multidomain controller](Cauchy.md#mesh-and-coupling-modes).
`TreeOversetManager` prepares and commits stationary CPU epochs;
`MotionInterval` admits continuous rigid paths over a fixed assembly.
P2 geometry is refused.

## Material input and native fields

At setup, Cauchy submits the ordered foreground list to
`MaterialWallDistance::PrepareBatch`. Nonmembers and wall-free bodies
leave their slots empty. Each fitted body supplies its competition set
and, when needed, a separate numerical wall set. Identical zone lists
share a search. The default point provider builds one distributed patch
index on the coupling communicator. The query slot restricts eligible
patches even when another mesh has the same source IDs or lies closer.
Every search round includes all ready sets. Only unanswered points expand
their radius. A rank with no points can still serve remote queries.

One node exchange checks the selected wall distances and supplies ghost
vectors for numerical wall models. RANS attaches the owned and ghost vectors
to a detached foreground in the original numbering. The input mesh stays
unchanged. Explicit HDF5 sidecars and the optional distributed BVH still
use their original mesh groups. They run before the joint validation,
with archive writes deferred until all results have passed.

`ForegroundSnapshot::CaptureBatch` pins each immutable mesh publication,
records the owned entity order and freezes field data per node. The nodal
value/error columns and cell interpolation error must belong to the matching
entity spaces. Required ghost nodes use the existing sparse halo route.
`MaterialRows` indexes the captured blocks. A local element view is
materialized on demand. It has one body, a persistent native ID, its P1 type,
coordinates, field values and boundary face masks. No native interior element
is added to represent the solid. The native mesh owns the original face
ordering, wall zones and parent adjacency.

Standalone capture uses the FG communicator. The Cauchy controller supplies
one slot per body on the coupling communicator, empty on nonmembers. The
owner in the overlay is the **coupling rank** and the submitted row. The
native cell row is separate. Empty ranks still serve every common round.

### Material validity and transfer sites

A committed epoch certifies its complete immutable FG blocks. The manager
alone may reuse this result while capturing the same native state in the
same body slot under its inherited root, seam and geometry settings. The
same transaction can also reuse it immediately after native redistribution
of nonperiodic cells, whose ordered node cones and coordinates follow their
parents unchanged. Periodic recuts are checked again. A public standalone
overlay, initial assembly and restart always start cold. No certificate
is serialized. A failed candidate leaves the prior epoch untouched.

Reusing validity skips only original and logically snapped shape validation.
Each assembly still checks material fields, posed bounds, symmetry and
motion, rebuilds contacts and exchanges support. The CSR count and fill
passes use one shared counter per leaf. Sorting the filled rows by material
handle restores the serial order. Directory queries run in bounded blocks
and the controller drains their results in original source order.

For additional handoff and CFV transfer sites, `MaterialInterior` borrows
the unchanged input cell. It requires strict interior membership. A mapped
cell must first pass the injectivity check even in a standalone rule. For
a fitted RANS sample, the inverse pose puts the query in the original
material frame. An exterior point contributes no distance. A contained
point needs certified interpolation weights and errors. Each worker can
keep up to 32 mapped inverses keyed by overlay publication and handle.
An unresolved inverse remains an error.

### Physical region

The oriented fitted walls define one closed solid per body relative to the
computational domain. The input must be embedded, consistently oriented and
conforming. Material cell interiors within each FG must be disjoint and
lie outside its solid. Self-intersection testing is an optional ingress
check. Positive P1 certificates and the distributed vertex-link check do
not prove all of those global hypotheses. A wall-free mesh has no solid.

`FittedSurface` routes directed vertex links to deterministic owners. Each
link must be one cycle, or a path ending on a declared symmetry seam. The
2D equivalent checks oriented endpoint pairs. The seam lies on a nonperiodic
slip side and supplies logical closure only. A nonzero tolerance requires a
fixed, representable material coordinate plane. Support predicates use
its common projected image, with validation of the resulting cells.
Numerical donor data stay on the original geometry. Inputs needing actual
cutting or repair must be prepared before import.

A possible wall intersection blocks the clear-leaf flood. Clear components
are formed locally over nonperiodic face neighbors, including 2:1 junctions.
The same component traversal is used in Cartesian wall preparation. One
representative per local component gets a side from ray parity against
the distributed original faces. A rank-local BVH and exchanged rank boxes
limit these queries. A rank with no requests can still own wall facets.
No whole wall is replicated. These components have no bearing on ACM
pressure anchors.

In a contact leaf, use a certified off-wall probe. A material hit, including
an inactive parent, certifies exterior there. A miss requires parity.
At an actual query site, transform back to the body's reference pose and
test the segment from this probe using the complete padded local facet
handles. For a moving pose, a point inside the solid must have a reference
position within the admitted displacement of that very site. Check the
exact maximum coordinate displacement before using segment parity. Both
segment endpoints then lie in the convex padded leaf, including for a
rotated root. Crossing parity changes the side. A point on the physical wall
is always solid for donor eligibility. A swept-clear certificate can answer
for a whole leaf. Solid, BG hole and missing donor are three distinct
outcomes.

Distance values are never regenerated or extrapolated into a solid or outside
the FG collar. The sparse BG stack stores the `2^d` corner samples per locally
relevant body, tagged `Finite`, `Solid`, `Exterior` or `Unresolved`. Finite samples enclose
nodal interpolation, supplied nodal errors and separate cell interpolation
error. A separate nominal value uses the interpolation weights and supplied
values alone; changing nodal/cell error allowances cannot change its priority.
Deterministic donor identity resolves shared-cell ties; the producer
must ensure consistency of the represented field.
An unresolved mapped inverse supplies no distance value. It cannot be relabeled
as an exterior certificate; that body cannot cast a finite vote at that corner.

Samples are exact dyadic locations mapped by the represented exact root
transform before FG interpolation. Nonunit roots use `ExactSample`; their
numerical coordinate exports are not substituted for the geometric point.
The unit frame retains its exactly representable numerical fast path. Supplied
nodal/FE errors and mapped inverse-weight enclosures still apply separately.

## Assembly phases

```mermaid
flowchart TD
    F[Owned native FG cells and supplied fields] --> S[Complete padded FG-to-BG incidence route]
    S --> R[Original wall contacts and clear-region labels]
    R --> D
    T[Owned BG leaves and SFC directory] --> S
    S --> D[Tagged field samples and solid reservations]
    D --> P[Base permission from reservation or distance priority]
    P --> G[Fetch and erode labels for A and diagnostics]
    G --> V[A - reduce swept-cell votes at FG owners]
    D --> Q[Construct shared finite Q1 patches]
    P --> B[B - check categorical permissions and finite guard bounds]
    Q --> B
    V --> A[Fetch selected activity through the retained route]
    B --> A
    A --> W[Exchange selected parent bits and extract support boundary]
    W --> H[Certify padded BG box against one body]
    H --> L[Apply optional minimum active lifetime]
    L --> E[Immutable masks, stack, witnesses and counters]
```

`SpatialOverlay::Build` traverses the BG tree directory for the padded box
of every real FG cell, including inactive cells. Each touched remote rank
receives one row per source. The wire record contains seven integer words
and 41 reals (24 coordinate slots, eight distances, eight nodal errors
and one cell interpolation error). A local source borrows its native row
and sends no geometry to itself. A count pass and fill pass build the
leaf-to-handle CSR without staging a flat hit list. Remote hits return
through bounded rounds. The owner stores a compact reverse pair per remote
hit with one record per distinct remote leaf. It can revisit its local hits
directly. The retained Runtime route connects unique imported rows to
their owners for masks and votes. A pose, partition or mesh change creates
a new overlay. The full search envelope must fit the root except at the
explicit symmetry closure.

Two coupling-wide rank count vectors size the imports and reverse references.
They are independent of the number of domain slots. The controller reduces
each vector once. The local directory walk and CSR count and fill never
post traffic. Every receiving rank checks its import count and every owner
checks the returned incidence count before publication. A rejected build
leaves the prior epoch intact.

`OversetSettings::maximumOverlayBytesPerRank` applies to one publication on
one rank. The retained table charge is the sum of the capacities of the
posed bounds, imports, remote leaf records and reverse pairs, plus the
forward CSR offsets and handle values. Zero disables this optional cap.
The pending packet count, queued bytes, box, length and request scratch
are reported separately. None of these counters bounds total RSS. The
source mesh, node fields, temporary topology, Runtime route internals,
numerical solver and simultaneous old and candidate publications also
consume memory.

Only a distinct numerical wall set needs field values beyond the original
geometry packet. `PrepareWallSampling` validates publication identity and
agrees the field selector for all foregrounds. Local samples gather the
second field directly from the original nodes. A ragged transfer on the
existing unique-row route packs a row only for a requested distinct field.
Unrequested local slots have zero width. The result retains the read
lease through the sample callback. Shared selections use the original
competition field without a second payload.

The coupling context also keeps one contract/pose/domain entry per global body.
For B bodies, replicated control storage is O(P+B), not O(P) independently of B.
The usual bound assumes B is fixed or O(P); bounded local overlap alone does
not establish that condition. A domain count proportional to global cells
would need a separate distributed domain catalog.

`RootGeometry` bridges world boxes and integer lattice boxes with outward
exact-affine bounds. It computes the inverse of the represented axes rather
than assuming a floating rotation has an exact inverse equal to its transpose.
Floor/ceiling endpoints preserve closed contacts. False candidates remain
conservative. Geometric safety does not depend on distance priority.

For body `i`, let `mu_i` be a predefined displacement budget, `s` the BG
overlap and `tau` the FG clearance. Overlay padding is at least an outward
bound for `s+mu_i`.

1. Reserve a BG cell for any solid possibly meeting its `mu_i`-padded box. A unique
   reservation wins; multiple reservations forbid every FG. Simplex/planar
   contact is exact; a mapped candidate is retained unless certified outside.
   A capped mapped exclusion therefore reserves conservatively. Otherwise select
   available swept FG support by corner plurality. Each corner votes for the
   smallest finite nominal distance at that point; equal scores use body ID.
   Vote ties prefer the lower complete corner mean and then body ID.
   With all corners abstaining, B uses the supplied nodal nomination before
   body ID. A uses body ID directly. A sole candidate keeps its permission.
2. Query candidates for each BG cell's `tau` neighborhood, then test physical
   distance of the represented affine cells before fetching their base labels.
   Outward lattice/world-AABB extras do not define the gap. The distance kernel
   uses an outward numerical filter for the unit frame and exact fixed-dimension
   quadratic minimization otherwise; exact threshold contacts are retained.
   Counters separate candidate pairs, distance rejections and requested labels.
   Erase labels meeting a different nonnegative base label. Every decision reads the
   same base publication; erosion results never feed another erosion decision.
3. **A** reduces votes by minimum. Every BG leaf touching the complete
   `mu_i`-expanded FG enclosure must permit body `i`. **B** uses the base
   permission for categorical leaves and the shared finite gap bounds
   elsewhere. Its guard includes half the clearance. Step 2 supplies
   diagnostics for B.
4. Blank a BG cell only when the padded leaf is covered by **one**
   body's closed support, the union of its solid and selected material.
   Apply competition and the optional
   [minimum active lifetime](#minimum-active-lifetime-for-background-leaves)
   after geometric certification. A proven solid-only box takes priority.

`SupportBoundary::Publish` consumes the final FG candidate flags after
handoff or replay. One batched native halo supplies the other parent at
partition cuts. Occupancy is one on the solid side, zero in exterior
space and equal to the selection flag in a material cell. A face remains
exactly when its parent bits differ. Opposite selected parents cancel.
This removes an attached wall from the support boundary while keeping it
in the physical classification service. Deleting a wall-adjacent cell
exposes its original wall again. The same rule handles disconnected
selections, internal pockets and a completely active shell. Standalone
cell fixtures lacking native incidence join coincident original faces
by body and oriented vertex order and return the cancellation bits.

`SupportBoundary::Evaluate` rejects any possible residual face intersection
with the **open interior** of the padded leaf using an outward world box.
Positive witnesses must belong to the actual query. A solid or wall
center and a selected cell containing the exact center qualify. The
vertex shortcut requires an exactly represented axis-aligned lattice
and a vertex strictly inside the unpadded leaf. An overfetched parent
can have a vertex in a corner of a rotated leaf's world box while its
whole patch misses the leaf. The routed list need only cover the actual
padded leaf. A connected interior disjoint from the support
frontier and meeting the closed support lies entirely inside it. Closure
includes exact tangencies. On a symmetry side the same argument applies
relative to the root. A rotated world enclosure or unresolved bilinear
contact can keep extra BG cells active. Neither case grants a hole.

Within one assembly, repeated material-cell/lattice-corner queries share the
same tag, persistent donor, represented score and interpolation-error interval.
FG hole A reduces all local incidences to one minimum vote per material cell
and serving rank. B queries the shared Q1 field over its entire guard. When
all nodal gap enclosures on a finite leaf have one strict positive sign or
have nonpositive upper bounds, the convex Q1 weights decide the sign on
every touched subpiece. Mixed bounds use the restricted piece test.
The overlay's retained owner-side hits also serve smaller guard and
placement-anchor queries after filtering against their own bounds.

Each update obtains new base labels, selected FG cells and BG witnesses.
The gap neighborhood and its remote-row route can be shared by consecutive
epochs with the same tree publication, root frame and physical clearance.
Each consumer reads fresh local base rows and fetches each required remote
base row once per serving peer. Topology, ownership, root or clearance changes
rebuild the neighborhood. Scratch and retained support scale with the
material and leaves owned, requested or served on that rank.

Mapped geometry is admitted through `OversetSettings::geometry`. Contact
with a warped Quad4 uses conservative subdivision of the original map.
At the depth bound a separating projection can still exclude the control
hull. An inconclusive result keeps the possible contact. Point classification
uses original P1 face crossings. Interpolation still requires the mapped
inverse and its error bounds. A bounded cache limits predicate scratch.
A single uncontested B foreground can omit unused corner traces when gap
diagnostics are off. That choice leaves physical classification, retained
masks, handoff and support certification in place.

Steps 1--3 give foreign-solid exclusion and strict FG separation for every
admitted displacement. Step 4 gives fluid coverage and overlap when forward
material displacement and inverse displacement on bounded reference solid/FG
support both stay within `mu_i`. Masks, material IDs, topology and ownership
must remain fixed throughout the interval. `Assembly` supplies the reference
certificates; **it does not admit a trajectory by checking a few poses**.
`MotionInterval::Admit` establishes these assumptions for its supported rigid
paths before they become a moving interval. Adaptation/repartition occurs at
stationary update boundaries.

Arrays and routes belong to retained immutable publications. Reads pin mask
arrays; preparing a replacement leaves the previous publication usable. This
is preparation, not a coordinated solver-field commit protocol.

## Continuous rigid motion

`BodyMotion` provides a center, reference support radius, two Cayley vectors
`q0,q1`, and an endpoint translation `v`. At normalized time `lambda` in `[0,1]`,
the placement is

`T_lambda(x) = c + R(q0+lambda*(q1-q0))*R(q0)^T*(x-c) + lambda*v`.

Here `R(q)=(I+K(q))*(I-K(q))^-1`, with `K(q)` the skew cross-product matrix.
This is an exact rational rotation on the represented real coefficients. For
2D, only the z component of `q` is nonzero. Rational evaluation avoids relying
on a trigonometric library's rounding behavior. `PointCell` transforms a query
back to the original geometry with exact rational arithmetic, preserving its
reference coordinates and interpolation weights. Posed point/cell bounds are
outward enclosures; approximate rendering coordinates are not certificates.

The matrix identity `R(q)=2*(I-K(q))^-1-I` and
`||(I-K(q))^-1||_2 <= 1` give
`||R(q)-R(p)||_2 <= 2*|q-p|`. Thus on a reference support ball of radius `r`,
the entire path has displacement at most

`2*|q1-q0|*r + |v|`.

The scalar calculation rounds upward. Admission verifies every supplied
FG vertex lies in the reference ball. Nonnegative P1 shape weights bound
the complete material map, including each physical wall. The maximum
radius of an enclosed solid is attained on its boundary. A planar seam
closure is contained in the convex hull of its rim. The admitted motion
must preserve this closure and respect the predefined `mu_i`. Since each `T_lambda` is an isometry,
`|T_lambda^-1(x)-x| = |T_lambda(x)-x|` at the same reference point, so this also
provides the required bounded-support inverse displacement. The hypotheses
hold for every time, independently of any finite pose sampling.

For the quarter-turn preset, Cayley parameters from 0 to 1 describe 90 degrees.
Intervals of width `1/160` with `r=9/32` have bound `0.003515625`, below a fixed
`mu=1/256` with zero translation. Smaller radii or later rotation angles do not
change that configured budget. Translations consume the same fixed allowance.

Paths and radius contracts are agreed on all coupling ranks. The interval
retains the exact assembly publication, carries distinct begin/end time IDs,
and rejects reuse against another publication even when row counts match.
Its point queries accept only `lambda` in `[0,1]`.

`SpatialOverlay::Build` accepts a current `RigidPose` per body; omitted poses
are identities. The pose is an immutable exact rational isometry. Material
nodes, persistent IDs and supplied distance/error coefficients remain in their
original mesh frame. Bounds used for routing enclose the posed cell, while
point tests, physical side tests and support witnesses use the exact posed
geometry. Independently rounding transformed vertices would change the wall
and could open cracks; those coordinates are never certificate input.

At the next stationary update, pass `interval.Poses(1)` to the new overlay.
This composes the admitted world-frame motion with the existing body pose.
`MotionInterval::Admit` checks the **currently posed** FG vertices against
the new world-space reference ball. The new displacement allowance is measured
from that current assembly, not from the original material frame. Material
geometry is never numerically rebased by this path. Poses must preserve XY in
2D. Coupling ranks agree on their canonical exact coefficients, with a length
check and elementwise reduction; agreement does not depend on a hash.

Cache `interval.Poses(lambda)` once per requested time location. Reuse those
poses in `PosedGeometryView` queries; convenience per-cell interval methods
reconstruct them and are not the bulk-query path. `PointCellFrom` can take an
exact posed receiver without first rounding it to world coordinates. Its
interpolation weights remain those of the donor's original element.
`ReferencePointFrom` returns an outward enclosure for numerical evaluation in
the donor's original physical frame. Its width contributes to the downstream
coordinate/transfer error contract. It is not permission to enlarge the donor
containment predicate.

Preparing the replacement overlay still refreshes complete local support.
Cached hole reuse, solver GCL terms and time-specific facial routes remain
separate responsibilities.

## Stationary epoch publication

`TreeOversetManager<dim>` owns a stable publication slot. `PrepareInitial`
captures native material fields, optionally adapts BG from supplied world-space
size supports, assembles masks and admits the next complete rigid interval.
`PrepareNext` starts at the committed interval's endpoint poses and keeps its
predefined margins. It repeats the distributed moderator locally, repairs
placement when the configured policy requests it, recaptures migrated native
fields and reassembles ownership-dependent routes. BG leaf changes use the
existing incremental refinement/coarsening/balance implementation; the current
moderator/cover refresh is a full local pass, with no surface-only cost claim.

After migration the manager measures the configured work weights and FG
locality and checks hard targets again. Weighted load is a work proxy, not
measured CPU time; exact arithmetic can cost more for one body's represented
pose than another's. Every body communicator is validated against coupling
membership before domain-only capture begins. Native fields follow the native
mesh transition, including nodes, faces and ghost closure. Wall identities
follow the native topology. The new epoch reconstructs local surface
certificates before publication. Targets outside a fixed domain communicator
still reject. Publication does not mutate the source mesh facade or field slots.

`PreparedOversetUpdate::Candidate()` supplies the final geometry/distribution
to a consumer. `Source()` retains the previous epoch. The optional
`BackgroundRepartitionRoute()` maps the explicitly retained
`BackgroundRepartitionSource()` to final BG rows; it does **not** include AMR
prolongation, restriction or newly activated-cell initialization. Those numerical
operations remain consumer preparation responsibilities.

`AssemblyEpoch::BackgroundCells()` supplies the native Cartesian cell/field
association. When BG topology and ownership are unchanged, the manager reuses
both the Cartesian publication and this exact entity order across mask/pose
updates. Adaptation or redistribution creates a new association; old epochs
keep their old fields and halos valid. A new active mask still has a new
assembly identity even when the underlying BG field order is retained.

Construct managers collectively in the same order on one coupling context.
The coupling root allocates and broadcasts a unique manager number, leaving
MPI tags available for mesh migration. A separate serial identifies each
preparation from the current epoch. Building active views, attaching a
consumer, committing and discarding agree on the action and preparation
before starting their respective collectives. Several pending preparations
can share epoch and time IDs. Use each pending handle on the same ranks and
only destroy a moved-from handle.

Consumers attach an owning state token and a local validation callback after
completing their field transfers and plan construction. `Commit()` checks the
unchanged destination epoch, source/candidate mesh publications, field value and
layout versions, and consumer readiness collectively before one nonthrowing
epoch-pointer assignment. Consumers obtain the complete bundle through that
epoch; separately held external solver handles are not automatically published.
The callback runs outside the publication lock and may read `Current()`.
It must be read-only and local. After validation the manager locks the
destination, checks live wrapper bindings and registered slots, and votes
on readiness even when optional Runtime preflight is disabled. Finish
stationary field writes before preparing an update. Wrapper replacement,
movement or mutation during preparation invalidates the pending publication.
FG members complete their subgroup work before the coupling vote.
An exception pointer carries failure independently of its text or type.
The publication bundle owns geometry and consumers separately. A consumer that
depends on an epoch retains `GeometryOnly()`; `ActiveAssembly::Build` takes this
dependency view automatically. Geometry does not own its consumers, preventing
reference cycles when a facial plan retains its source assembly. Discarding a
candidate releases its consumer token and validation closure. Retained external
epoch handles intentionally keep their complete published bundle alive.
Geometry-only clients explicitly call `Commit(false)`. A PDE application must
not use that bypass as evidence of completed field/stencil preparation.

Coherent preparation/validation failure or `Discard()` leaves the current epoch
unchanged. Retained old epochs remain readable after a successful commit.
Concurrent preparation commits from the same source reject as stale after one
succeeds; an expired manager destination also rejects. Calls and source writers
must be serialized, with previous asynchronous operations drained. Transport
failure during divergent MPI is outside this rollback contract.

Counters retain each of the at most two assembly/overlay passes and placement
measurements, so a repartition-triggered reassembly is not hidden from workload
accounting. Native mesh/field transition traffic is not yet included in the
geometry-only payload counters. The manager tests include delayed field edits,
consumer rejection, old-epoch retention, fixed-margin endpoint composition,
BG refinement and missing communicator members at np1/2/4/8.

## Work and communication contract

`UnifiedPartition::Prepare` evaluates positive weighted bundles on the current
BG curve. Each owned FG cell deposits its weight at the BG leaf
containing the arithmetic mean of its material nodes after posing. Each BG
leaf also contributes maintenance, activity and serviced-incidence work.

The placement query maps the exact posed mean into the normalized root frame.
It reuses the overlay hits locally. A leaf disjoint from the outward FP64
point enclosure is rejected. A leaf containing that entire enclosure qualifies.
Partial intersections require exact point containment in the closed dyadic
box. On a shared boundary the lowest containing SFC interval wins, including
at a coarse/fine junction. This takes one pass over existing hits and adds
no communication. Interaction and safety queries use the complete material
support. Setting `balancedCuts=false` evaluates migration
to the current cuts without changing BG placement.

`OversetSettings::weights` uses additive costs. The defaults model one
geometry update followed by repeated implicit iterations. In FG-cell units,
the numerical proxy is `activeFG + 0.75 * activeBG`. The ratio is a configurable
estimate. An active record pays its base plus its active increment.

| Record | Base | Active increment | Active total |
|---|---:|---:|---:|
| FG cell | 64 | 960 | 1024 |
| BG leaf | 48 | 720 | 768 |

Each serviced FG incidence adds one unit to its BG leaf, including
support for inactive material. A hole retains 1/16 of the corresponding
active cell cost before incidence charges. Scaling the two active increments
together changes the assumed number of sweeps per update. Set the two
increments independently when measured BG and FG operator costs differ.
Use the same weights on every rank. The 10% policy limit applies to the
combined model. Inspect active-only work and phase time separately when
calibrating it.

`Current()` measures actual rank work and FG-only `rho`, the fraction of FG-BG
incidences crossing ranks. `rhoAnchor` predicts that fraction if FG records
follow their anchors under the current cuts. `Candidate()` predicts both work
and locality under the proposed cuts. The work model includes inactive maintenance and can be
configured; its load balance is not a measured wall-clock balance guarantee.
No global cell list is collected: anchor routing, weight deposits and returned
codes use the tree and retained Runtime routes, with O(P) rank/cut metadata.

`PartitionPolicy` independently configures load/locality limits, hard or soft
acceptance, early trigger fraction, cadence, cooldown, minimum benefit and a
migration-count budget. The defaults are 10% load excess and 20% FG incidence
locality. Hard violations are checked on every update, including between
scheduled soft checks. `AssessCurrent` first measures the need for a proposal.
On a retained epoch the manager still computes current work and both locality
measures, and skips material deposits, cut construction and target prediction.
The same measurement runs after a migration and full reassembly. The
`OversetSettings::eagerPartition` control requests proposals on retained
epochs for comparison. Direct `UnifiedPartition::Prepare` callers can supply
a collective predicate and check `HasCandidate()` before reading a proposal.

Unified placement defaults to `CutRule::NearestPrefix` with earlier midpoint
ties. Set `OversetSettings::cutRule` to `FirstCrossing` to reproduce the old
cut selection. `CandidateMissesHardTarget` describes the evaluated placement.
Other legal cut vectors can satisfy the limits. One proposal produces Retain, Repartition or Reject;
an infeasible hard target does not silently widen a tolerance or start a retry
loop. Decisions and policy controls are agreed on the coupling communicator.

`NativeForegroundTargets` binds proposed ownership to a captured native FG by
body, persistent ID and represented geometry. `PrepareNativeMigration` applies
those targets through `PreparedMeshTransition`, including primary topology,
ghosts and registered native `EntityField` companions. It translates actual FG
communicator ranks into coupling ranks; reversed subgroup ordering and absent
domains are supported. Targets outside the existing FG communicator are
rejected collectively. Changing domain membership is a separate operation.

`NativeFieldBundle` is a typed registration catalog over existing host arrays.
`EntityField::ForkHostSlot` creates an independent publication slot while
retaining the current schema and storage. Migration publishes only to private
candidate slots and preserves table strides, padded capacity or CSR layout.
Source field handles remain associated with their original mesh. Forking is
not a deep value copy: finish writers before preparing and publishing a
transition. The material overlay is derived from the migrated FG publications.

The returned native migration is a prepared candidate. The caller must still
rebuild final ownership-dependent assembly/routes, verify accepted metrics and
coordinate the whole overset/consumer epoch publication. A successful local
mesh preparation alone is not that transaction. Tests cover predicted versus
actual weighted work/locality, persistent-ID mask and field preservation,
reversed subgroup ranks, empty owners and injected preparation rejection.

For `N_r` owned BG leaves, `M_r` owned material rows, `I_r` local or
remote incidences and `J_r` requested/served gap neighbors, count tree
visits, material point and box tests, residual face tests and `J_r` gap
tests separately. There is one local clear-leaf scan per wall-bearing
body using O(`N_r`) reusable scratch. Charge the wall-link sort, local
BVH, local component representatives, ambiguous probes and their
actual ray fanout and candidate counts separately. A fragmented
distribution can increase these costs. The implementation makes no
surface-area-only or changed-set-only claim.

Bounds on aspect ratio, local FG size variation, both BG size bands, motion
radius relative to mesh size, body multiplicity and served-owner work can make
`K` and per-entity incidence constant. 2:1 face balance alone is insufficient.
Exact arithmetic also depends on the bit lengths of the represented input. Geometry/size admission remains required before quoting a
regular-regime bound.

Pose preparation stores twelve exact scalar coefficients per body, plus small
replicated agreement metadata. Bulk queries do not retain the full motion
history. General compositions can grow rational bit lengths; the arithmetic
cost must include that growth. Consecutive Cayley increments about the same
center telescope exactly, so the quarter-turn preset can also be specified by
its absolute current Cayley parameter without accumulating node rounding.

Counters separate issued/served incidence, tree visits, geometry payload,
headers, route requests, vote/active/gap payload, stack entries and predicates.
Payload bytes count remote logical arithmetic data only; loopback, MPI framing
and Runtime control exchanges are separate. O(P) directories/count metadata
are allowed; no global-entity-sized production array is used.

For common aligned roots, positive binary scales preserve exponent-safe
bounds exactly. Extreme endpoints fall back to rational enclosure, as do
general affine maps. Repeated rigid motion uses the represented pose
without rebasing material vertices.

Maintained tests include isolated-collar preservation, solid interior holes,
near-contact reservations/gaps, fixed-mask translations, independent finite
coverage/separation oracles, dislocated/scattered ownership, Morton/Hilbert
equivalence, empty body lists and 3D simplex support. Motion tests add exact
quarter-turn geometry, reference-ball checks, fixed masks, full-path budget
rejection, rank disagreement and stale-publication rejection. Posed assembly
tests compare a transformed material mesh against an independent exactly
representable world-coordinate fixture, then continue into a second interval.
Small global
analytic test vectors are independent oracles, not production assembly.

## Active cell and face traversal

`ActiveAssembly<dim>::Build(epoch, farZones)` prepares a CPU operator view for
BG and each locally present native FG domain. Each body supplies its explicit
overset far-zone set. It binds activity by persistent FG identity to the exact
captured native owned order, then uses the domain's ordinary `EntityField`
halo to populate only requested ghost masks. Absent domains participate in the
coupling protocol but do not enter another domain's collectives.

`ActiveCellFaces::AcquireRead().HostView()` exposes a compact list of active
owned cells, their original face-slot incidences, and overset receiver faces.
Material numbering is unchanged. Inactive owned cells have empty operator
incidence rows. Each active incidence is one of `Neighbor`, `PhysicalBoundary`,
`OversetFar` or `OversetHole`. Only `Neighbor` contains an ordinary local/ghost
neighbor index; all other kinds carry the explicit absent sentinel. The
original slot and parent side preserve orientation and periodic occurrences.
BG incidences use the existing atomic coarse/fine integration patches.

Receivers belong to the active cell's owner, which can differ from the stored
face owner. An active-hole interface is therefore enumerated once, including
across ranks. An active-active interior interface remains an ordinary neighbor
on both sides. Solid-only BG receiver samples still require classification by
the subsequent geometry plan; the topological view does not invent a cut-wall
boundary condition. Likewise a physical root face with zone zero requires an
explicit numerical BC configuration before PDE use.

Keep the read scope through all CPU work. The publication retains geometry,
mask identity and entity order, and rejects stale source bindings. Preparing
an active view does not alter the source mesh. Attach the view with the rest
of the prepared consumer state before committing an epoch. Facial donor
containment and sampling are separate contracts; face enumeration alone is
not a completed exchange stencil or a CFD update.

## Facial geometry and donor routes

`FaceSamplingLayout<dim>::Build(active, layoutId, rule)` enumerates every active
overset receiver. With no rule it uses one exact face center; an explicit local
rule supplies reference locations and positive consumer-defined coefficients.
An empty rule result is rejected. FG geometry comes from each original cell's
Elements face slot, preserving periodic cell images. BG samples use atomic
integration patches in exact dyadic root coordinates. The layout retains its
active assembly and leaves numerical integration order to the consumer.
Cauchy uses `BuildByType` to freeze one template per domain and face type.
The controller obtains the rule and computes row offsets. Workers build
bounded pieces under the pinned mesh reads, joined in receiver order.
Arbitrary per-face callbacks still run serially.

`OversetFaceGeometryPlan::Prepare(layout, lambda, timeId)` constructs a separate
geometry plan at any admitted interval location. `GeometryPoint` retains an
exact represented centroid/reference-map point through poses and routing.
Canonical, bounded-length rational payloads use the existing Runtime variable
row transfer facilities; numerical donor coordinates carry an explicit
Euclidean conversion-error bound. This coordinate bound is separate from the
supplied distance interpolation-error certificate used by the moderator.

`VolumeDonorPlan` processes mixed-domain windows of up to 32,768 sites
under the configured request byte budget. A coupling-wide maximum
announces whether any rank has more work. Each window queries every
closed-contact BG leaf, including exact ties. Credited Runtime exchanges
carry canonical bytes only for remote leaves. A local candidate uses the
original exact point through its slot, including when the same site also
has remote candidates. The wire budget is checked for both with a digit
upper bound and exact formatting near a limit. Each reply explicitly
indicates a match, a miss or a solid. One worker merges a query's replies
in each credited batch. Only the final receiver coordinate is rounded
without computing a new error estimate. Donor error bounds remain mandatory.
Local workers touch distinct reply rows and keep bounded
predicate caches. A solid answer dominates all matches. All active FG receiver
points seek active BG; BG receivers seek active FG. No FG-FG donor search is
performed. Native FG donor rows are resolved from authoritative body/persistent
IDs once per active assembly. A represented solid point is recorded explicitly
as nonfluid; any other point without an active opposite-mesh donor rejects the
whole preparation. Each candidate returns an explicit result, and complete
receiver accounting is checked before creating common `DistributedDonorPointRoute`
objects. Ties use domain, persistent cell ID and current owner/row order.

Retained routes are keyed by assembly, exact time location and layout. Multiple
time plans can coexist; a changed mask, pose/time or ownership cannot validate
against an older binding. Solid-only sample classification does not implement
cut-wall BCs. Geom publishes stencils and native field associations. CFV
samples the donor reconstruction and Cauchy publishes receiver-frame packets.
See [equation fields and interface reconstruction](../guides/cauchy_multidomain.md#equation-fields-and-interface-reconstruction)
for admissibility, fallback and the two DITR slots. Geometry-only clients
can still exercise the same routes without a numerical operator.

Optional read-only phase observers on `Assembly` and the epoch manager expose
moderation, gap, selection, hole certification, motion and placement boundaries.
Observers must not communicate or mutate sources. All ranks agree whether an
observer is present. A repeated initial/repartition phase must be accumulated
by timing clients. Counters and observers do not change the geometry rules.
The hole phase skips residual faces outside the expanded coverage box
using cached outward bounds. `residualFaceTests` counts face queries.
`frontierRejects` counts blocked body candidates. Its subset
`uncertainCovers` counts cases where the first blocking test stopped at
the bilinear subdivision budget without proving either intersection or
separation. It does not count incorrect mask entries. A later facet or
subpatch might independently prove an intersection. Only proven exclusion
of the entire frontier and a positive witness permit a hole.

The moderator uses bounded point predicates and corner results, released
after evaluation. `preparedSimplexes` counts preparation of simplex point
predicates on that path. Coverage needs no per-incidence volume objects.
`localModeratorSeconds` and `localCoverSeconds` end inside the local
preparation stage before collective error agreement. These clocks include
OS scheduling and never enter geometric decisions or load estimates.

## Minimum active lifetime for background leaves

`AssemblyMargins::backgroundMinActiveIntervals` is an unsigned count of
committed motion intervals. Its default of zero applies the geometry decision
immediately. A newly active leaf has age one in its first interval. With a
minimum of two, it remains active for the following interval, then may become
an overlap hole as soon as current geometry certifies coverage. A mature active
leaf may become a hole on its first successful certificate. Loss of a cover
certificate activates a leaf on the same stationary update at every setting.
A solid-only cover of the padded box takes precedence over the hold.

Initialization and new refinement or coarsening keys use the instantaneous
geometry decision. The update counts consecutive active intervals for each
surviving (level, anchor) key. Repartition transports the prior committed age
to the new owner. Both placement passes, retries and independent preparations
read the same immutable committed source. Only commit advances the timeline.
Disabled lifetime requires no age storage or history transfers. Enabled
lifetime uses one saturated uint32 per owned leaf and reuses matching row
order for an unchanged tree. After a topology or placement change the writer
matches actual SFC intervals and levels; it routes active records across
changed rank cuts. The published BG hole set is a subset of the instantaneous
certified hole set. FG eligibility and motion margins use the same geometry.
`ReadGeometricWitness()` returns the first successful body's ID before the
hold and `ReadHoleWitness()` returns the final witness. With history enabled
the former requires a separate int64 per leaf and `ReadBackgroundAge()`
returns the saturated age. With history disabled the witness reads alias
the same array and age access rejects. Each stationary assembly rebuilds
the current support and tests coverage afresh, including after migration.
