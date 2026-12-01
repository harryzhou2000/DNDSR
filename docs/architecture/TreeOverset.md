# CPU tree overset assembly

`Geom/TreeOverset` implements distributed reference-time assembly over a
`DyadicTree::DistributedDyadicTree<2/3>`. Its current certified geometry adapter
accepts XY `Tri3` in 2D and positively oriented `Tet4` in 3D. General mapped P1
certificates, continuous-path admission, update transactions and facial PDE
exchange plans are separate facilities. P2 geometry is refused.

## Material input and native fields

`ForegroundSnapshot::Capture` copies owned cells from an `UnstructuredMesh`,
retaining their native entity order and source publication. It consumes
an `EntityField<real>` with nodal value/error columns and another with one cell
interpolation-error column. Required node values use the existing sparse halo
route. Padded field storage is accepted. A descriptor from another entity kind
or order is rejected even if its row counts match. The detached material copy
does not hold a mutable facade read across later stationary mesh updates.

Capture is collective on the FG domain communicator. Nonmembers omit that
capture and submit no records for the domain. Assembly is collective on the
BG/coupling communicator: a submitted record's owner is its **coupling rank**
and submitted local row. No domain-rank number is reused on another communicator.
Ranks with no FG, no BG or no queries enter every matching assembly phase.

`MaterialCell` distinguishes foreground volume cells and solid volume support.
The current single-record path requires the solid support union to equal the
solid defined by the original FG wall. Deriving that union from a general
distributed nonconvex wall is a region-adapter obligation; an arbitrary fan,
a negative distance tag or an outer solid approximation is not a hole witness.
A future adapter may separately provide complete outer reservation support and
certified inner cover support. Body IDs name an agreed ordered contract list.
Material persistent IDs are unique within each body's role and native mesh.

Distance values are never regenerated or extrapolated into a solid or outside
the FG collar. The sparse BG stack stores corner and center samples per locally
relevant body, tagged `Finite`, `Solid` or `Exterior`. Finite samples enclose
nodal interpolation, supplied nodal errors and separate cell interpolation
error. Deterministic donor identity resolves shared-cell ties; the producer
must ensure consistency of the represented field.

## Assembly phases

```mermaid
flowchart TD
    F[Owned native FG cells and supplied fields] --> S[Complete padded FG-to-BG incidence route]
    R[Distributed represented solid support] --> S
    T[Owned BG leaves and SFC directory] --> S
    S --> D[Tagged field samples and solid reservations]
    D --> P[Base permission from reservation or distance priority]
    P --> G[Fetch base labels and erase conflicts simultaneously]
    G --> V[Return every swept-cell vote to its FG owner]
    V --> A[Fetch selected activity through the retained route]
    A --> H[Certify padded BG box in selected FG union solid]
    H --> E[Immutable masks, stack, witnesses and counters]
```

`SpatialOverlay::Build` locates complete padded cell boxes through the BG tree.
It sends arithmetic headers to touched BG owners, then uses a Runtime
`RowTransferPlan` for geometry/error payload. The route is retained for reverse
minimum votes and forward active masks. Storage contains owned material plus
received incidences, never a copy of the global FG or BG mesh. Complete padded
material enclosures must fit inside the root. This is a checked, deliberately
stronger input condition for this adapter.

`RootGeometry` bridges world boxes and integer lattice boxes with outward
exact-affine bounds. It computes the inverse of the represented axes rather
than assuming a floating rotation has an exact inverse equal to its transpose.
Floor/ceiling endpoints preserve closed contacts. False candidates remain
conservative. Geometric safety does not depend on distance priority.

For body `i`, let `mu_i` be a predefined displacement budget, `s` the BG
overlap and `tau` the FG clearance. Overlay padding is at least an outward
bound for `s+mu_i`.

1. Reserve a BG cell for any solid meeting its `mu_i`-padded box. A unique
   reservation wins; multiple reservations forbid every FG. Otherwise select
   available swept FG support by deterministic priority: finite center upper
   distance bound, then finite corner bounds, then body identity. Infinities
   are not interpolated.
2. Fetch all base labels in each BG cell's `tau` neighborhood. Erase any label
   encountering a different nonnegative base label. Every decision reads the
   same base publication; erosion results never feed another erosion decision.
3. An FG cell remains active only if **every** BG leaf touching its complete
   `mu_i`-expanded enclosure permits body `i`. The reverse route reduces all
   votes with minimum. Centroid ownership is never a safety test.
4. A BG cell becomes a hole only if exact convex subtraction certifies its
   containing world box, padded by `s+mu_i`, inside one body's actual selected
   FG union represented solid. Duplicates cannot fake coverage. A resource
   cap returns uncertainty and keeps BG active.

Steps 1--3 give foreign-solid exclusion and strict FG separation for every
admitted displacement. Step 4 gives fluid coverage and overlap when forward
material displacement and inverse displacement on bounded reference solid/FG
support both stay within `mu_i`. Masks, material IDs, topology and ownership
must remain fixed throughout the interval. `Assembly` supplies the reference
certificates; **it does not admit a trajectory by checking a few poses**.
A controller must establish continuous-path assumptions before using it as a
moving epoch. Adaptation/repartition occurs at stationary update boundaries.

Arrays and routes belong to retained immutable publications. Reads pin mask
arrays; preparing a replacement leaves the previous publication usable. This
is preparation, not a coordinated solver-field commit protocol.

## Work and communication contract

Let `N_r` be owned BG leaves, `M_r` owned material, `I_r` sent/received material
incidences, `J_r` requested/served BG-neighborhood incidences and `K` maximum
local cover support. Work includes explicit tree visits, `I_r` point/box tests,
`J_r` gap tests and reported union-cover work. Preparation scans local BG leaves;
no surface-only or strict changed-set total cost is claimed.

Bounds on aspect ratio, local FG size variation, both BG size bands, motion
radius relative to mesh size, body multiplicity and served-owner work can make
`K` and per-entity incidence constant. 2:1 face balance alone is insufficient.
Exact arithmetic also has a bit-operation cost: support and piece caps bound
combinatorial work, not arbitrary numerical bit growth under unspecified input
representations. Geometry/size admission remains required before quoting a
regular-regime bound.

Counters separate issued/served incidence, tree visits, geometry payload,
headers, route requests, vote/active/gap payload, stack entries and predicates.
Payload bytes count remote logical arithmetic data only; loopback, MPI framing
and Runtime control exchanges are separate. O(P) directories/count metadata
are allowed; no global-entity-sized production array is used.

Maintained tests include isolated-collar preservation, solid interior holes,
near-contact reservations/gaps, fixed-mask translations, independent finite
coverage/separation oracles, dislocated/scattered ownership, Morton/Hilbert
equivalence, empty body lists and 3D simplex support. Small global analytic
test vectors are independent oracles and are not part of production assembly.
