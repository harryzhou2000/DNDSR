# CPU Cartesian tree mesh and conforming faces

`Geom/Cartesian/CartesianTreeMesh.hpp` prepares a Cartesian mesh from one
`DistributedDyadicTree<d>` publication and a fixed `CartesianRoot<d>`.
The root contains an origin, orthonormal axes and side length. Tree keys remain
integer geometric identities, independent of physical placement or SFC order.
All construction, query buffers and forwarded views in this module are CPU-only.

## Downstream read contract

Retain `mesh.AcquireRead()` through every use of its borrowed `HostView()`.
The scope owns the immutable publication and Runtime read leases. The descriptor
contains views and root parameters, with no per-face ownership/controller.
Mesh copies share the same publication; preparing a different mesh leaves old
read scopes valid. A borrowed descriptor alone does not extend lifetime.

The view separates an unsplit **box side**, numbered `2*axis + upper`, from a
**conforming integration face**. A coarse box side has two subfaces in 2D or
four in 3D when its opposite leaves are finer. With face 2:1, a cell has at most
8/24 integration faces; point/edge-only contacts are excluded. The cell-face
slot is never an Elements local-face number.

Owned cells have complete CSR `CellFaces` grouped by box side, with byte-sized
`2*d+1` side offsets. Required ghost neighbors carry keys, owner rows and cell
metrics. Ghost cell-face rows are not implicitly promised; reconstruction that
needs wider closure must request it separately. Face parents are two-slot
tables. A root face has the owned cell in slot zero and `UnInitIndex` in slot
one. Interior slot zero is the negative-axis-side parent and slot one the
positive-axis-side parent. Orientation is explicit in `FaceInCell`.

Face identity is its axis/level/integer-anchor `FaceKey`. Its authoritative
owner is the owner of the incident leaf with the first SFC code. Owned faces
precede requested ghost faces. Shared parents construct the same geometric key
and small reference-map code. Subface zero means a full side; codes 1..2/4
identify half-scale tangential patches in geometric axis-bit order.

The raw queries include `CellFaces`, `FacesOnBoxSide`, `FaceCells`, `OtherCell`,
`FaceInCell`, `CellKey`, `IntegrationFaceKey`, `CellCenter`, `CellVolume`,
`FaceGeometry` and `BoxSideGeometry`. These perform local bounded work, with
no tree traversal, dynamic allocation or MPI. `Incidence()` projects the same
buffers into the existing `Geom::CellFaceIncidenceView`, with configured root
BC zones, internal-face zones and no periodic bits. It does not fabricate an
Unstructured mesh publication. Metric/reference adapters and active selection
for an overset solver remain separate integration responsibilities.

`Build` requests actual face neighbors and validates complete 2:1 side
partitions and reciprocal parents before constructing Arrays. It rejects
unbalanced inputs, inconsistent roots or boundary-zone settings collectively.
Temporary cell/face maps and final compaction scale with locally owned/requested
entities. Local maps currently use sorted associative containers; their
O(N_local log N_local) preparation cost is distinct from constant-time FV loops.

## Size providers and updates

`SizeField.hpp` defines a local callback returning `SizeEnvelope{lower, upper,
version}` over an entire world query box. Providers must prepare distributed
support before evaluation; callbacks cannot perform MPI. A point sample is
not a certified box bound. Constant, box-region and minimum-composition
providers are available. A partitioned FG provider will use the same contract
after its distributed overlap/interpolation support is ready.

`PrepareSizeUpdate` refines until each affected leaf side is no greater than
the lower endpoint, while enforcing a prescribed positive minimum side and
maximum level. Incompatible requested sizes are rejected. Coarsening requires
all immediate sibling votes, provider permission over the complete parent,
any caller-supplied BC/stencil eligibility, and no adjacent leaf more than one
level finer than the candidate parent. This last check avoids repeatedly
coarsening and recreating balance-required leaves on an unchanged field.

Full mode evaluates every local leaf. Incremental mode evaluates only boxes
intersecting declared changed regions, including candidate parent boxes. The
caller must include every changed provider support in those regions. This
implementation still scans local leaves and runs complete face-balance queries;
the counters charge those scans explicitly. Refinement/coarsening returns a
new tree, followed by face 2:1 repair. It does not transfer solver fields or
publish a partially prepared Cartesian/overset state.

Runtime tests exercise both dimensions and both SFC codecs at np1/2/4/8.
Checks include box-side area/first moments, opposing normals, closed-cell
constant/linear flux identities, root boundary area, whole-root volume,
subface counts, ghost metrics, source lifetime and the canonical incidence
projection. Size-update tests compare a moving refinement region with a full
rebuild through finest-cell point locations, and check unchanged-field
stability, empty dirty supports and incompatible size/version rejection.

`InitializeTree` starts from one root and enables unit-weight redistribution
after every refinement and balance round. It does not build the whole final
tree on rank zero first. Each expansion has at most `2^d` times the preceding
balanced local leaf count; counters report peak owned-leaf count and migration
payload separately from other scratch/storage. Initialization currently needs
the callback to cover every visited region on each new owner, as the analytic
providers do. A partition-local FG cache needs a collective support-preparation
service before it can satisfy this contract. Ordinary `PrepareSizeUpdate`
retains its placement unless `redistributeRefinement` is explicitly enabled;
TreeOverset's later weighted load/locality policy remains a separate decision.

These are mesh geometry and setup facilities. They do not implement an
embedded wall BC, active/hole selection, FG field interpolation or an ALE
Cauchy update by themselves.
