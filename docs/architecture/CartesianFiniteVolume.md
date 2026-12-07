# Cartesian finite-volume metric access

`CFV::FiniteVolumePlan` accepts either the existing `UnstructuredMesh` owner
or a `Geom::MeshFacade` containing an unstructured mesh or a 2D/3D
`CartesianCellSpace`. Field spaces, halo binding and placement remain methods
of that same plan. No separate numerical orchestration is introduced.

The internal immutable publication has one backend payload. The unstructured
payload retains its current metric arrays and generation stamp. The Cartesian
payload retains its compact Geom topology and two small reference quadrature
tables. It has no per-cell volumes, centers, scales, face metrics or quadrature
prefixes. Tree preparation remains a CPU operation.

## Typed reads and lifetime

Acquire once with `plan.AcquireRead(context)`, then call
`read.VisitTyped(visitor)` outside the cell loop or device launch. The visitor
receives `FiniteVolumeHostView`, `CartesianFiniteVolumeView<2>` or
`CartesianFiniteVolumeView<3>`. All three provide the usual cell and face
metric accessors. Cartesian metric access derives coordinates and measures
from a leaf key, the integration-face key and the root frame. Its cell scale
is the root-frame half-side `h/2`, and its maximum box extent is `h`.

The Cartesian view additionally exposes its typed geometric view and its
shared face/cell reference rules. `CellQuadratureBegin/End`, `GetCellPoint`
and `GetCellWeight` provide the configured volume integration rule over all
local cells. Conforming integration faces, including coarse/fine subfaces,
use the shared face rule at their own side length.

For either kind of entity, the sample layout is
`begin(entity) = entity * pointsPerEntity`; no prefix is constructed.
Setup checks counts and terminal offsets against the configured **CFV**
local index width, independently of Geom and Cauchy widths. Empty ranks retain
a nonempty reference rule and have zero entity samples.
Ranks agree the dimension and effective volume/face integration orders before
publishing the plan. `geometryOrder` is range-validated but does not affect
exact affine Cartesian metrics. Setup also rejects nonfinite or underflowing
reference Jacobians and mapped quadrature weights, even when the total cell
volume is still positive. Checking the minimum/maximum shared rule weights
keeps this admission scan linear in cells, faces and reference-rule size.

Retain the read until all operations using its borrowed view complete. Attach
`read.Complete(completion)` after the last submission when explicitly joining
execution; the completion must match the acquisition context and cover every
use. `Wait()` completes and seals the scope. A sealed or moved read cannot
produce another view. Dropping the read waits on its declared execution
context before releasing topology, rules and the unstructured generation
guard. Placement shares cell/DoF numbering and halo routes, while copying only
the selected backend's payload.

The legacy `View()/HostView()`, `MeshOwner()` and array-returning metric APIs
remain available for unstructured callers. They reject a Cartesian payload
with a checked exception instead of allocating a compatibility metric cache.
`MeshOwnerFacade()` retains access to the concrete owner through its setup
visitor. Explicit scalar cell getters work on either host backend.

## Dependency and profile boundaries

`CellWorkPartition()` preserves the existing unstructured node-star policy.
The Cartesian foundation classifies its current **face-neighbor** dependency
rows. It prepares that partition before device placement, so later queries
do not download topology. This partition does not certify a wider
reconstruction/gradient stencil; such operators must supply their actual
closure and dependency rows.

The admitted Cartesian profile currently uses ordinary Cartesian measures,
the configured integration order and either the same face order or midpoint
faces. Setup explicitly rejects axisymmetric weighting, cell-scale smoothing,
WBAP mirror setup, wall-distance samples, stored penalty samples and optional
`CellQuadrature` publications. Periodic faces require canonical periodic
topology first. Cartesian VR template preparation also rejects explicitly
until its numerical provider is implemented. Physical-solid activity and
device-readable active-face disposition are separate Geom/numerical input
work; this metric foundation alone does not make a solver hole-aware.

Raw `Geom::INTERNAL_ZONE` is not a boundary-condition or periodic code. It
currently has the same numeric value as one periodic BC identifier. Cartesian
interior faces are identified by their two parents; periodic-BC admission
examines only a one-parent boundary face. Downstream numerical dispatch must
consult parent topology and actual periodic metadata rather than interpreting
the sign or raw zone number alone.

The maintained Cartesian FV tests check analytic zeroth/first/second volume
moments, surface measure, closed normals and the divergence identity on
uniform/adaptive, rotated/reflected Morton/Hilbert meshes in 2D and 3D.
They exercise empty-rank layouts, retained reads, the shared field/halo
contract, checked legacy access and CUDA placement/execution. Existing
unstructured FV/VR tests remain the regression baseline. These checks qualify
metric access; they do not establish complete Cartesian solver parity.
