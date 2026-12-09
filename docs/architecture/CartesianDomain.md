# Static Cartesian domains in Cauchy

A Cartesian domain uses the existing Simulation, Domain, time-integration,
nonlinear, output and redistribution controllers. Geometry and numerical
facades select typed Cartesian operators below those controllers; they do not
construct a substitute unstructured solver mesh. The underlying tree and
solid publication remain accessible through `PreparedDomainGeometry`.

The supported lifecycle is a stationary single domain, with either ACM or
compressible equations. The Cartesian domain always has an activity
publication, including the all-active case. Unstructured domains retain their
existing all-active contract. Coupled tree/unstructured interfaces, production
mesh motion and solution projection through refinement/coarsening are separate
extensions.

## Admission and pressure components

Domain construction requires positive global active volume. Empty local ranks
are valid. Standalone Geom and CFV plans may represent an all-hole mesh for
geometry operations, but it cannot be advanced as a Cauchy domain.

ACM needs a pressure condition for each disconnected active component.
Pressure-outlet and applicable farfield zones are resolved by the same
boundary system used by numerical evaluation. Either all components have
an anchor, or there is exactly one unanchored component handled by the
existing global pressure gauge. Several closed components, or an anchored
component alongside an unanchored component, are rejected before state
allocation; one global mean cannot fix several independent nullspaces.

The component check compresses local connected cells and exchanges labels
across the ordinary halo. It stores local cells, local components and halo
incidences, not an array indexed by the global cell count. Its worst-case
number of propagation rounds depends on the component graph diameter.

## Checkpoint geometry and identity

The existing `checkpointFullMesh` setting controls whether a checkpoint
contains geometry. Its default and the unstructured archive behavior are
unchanged. A full Cartesian checkpoint contains:

| Section | Content |
| --- | --- |
| `cartesian_tree` | Existing compact leaf-key archive, root map, hierarchy/ordering/periodic policy and hole flags |
| `cartesian_solid` | Exact owned leaf keys, solid records and resolved physical-face zones |
| Existing state sections | Means, histories and the other fields selected by the existing restart policy |

The two geometry sections form one snapshot. Partial pairs, differing keys
or levels, and inconsistent hole flags are rejected. Reads use serializer
distribution support and rebuild the ordinary local cell/face closure.
Replay does not classify the wall again or require the original CGNS file.

The command-line frontend obtains an optional
`Simulation::RestartGeometryFactory` before constructing its normal
Simulation. Embedded Cartesian geometry is authoritative for that construction.
Without embedded geometry, normal mesh configuration and wall files are
required. A library caller reading state into an already constructed domain
continues to use strict geometry/hash validation: it does not silently replace
that caller's live geometry.

Cartesian cell identity uses the Morton interval beginning at the declared
logical height, independently of the chosen storage ordering. The geometry
hash also includes the leaf level, root map, periodic and boundary policy,
solid/body record and resolved physical-patch zones. Thus Morton/Hilbert
reordering and ownership changes can preserve identity; changed geometry or
wall semantics cannot masquerade as a field-only restart. This identity is
for a fixed leaf set, not an AMR parent/child projection.

## Live ownership redistribution

`GeometryRedistributionRequest` selects the existing unstructured reorder
input or a `CartesianSfcRedistribution` for each domain. Tree requests supply
explicit cuts or positive owned leaf weights and the existing cut rule.
An indivisible heavy leaf can prevent exact requested load balance.

Preparation partitions immutable leaves, rebuilds the local numerical
closure, and transfers the authoritative solid snapshot over the same cell
route. Exact destination keys and the unchanged root, levels and periodic
policy certify pure ownership migration. Physical zones are transferred,
not re-searched. Invalid requests leave the source publication intact.

The existing Simulation transaction stages all replacement domains and solver
sessions before publishing them. Its existing field list transfers accepted
and trial states, time histories, reconstruction, LVR and pMG state.
Cartesian FV migrates no metric payload. VR rebuilds shared class/level
operators; optional physics auxiliaries, including wall samples, are rebuilt
for the destination publication.

## Output and retained ownership

Output fields retain the activity publication through CPU/CUDA execution.
Inactive rows preserve raw stored fields while derived output columns are
neutral; poisoned hole states are not passed to the equation of state.
`output.visualizationIncludeHoles` controls VTK visibility and defaults to
false. It does not change solver numbering or remove archived cells.

Visualization captures immutable tree geometry, solid flags and detached
fields before asynchronous writing. Physical boundary output uses an
output-only BAR2/QUAD4 surface with the active parent's material coordinates,
including periodic seams and split faces. Writer collectives use the supplied
congruent I/O communicator; they perform no live topology searches.

See [solid replay](CartesianSolidReplay.md),
[numerical profiles](CartesianNumericalProfiles.md) and
[shared sweep storage](CartesianSweepStorage.md) for the lower-level contracts.
