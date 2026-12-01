# Single-root dyadic tree geometry

`Geom/DyadicTree/Node.hpp` and `Sfc.hpp` provide CPU integer topology and
Morton/Hilbert ordering for one quadtree or octree root. Geometric identity is
`DyadicNodeKey<d>{anchor, level}` on a fixed finest lattice. It is independent
of traversal order, MPI owner and current local row numbering.

`DyadicTopology<d>` validates depth, alignment and extent, and supplies parent,
geometric children, siblings, ancestry and same-level face/edge/corner node
queries. Missing root neighbors return `std::nullopt`. These are virtual-node
queries; they do not discover refined leaf neighbors or perform communication.
Geometric child bit `axis` selects the upper half on that axis. A box-side axis
and direction are separate from Elements face numbering.

`SfcCodec<d>` uses a 64-bit code with `d*height <= 63`, so the root's exclusive
end remains representable. Its point domain is the half-open integer root.
Encode/decode take O(d*height) bit operations. Morton interleaves axis zero
first (the most significant axis bit). Hilbert uses the full n-dimensional
transpose/Gray transformation of John Skilling, *Programming the Hilbert
curve*, AIP Conference Proceedings **707**, 381–387 (2004),
[doi:10.1063/1.1751381](https://doi.org/10.1063/1.1751381).
Both 2D and 3D use the complete transformation. No Hilbert child ordering is
substituted for a geometric octant.

`Interval(node)` gives the complete half-open range of finest codes in the
node. `NodeAt(code, level)` reconstructs its geometric ancestor. `CurveChild`
and `GeometricChild` convert the two child-number conventions in the parent's
orientation. Changing the codec never changes the geometric tree hierarchy.

`SfcPartition` stores P+1 ordered cut codes, including empty intervals. Its
owner lookup is O(log P), with O(P) storage; the exclusive root end has no owner.
The directory itself does not validate that a cut falls between actual leaves;
the distributed leaf producer must establish that additional invariant.

Depth, malformed keys, invalid child indices and out-of-domain queries are
recoverable input errors. The maximum heights are 31 in 2D and 21 in 3D.
Code arithmetic uses unsigned 64-bit values; integer box endpoints must also
retain that width. A node key alone is not a versioned mesh handle: consumers
must retain the relevant publication identity across topology changes.

Maintained tests exercise pinned Hilbert orientations, exhaustive small trees,
geometric subtree coverage and curve adjacency, random maximal-depth inverses,
virtual-neighbor reciprocity and empty-rank partition cuts. Distributed mesh,
Cartesian face and overset acceptance are separate from these pure queries.
