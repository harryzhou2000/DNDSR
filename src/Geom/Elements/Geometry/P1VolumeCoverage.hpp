#pragma once

#include "MappedP1Geometry.hpp"
#include "QuadFaceApproximation.hpp"

namespace DNDS::Geom::ElementsGeometry
{
    struct P1VolumePreparationSettings
    {
        real maximumRelativeJacobianDeviation = .95;
        QuadFaceApproximationSettings faces;
        size_t maximumBoundaryTriangles = 4096;
        MappedExclusionSettings exclusion;
        void Validate() const;
    };

    struct P1VolumeCoverResult
    {
        QueryStatus status = QueryStatus::Uncertain;
        size_t inputCells = 0, inputFaces = 0, cancelledFacePairs = 0;
        size_t residualFaces = 0, testedTriangles = 0, pointTests = 0;
        size_t exclusionBoxes = 0;
        index witnessCell = -1;
        unsigned witnessProbe = 0;
        real maximumBoundaryDeviation = 0;
    };

    /// Owning original Tet4/Hex8/Prism6/Pyramid5 volume and bounded boundary
    /// enclosures. Matching faces cancel by exact original cyclic nodes and
    /// opposite orientation, never by approximate facets or rounded hashes.
    /// Approximation is only a query enclosure; the physical map is unchanged.
    class PreparedP1Volume
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit PreparedP1Volume(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static PreparedP1Volume Prepare(const PosedGeometryView &cell,
                                        P1VolumePreparationSettings settings = {});
        static PreparedP1Volume Prepare(P1GeometryView cell, P1VolumePreparationSettings settings = {})
        {
            return Prepare(PosedGeometryView(cell, RigidPose{}), settings);
        }
        QueryStatus ValidateGeometry() const;
        Elem::ElemType Type() const;
        QueryBox Bounds() const;
        PointCellResult PointCell(const GeometryPoint &point) const;
        /// Outside is a certified exclusion. Other valid-geometry results may
        /// be uncertain and must remain candidates in a reservation search.
        MappedExclusionResult ExcludeBox(const QueryBox &box) const;
        size_t BoundaryTriangleCount() const;
        size_t BoundaryVertexCount() const;
        std::shared_ptr<const void> Publication() const { return _data; }

        /// Certify a full-dimensional closed box inside the original union.
        /// Cancel identical opposite original faces, exclude the remaining
        /// boundary with certified enclosures, then find one contained point
        /// strictly inside the box. Positive oriented cell winding counts are
        /// constant off the residual boundary. Duplicate/overlapping cells are
        /// allowed; a cap or unresolved boundary/seed returns Uncertain.
        /// The caller supplies complete support when using this for a hole.
        static P1VolumeCoverResult CertifyUnionBox(const std::vector<PreparedP1Volume> &cells,
                                                   const QueryBox &box, size_t maximumCells = 4096,
                                                   unsigned maximumProbes = 9);
    };
}
