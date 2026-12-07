#pragma once

#include "CartesianGeometry.hpp"
#include "Geom/Access/MeshView.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Borrowed arithmetic descriptor for CPU and CUDA. Retain its read scope.
    /// CellFaces is complete for owned cells; ghost keys/metrics are available
    /// for face neighbors. Wider reconstruction closure is a separate request.
    template <int dim>
    struct CartesianMeshKernelView
    {
        Runtime::ArrayView<const uint32_t> cellKeys{}, faceKeys{};
        Runtime::ArrayView<const index> cellFaces{}, faceCells{}, cellOwners{};
        Runtime::ArrayView<const uint8_t> sideOffsets{}, parentMaps{};
        Runtime::ArrayView<const int32_t> faceOwners{};
        Runtime::ArrayView<const int8_t> normalSigns{};
        Runtime::ArrayView<const ElemInfo> faceInfo{};
        CartesianRoot<dim> root;
        unsigned height = 0;
        index ownedCells = 0, localCells = 0, ownedFaces = 0, localFaces = 0;
        uint64_t generation = 0;
        const void *publicationIdentity = nullptr;

        /// Validate placement and extents once on the host before submission.
        /// Valid topology and root geometry are established by mesh preparation.
        void ValidateDevice(Runtime::Device expected) const
        {
            Runtime::ValidateViewDevices(expected, cellKeys, faceKeys, cellFaces, faceCells,
                                         cellOwners, sideOffsets, parentMaps, faceOwners, normalSigns, faceInfo);
            DNDS_check_throw_info(publicationIdentity && ownedCells >= 0 && localCells >= ownedCells &&
                                      ownedFaces >= 0 && localFaces >= ownedFaces &&
                                      cellKeys.RowCount() == localCells && cellFaces.RowCount() == ownedCells &&
                                      cellOwners.RowCount() == localCells && sideOffsets.RowCount() == ownedCells &&
                                      faceKeys.RowCount() == localFaces && faceCells.RowCount() == localFaces &&
                                      parentMaps.RowCount() == localFaces && faceOwners.RowCount() == localFaces &&
                                      normalSigns.RowCount() == localFaces && faceInfo.RowCount() == localFaces,
                                  "invalid Cartesian mesh descriptor extent or identity");
        }

        /// Canonical FV incidence projection. Root faces carry configured BC
        /// zones; periodic bits are absent. The parent-map extension remains
        /// available through FaceInCell for integration/reference geometry.
        DNDS_DEVICE_CALLABLE CellFaceIncidenceView Incidence() const
        {
            CellFaceIncidenceView result;
            result.cellFaces.owned = cellFaces;
            result.faceCells = SplitFaces(faceCells);
            result.faceInfo = SplitFaces(faceInfo);
            return result;
        }

        DNDS_DEVICE_CALLABLE auto CellFaces(index cell) const { return cellFaces[cell]; }
        DNDS_DEVICE_CALLABLE auto FaceCells(index face) const { return faceCells[face]; }
        DNDS_DEVICE_CALLABLE Runtime::RowSpan<const index> FacesOnBoxSide(index cell, unsigned side) const
        {
            DNDS_HD_assert(side < 2u * dim);
            const auto row = cellFaces[cell];
            const auto first = sideOffsets(cell, side), end = sideOffsets(cell, side + 1);
            return {row.data() + first, index(end - first), row.ElementStride()};
        }
        DNDS_DEVICE_CALLABLE index OtherCell(index cell, index face) const
        {
            const auto parents = faceCells[face];
            DNDS_HD_assert(parents[0] == cell || parents[1] == cell);
            return parents[parents[0] == cell ? 1 : 0];
        }
        DNDS_DEVICE_CALLABLE FaceParentMap FaceInCell(index cell, index face) const
        {
            const auto parents = faceCells[face];
            DNDS_HD_assert(parents[0] == cell || parents[1] == cell);
            const int slot = parents[0] == cell ? 0 : 1;
            return {parentMaps(face, 2 * slot), parentMaps(face, 2 * slot + 1), int8_t(slot ? -1 : 1)};
        }
        DNDS_DEVICE_CALLABLE DyadicTree::DyadicNodeKey<dim> CellKey(index cell) const
        {
            DyadicTree::DyadicNodeKey<dim> key;
            for (int axis = 0; axis < dim; ++axis)
                key.anchor[axis] = cellKeys(cell, axis);
            key.level = uint8_t(cellKeys(cell, dim));
            return key;
        }
        DNDS_DEVICE_CALLABLE FaceKey<dim> IntegrationFaceKey(index face) const
        {
            FaceKey<dim> key;
            for (int axis = 0; axis < dim; ++axis)
                key.anchor[axis] = faceKeys(face, axis);
            key.level = uint8_t(faceKeys(face, dim));
            key.axis = uint8_t(faceKeys(face, dim + 1));
            return key;
        }
        DNDS_DEVICE_CALLABLE double CellSide(index cell) const { return std::ldexp(root.side, -int(CellKey(cell).level)); }
        DNDS_DEVICE_CALLABLE double CellJacobian(index cell) const { return std::ldexp(CellVolume(cell), -dim); }
        DNDS_DEVICE_CALLABLE double FaceSide(index face) const { return std::ldexp(root.side, -int(IntegrationFaceKey(face).level)); }
        DNDS_DEVICE_CALLABLE double FaceJacobian(index face) const
        {
            const double half = .5 * FaceSide(face);
            return dim == 2 ? half : half * half;
        }
        DNDS_DEVICE_CALLABLE Point<dim> CellPoint(index cell, const Point<dim> &reference) const
        {
            const auto key = CellKey(cell);
            const double half = std::ldexp(.5, -int(key.level));
            Point<dim> point;
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = std::ldexp(double(key.anchor[axis]), -int(height)) + half * (1 + reference[axis]);
            return root.World(point);
        }
        DNDS_DEVICE_CALLABLE Point<dim> CellReference(index cell, const Point<dim> &world) const
        {
            const auto key = CellKey(cell);
            auto reference = root.Normalized(world);
            for (int axis = 0; axis < dim; ++axis)
                reference[axis] = std::ldexp(reference[axis] - std::ldexp(double(key.anchor[axis]), -int(height)), key.level + 1) - 1;
            return reference;
        }
        DNDS_DEVICE_CALLABLE Box<dim> CellBounds(index cell) const
        {
            Box<dim> result;
            for (int axis = 0; axis < dim; ++axis)
            {
                result.lower[axis] = std::numeric_limits<double>::infinity();
                result.upper[axis] = -std::numeric_limits<double>::infinity();
            }
            for (unsigned corner = 0; corner < (1u << dim); ++corner)
            {
                Point<dim> reference;
                for (int axis = 0; axis < dim; ++axis)
                    reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                const auto world = CellPoint(cell, reference);
                for (int axis = 0; axis < dim; ++axis)
                {
                    result.lower[axis] = std::fmin(result.lower[axis], world[axis]);
                    result.upper[axis] = std::fmax(result.upper[axis], world[axis]);
                }
            }
            return result;
        }

        /// Increasing root axes define the patch coordinates, independently
        /// of the outward normal sign and of the SFC orientation.
        DNDS_DEVICE_CALLABLE std::array<Point<dim>, dim - 1> FaceTangents(index face) const
        {
            const auto normal = IntegrationFaceKey(face).axis;
            std::array<Point<dim>, dim - 1> tangents;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != normal)
                {
                    for (int i = 0; i < dim; ++i)
                        tangents[tangent][i] = root.axes[i][axis];
                    ++tangent;
                }
            return tangents;
        }
        DNDS_DEVICE_CALLABLE Point<dim> FacePoint(index face, const Point<dim - 1> &reference) const
        {
            const auto key = IntegrationFaceKey(face);
            const double half = std::ldexp(.5, -int(key.level));
            Point<dim> point;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = std::ldexp(double(key.anchor[axis]), -int(height)) +
                              (axis == key.axis ? 0 : half * (1 + reference[tangent++]));
            return root.World(point);
        }
        DNDS_DEVICE_CALLABLE Point<dim> FaceReferenceInCell(index cell, index face, const Point<dim - 1> &reference) const
        {
            const auto map = FaceInCell(cell, face);
            Point<dim> result;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis == map.boxSide / 2)
                    result[axis] = map.boxSide % 2 ? 1 : -1;
                else
                {
                    double value = reference[tangent];
                    if (map.subface)
                        value = .5 * (value + (((map.subface - 1) >> tangent) & 1 ? 1 : -1));
                    result[axis] = value;
                    ++tangent;
                }
            return result;
        }
        DNDS_DEVICE_CALLABLE Point<dim> OutwardNormal(index cell, index face) const
        {
            const auto map = FaceInCell(cell, face);
            Point<dim> result;
            for (int i = 0; i < dim; ++i)
                result[i] = (map.boxSide % 2 ? 1 : -1) * root.axes[i][map.boxSide / 2];
            return result;
        }
        DNDS_DEVICE_CALLABLE Point<dim> CenterDisplacement(index from, index to) const
        {
            const auto a = CellKey(from), b = CellKey(to);
            const double halfDifference = std::ldexp(.5, -int(b.level)) - std::ldexp(.5, -int(a.level));
            Point<dim> result{};
            for (int axis = 0; axis < dim; ++axis)
            {
                const int64_t delta = int64_t(b.anchor[axis]) - int64_t(a.anchor[axis]);
                const double length = root.side * (std::ldexp(double(delta), -int(height)) + halfDifference);
                for (int i = 0; i < dim; ++i)
                    result[i] += root.axes[i][axis] * length;
            }
            return result;
        }
        DNDS_DEVICE_CALLABLE double NormalDistance(index cell, index face) const
        {
            const auto other = OtherCell(cell, face);
            return .5 * (CellSide(cell) + (other == UnInitIndex ? 0 : CellSide(other)));
        }
        DNDS_DEVICE_CALLABLE double CellVolume(index cell) const
        {
            const double side = CellSide(cell);
            double measure = 1;
            for (int axis = 0; axis < dim; ++axis)
                measure *= side;
            return measure;
        }
        DNDS_DEVICE_CALLABLE Point<dim> CellCenter(index cell) const
        {
            const auto key = CellKey(cell);
            const double scale = std::ldexp(1., -int(height)), half = std::ldexp(.5, -int(key.level));
            Point<dim> point;
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = key.anchor[axis] * scale + half;
            return root.World(point);
        }
        DNDS_DEVICE_CALLABLE FaceMetric<dim> FaceGeometry(index face) const
        {
            const auto key = IntegrationFaceKey(face);
            return Metric(key, normalSigns(face, 0));
        }
        DNDS_DEVICE_CALLABLE FaceMetric<dim> BoxSideGeometry(index cell, unsigned side) const
        {
            DNDS_HD_assert(side < 2u * dim);
            const auto cellKey = CellKey(cell);
            FaceKey<dim> key{cellKey.anchor, cellKey.level, uint8_t(side / 2)};
            if (side % 2)
                key.anchor[side / 2] += uint32_t(uint64_t(1) << (height - key.level));
            return Metric(key, side % 2 ? 1 : -1);
        }

    private:
        template <class T>
        DNDS_DEVICE_CALLABLE Runtime::PairReadView<T> SplitFaces(Runtime::ArrayView<const T> full) const
        {
            // Face publications use dense row-major tables. No metadata or
            // values are copied; the read scope retains both subviews.
            auto owned = full, ghost = full;
            owned.rows = ownedFaces;
            ghost.rows = localFaces - ownedFaces;
            if (ghost.data)
                ghost.data += ownedFaces * ghost.stride;
            return {owned, ghost};
        }
        DNDS_DEVICE_CALLABLE FaceMetric<dim> Metric(const FaceKey<dim> &key, int sign) const
        {
            FaceMetric<dim> metric;
            Point<dim> point;
            const double scale = std::ldexp(1., -int(height)), width = std::ldexp(1., -int(key.level));
            for (int axis = 0; axis < dim; ++axis)
            {
                point[axis] = key.anchor[axis] * scale + (axis == key.axis ? 0 : .5 * width);
                metric.normal[axis] = sign * root.axes[axis][key.axis];
            }
            metric.center = root.World(point);
            metric.measure = 1;
            for (int axis = 1; axis < dim; ++axis)
                metric.measure *= root.side * width;
            return metric;
        }
    };

    /// Checked CPU entry points over the same arithmetic used by device kernels.
    /// Existing host consumers retain their recoverable argument checks.
    template <int dim>
    struct CartesianMeshView : CartesianMeshKernelView<dim>
    {
        using Kernel = CartesianMeshKernelView<dim>;
        CartesianMeshView() = default;
        explicit CartesianMeshView(Kernel view) : Kernel(std::move(view)) {}

        Runtime::RowSpan<const index> FacesOnBoxSide(index cell, unsigned side) const
        {
            DNDS_check_throw_info(side < 2u * dim, "Cartesian box side out of range");
            return Kernel::FacesOnBoxSide(cell, side);
        }
        FaceParentMap FaceInCell(index cell, index face) const
        {
            const auto parents = this->faceCells[face];
            DNDS_check_throw_info(parents[0] == cell || parents[1] == cell, "cell is not a Cartesian face parent");
            return Kernel::FaceInCell(cell, face);
        }
        index OtherCell(index cell, index face) const
        {
            (void)FaceInCell(cell, face);
            return Kernel::OtherCell(cell, face);
        }
        FaceMetric<dim> BoxSideGeometry(index cell, unsigned side) const
        {
            DNDS_check_throw_info(side < 2u * dim, "Cartesian box side out of range");
            return Kernel::BoxSideGeometry(cell, side);
        }
        Point<dim> FaceReferenceInCell(index cell, index face, const Point<dim - 1> &reference) const
        {
            (void)FaceInCell(cell, face);
            return Kernel::FaceReferenceInCell(cell, face, reference);
        }
        Point<dim> OutwardNormal(index cell, index face) const
        {
            (void)FaceInCell(cell, face);
            return Kernel::OutwardNormal(cell, face);
        }
        double NormalDistance(index cell, index face) const
        {
            (void)FaceInCell(cell, face);
            return Kernel::NormalDistance(cell, face);
        }
    };
}
