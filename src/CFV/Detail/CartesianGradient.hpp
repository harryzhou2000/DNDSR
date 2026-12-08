#pragma once

#include "CFV/Plans/GradientPlan.hpp"
#include "CFV/Detail/GradientKernels.hpp"
#include "Geom/Cartesian/CartesianMeshView.hpp"

namespace DNDS::CFV::Detail
{
    /// Immutable shared class weights. Boundary faces are addressing metadata;
    /// there are no cell weights, matrices, metrics or cached template IDs.
    struct CartesianGradientData
    {
        Runtime::Array<uint32_t> signatures;
        Runtime::Array<real> weights;
        Runtime::Array<LocalIndex> boundaryFaces;
        std::array<uint8_t, 6> excludedSides{}, mirrorSides{};
        std::array<std::array<real, 3>, 3> inverseAxes{};
        bool identityAxes = true;
        int dimension = 0;
        const void *publicationIdentity = nullptr;
        CartesianGradientData Placed(Runtime::Device, Runtime::ExecutionContext) const;
        ReconstructionStorageReport StorageReport() const;
    };

    template <int dim>
    CartesianGradientData BuildCartesianGradient(const Geom::Cartesian::CartesianMeshKernelView<dim> &,
                                                 GradientMethod, real, LeastSquaresWeights,
                                                 std::array<uint8_t, 6>, std::array<uint8_t, 6>);

    struct CartesianIdentityPeriodic
    {
        DNDS_DEVICE_CALLABLE bool Rotates(index) const { return false; }
        DNDS_DEVICE_CALLABLE Geom::tGPoint OtherRotation(index, int) const { return Geom::tGPoint::Identity(); }
        DNDS_DEVICE_CALLABLE Geom::tPoint FacePoint(index, int, Geom::tPoint point) const { return point; }
    };

    template <int dim>
    struct CartesianGradientView
    {
        static constexpr int Capacity = 2 * dim * (1 << (dim - 1));
        static constexpr int KeyWidth = 1 + Capacity;
        using Key = std::array<uint32_t, KeyWidth>;
        Geom::Cartesian::CartesianMeshKernelView<dim> mesh;
        Runtime::ArrayView<const uint32_t> signatures;
        Runtime::ArrayView<const real> weights;
        Runtime::ArrayView<const LocalIndex> boundaryFaces;
        std::array<uint8_t, 6> excludedSides{}, mirrorSides{};
        std::array<std::array<real, 3>, 3> inverseAxes{};
        bool identityAxes = true;
        static constexpr int dimension = dim;
        CartesianIdentityPeriodic periodic;

        /// Relative level and tangential quadrant identify the complete finite
        /// 2:1 face configuration. Root-side exclusion is a separate key bit.
        DNDS_DEVICE_CALLABLE uint32_t Token(index cell, index face) const
        {
            const auto key = mesh.CellKey(cell);
            const auto patch = mesh.IntegrationFaceKey(face);
            const auto parent = mesh.FaceInCell(cell, face);
            const index other = mesh.OtherCell(cell, face);
            const bool boundary = other == UnInitIndex;
            const auto neighbor = boundary ? key : mesh.CellKey(other);
            const int difference = int(neighbor.level) - int(key.level);
            uint32_t mask = 0;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != patch.axis)
                {
                    bool positive = !boundary && difference == 1 && patch.anchor[axis] > key.anchor[axis];
                    if (!boundary && difference == -1)
                    {
                        const int64_t a = 2 * int64_t(key.anchor[axis]) + (int64_t(1) << (mesh.height - key.level));
                        const int64_t b = 2 * int64_t(neighbor.anchor[axis]) + (int64_t(1) << (mesh.height - neighbor.level));
                        positive = b > a;
                    }
                    if (positive)
                        mask |= 1u << tangent;
                    ++tangent;
                }
            return uint32_t(patch.axis) | (uint32_t(parent.boxSide % 2) << 2) |
                   ((boundary ? 3u : uint32_t(difference + 1)) << 3) | (mask << 5) |
                   (boundary && excludedSides[parent.boxSide] ? 1u << 8 : 0);
        }
        DNDS_DEVICE_CALLABLE Key MakeKey(index cell) const
        {
            Key key{};
            const auto faces = mesh.CellFaces(cell);
            DNDS_HD_assert(faces.size() <= Capacity);
            key[0] = uint32_t(faces.size());
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                const auto token = Token(cell, faces[slot]);
                index position = slot;
                while (position > 0 && key[size_t(position)] > token)
                {
                    key[size_t(position + 1)] = key[size_t(position)];
                    --position;
                }
                key[size_t(position + 1)] = token;
            }
            return key;
        }
        DNDS_DEVICE_CALLABLE index Select(index cell) const
        {
            const auto key = MakeKey(cell);
            index first = 0, end = signatures.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                int comparison = 0;
                for (int j = 0; j < KeyWidth && comparison == 0; ++j)
                    comparison = signatures(middle, j) < key[j] ? -1 : signatures(middle, j) > key[j] ? 1
                                                                                                      : 0;
                if (comparison < 0)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < signatures.RowCount());
            for (int j = 0; j < KeyWidth; ++j)
                DNDS_HD_assert(signatures(first, j) == key[j]);
            return first;
        }
        DNDS_DEVICE_CALLABLE index BoundaryRow(index cell, index face, rowsize) const
        {
            if (excludedSides[mesh.FaceInCell(cell, face).boxSide])
                return -1;
            index first = 0, end = boundaryFaces.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                if (boundaryFaces(middle, 0) < face)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < boundaryFaces.RowCount() && boundaryFaces(first, 0) == face);
            return first;
        }
        DNDS_DEVICE_CALLABLE real Weight(index selected, index cell, index face, rowsize, int direction) const
        {
            const auto token = Token(cell, face);
            index ordinal = 0;
            while (ordinal < signatures(selected, 0) && signatures(selected, ordinal + 1) != token)
                ++ordinal;
            DNDS_HD_assert(ordinal < signatures(selected, 0));
            return weights(selected, 3 * ordinal + direction) / mesh.CellSide(cell);
        }
        DNDS_DEVICE_CALLABLE auto Faces(index cell) const { return mesh.CellFaces(cell); }
        DNDS_DEVICE_CALLABLE index Other(index cell, index face, rowsize) const { return mesh.OtherCell(cell, face); }
        DNDS_DEVICE_CALLABLE bool Back(index cell, index face, rowsize) const { return mesh.FaceCells(face)[0] == cell; }
        DNDS_DEVICE_CALLABLE bool Mirror(index cell, index face, index &) const { return mirrorSides[mesh.FaceInCell(cell, face).boxSide]; }
        DNDS_DEVICE_CALLABLE Geom::tGPoint Reflection(index face) const
        {
            const auto axis = mesh.IntegrationFaceKey(face).axis;
            Geom::tGPoint result = Geom::tGPoint::Identity();
            for (int i = 0; i < dim; ++i)
                for (int j = 0; j < dim; ++j)
                    result(i, j) -= 2 * mesh.root.axes[i][axis] * mesh.root.axes[j][axis];
            return result;
        }
        DNDS_DEVICE_CALLABLE Geom::tPoint Displacement(index cell, index face) const
        {
            // Integer-local reference coordinates avoid subtracting translated
            // world positions near a small leaf.
            const auto reference = mesh.FaceReferenceInCell(cell, face, {});
            Geom::tPoint result = Geom::tPoint::Zero();
            const real half = .5 * mesh.CellSide(cell);
            for (int i = 0; i < dim; ++i)
                for (int j = 0; j < dim; ++j)
                    result[i] += mesh.root.axes[i][j] * half * reference[j];
            return result;
        }
    };

    inline constexpr index CartesianGradientThreads = 128;
    /// Setup-time capped worker pool; it is reused across limiter submissions.
    /// Available CUDA SMs and owned work bound its size, never field values.
    index CartesianGradientWorkerCount(Runtime::Device, index ownedCells);

    template <int dim>
    void LaunchCartesianGradient(Runtime::ExecutionContext, CartesianGradientView<dim>, LocalRowSelection,
                                 GradientVectorRanges, GradientField, GradientInput, GradientOutput, GradientOutput, bool);
    template <int dim>
    void LaunchCartesianGradientConversion(Runtime::ExecutionContext, CartesianGradientView<dim>,
                                           GradientInput, GradientOutput, index, index, bool, index, index);
    template <int dim>
    void LaunchCartesianGradientLimiter(Runtime::ExecutionContext, CartesianGradientView<dim>, LocalRowSelection,
                                        GradientVectorRanges, GradientLimiterValues, GradientOutput, GradientOutput,
                                        Runtime::ArrayView<int>, bool);

    void SubmitCartesianGradient(std::shared_ptr<const CartesianGradientData>, const FiniteVolumePlan &,
                                 const CellRegionRows &, Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                 const FVField &, const Runtime::Array<real> &, FVField &, FVField *,
                                 const GradientWorkspace &, ReconstructionRegion);
    void SubmitCartesianGradientConversion(std::shared_ptr<const CartesianGradientData>, const FiniteVolumePlan &,
                                           Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                           const FVField &, FVField &, index, bool, bool, index, index);
    void SubmitCartesianGradientLimiter(std::shared_ptr<const CartesianGradientData>, const FiniteVolumePlan &,
                                        const CellRegionRows &, Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                        const FVField &, FVField &, GradientWorkspace &, GradientFaceCharacteristicTransformRef,
                                        ReconstructionRegion, LimiterIndicatorRef, real, real);
}
