#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Math/CartesianStencilTemplate.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "Geom/Cartesian/CartesianMeshView.hpp"

namespace DNDS::CFV::Detail
{
    /// Transient geometric lookup result, never a per-cell publication.
    /// measure=h^(d-1); inverse=-1 when no class/level spectrum was requested.
    struct CartesianReconstructionCellTemplate
    {
        index raw = -1, canonical = -1, inverse = -1;
        real measure = 0;
    };

    template <int dim>
    struct CartesianReconstructionBankView
    {
        using Signature = Math::CartesianStencilSignature<dim>;
        static constexpr int Capacity = Signature::Capacity;
        static constexpr int KeyWidth = 1 + Capacity;
        static constexpr int CanonicalColumn = KeyWidth;
        static constexpr int ModeColumn = CanonicalColumn + 1;
        static constexpr int MaxModes = dim == 2 ? 9 : 19;
        Runtime::ArrayView<const uint32_t> lookup;
        Runtime::ArrayView<const real> matrix, inverse, coupling, rule, secondary;
        /// Shared canonical total-degree order and exact cube means. These
        /// bounded values are plan metadata, never stored for each cell.
        Math::TaylorBasisParameters basis;
        std::array<real, 20> moments{};
        int modes = 0, degree = 0; // Nonconstant modes; derivative ordinals are 0..modes.
        bool hasMatrix = false, hasInverse = false, hasCoupling = false, hasSecondary = false, hasDiagnostics = false;
        index canonicalCount = 0, interactionCount = 0, spectrumCount = 0;
        unsigned height = 0;
        real rootSide = 0;
        const void *publicationIdentity = nullptr;

        DNDS_DEVICE_CALLABLE int SignColumn() const { return ModeColumn + modes; }
        DNDS_DEVICE_CALLABLE int FaceColumn() const { return SignColumn() + modes; }
        DNDS_DEVICE_CALLABLE int InverseColumn() const { return FaceColumn() + Capacity; }
        DNDS_DEVICE_CALLABLE int CouplingWidth() const { return modes * modes + modes + 1; }
        DNDS_DEVICE_CALLABLE int DiagnosticsColumn() const { return hasInverse ? modes * modes : 0; }
        DNDS_DEVICE_CALLABLE int InverseWidth() const
        {
            return hasInverse || hasDiagnostics ? DiagnosticsColumn() + (hasDiagnostics ? 4 : 0) : modes * modes;
        }

        void ValidateDevice(Runtime::Device expected) const
        {
            Runtime::ValidateViewDevices(expected, lookup, matrix, inverse, coupling, rule, secondary);
            DNDS_check_throw_info(publicationIdentity && degree >= 1 && degree <= 3 &&
                                      modes > 0 && modes <= MaxModes && basis.dimension == dim &&
                                      basis.degree == degree && basis.size == modes + 1 &&
                                      lookup.Width() == InverseColumn() + (hasInverse || hasDiagnostics ? height + 1 : 0) &&
                                      matrix.Width() == modes * modes && inverse.Width() == InverseWidth() &&
                                      coupling.Width() == CouplingWidth() && rule.Width() == 4 &&
                                      secondary.Width() == modes * modes &&
                                      canonicalCount >= 0 && interactionCount >= 0 && spectrumCount >= 0 &&
                                      matrix.RowCount() == (hasMatrix ? canonicalCount : 0) &&
                                      inverse.RowCount() == (hasInverse || hasDiagnostics ? spectrumCount : 0) &&
                                      coupling.RowCount() == (hasCoupling ? interactionCount : 0) &&
                                      secondary.RowCount() == (hasSecondary ? interactionCount : 0) &&
                                      (hasCoupling ? rule.RowCount() > 0 : rule.RowCount() == 0),
                                  "invalid Cartesian reconstruction bank views");
        }

        /// Integer token for one admitted all-active face. Boundary classes are
        /// one prescribed-value class; original zone IDs remain in Geom.
        DNDS_DEVICE_CALLABLE static uint32_t FaceToken(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                                                       index cell, index face)
        {
            const auto key = mesh.CellKey(cell);
            const auto patch = mesh.IntegrationFaceKey(face);
            const auto parent = mesh.FaceInCell(cell, face);
            const auto other = mesh.OtherCell(cell, face);
            const bool boundary = other == UnInitIndex;
            const auto neighbor = boundary ? key : mesh.CellKey(other);
            const int difference = int(neighbor.level) - int(key.level);
            const uint32_t relation = boundary ? 3u : uint32_t(difference + 1);
            uint32_t mask = 0;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != patch.axis)
                {
                    bool positive = false;
                    if (!boundary && difference == 1)
                        positive = patch.anchor[axis] > key.anchor[axis];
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
            return uint32_t(patch.axis) | (uint32_t(parent.boxSide % 2) << 2) | (relation << 3) | (mask << 5) |
                   (boundary ? (uint32_t(Math::CartesianFaceRole::DomainBoundary) << 7) | (1u << 9) : 0);
        }

        DNDS_DEVICE_CALLABLE CartesianReconstructionCellTemplate Select(
            const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh, index cell) const
        {
            DNDS_HD_assert(mesh.publicationIdentity == publicationIdentity && cell >= 0 && cell < mesh.ownedCells);
            std::array<uint32_t, KeyWidth> key{};
            const auto faces = mesh.CellFaces(cell);
            DNDS_HD_assert(faces.size() <= Capacity);
            key[0] = uint32_t(faces.size());
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                const uint32_t token = FaceToken(mesh, cell, faces[slot]);
                index position = slot;
                while (position > 0 && key[size_t(position)] > token)
                {
                    key[size_t(position + 1)] = key[size_t(position)];
                    --position;
                }
                key[size_t(position + 1)] = token;
            }
            index first = 0, end = lookup.RowCount();
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                int comparison = 0;
                for (int column = 0; column < KeyWidth && comparison == 0; ++column)
                    comparison = lookup(middle, column) < key[column] ? -1 : lookup(middle, column) > key[column] ? 1
                                                                                                                  : 0;
                if (comparison < 0)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < lookup.RowCount());
            for (int column = 0; column < KeyWidth; ++column)
                DNDS_HD_assert(lookup(first, column) == key[column]);
            const auto level = mesh.CellKey(cell).level;
            DNDS_HD_assert(level <= height);
            // Geometry selection does not require an inverse. Raw operators
            // and WBAP omit the entire level-index suffix and perform no SVD.
            index spectrum = -1;
            if (lookup.Width() > InverseColumn())
            {
                DNDS_HD_assert(lookup(first, InverseColumn() + level) > 0);
                spectrum = index(lookup(first, InverseColumn() + level)) - 1;
            }
            const real side = mesh.CellSide(cell);
            return {first, index(lookup(first, CanonicalColumn)), spectrum, dim == 2 ? side : side * side};
        }

        /// Sorted raw-key ordinal, not the mesh incidence slot or global face.
        DNDS_DEVICE_CALLABLE index RawFaceOrdinal(const CartesianReconstructionCellTemplate &selected,
                                                  const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                                                  index cell, index face) const
        {
            const uint32_t token = FaceToken(mesh, cell, face);
            index first = 0, end = lookup(selected.raw, 0);
            while (first < end)
            {
                const index middle = first + (end - first) / 2;
                if (lookup(selected.raw, 1 + middle) < token)
                    first = middle + 1;
                else
                    end = middle;
            }
            DNDS_HD_assert(first < lookup(selected.raw, 0) && lookup(selected.raw, 1 + first) == token);
            return first;
        }
        DNDS_DEVICE_CALLABLE real ModeSign(const CartesianReconstructionCellTemplate &selected, int mode) const
        {
            return lookup(selected.raw, SignColumn() + mode) ? 1 : -1;
        }
        DNDS_DEVICE_CALLABLE int CanonicalMode(const CartesianReconstructionCellTemplate &selected, int mode) const
        {
            return int(lookup(selected.raw, ModeColumn + mode));
        }
        DNDS_DEVICE_CALLABLE index CanonicalFace(const CartesianReconstructionCellTemplate &selected, index ordinal) const
        {
            // Oriented interaction rows are interned across entire stencils.
            return lookup(selected.raw, FaceColumn() + ordinal);
        }
        DNDS_DEVICE_CALLABLE real Matrix(const CartesianReconstructionCellTemplate &selected, int row, int column) const
        {
            DNDS_HD_assert(hasMatrix);
            return selected.measure * ModeSign(selected, row) * ModeSign(selected, column) *
                   matrix(selected.canonical, CanonicalMode(selected, row) + modes * CanonicalMode(selected, column));
        }
        DNDS_DEVICE_CALLABLE real Inverse(const CartesianReconstructionCellTemplate &selected, int row, int column) const
        {
            DNDS_HD_assert(hasInverse && selected.inverse >= 0);
            return ModeSign(selected, row) * ModeSign(selected, column) *
                   inverse(selected.inverse, CanonicalMode(selected, row) + modes * CanonicalMode(selected, column));
        }
        DNDS_DEVICE_CALLABLE real Coupling(const CartesianReconstructionCellTemplate &selected, index ordinal, int row, int column) const
        {
            DNDS_HD_assert(hasCoupling);
            return selected.measure * ModeSign(selected, row) * ModeSign(selected, column) *
                   coupling(CanonicalFace(selected, ordinal), CanonicalMode(selected, row) + modes * CanonicalMode(selected, column));
        }
        DNDS_DEVICE_CALLABLE real Mean(const CartesianReconstructionCellTemplate &selected, index ordinal, int row) const
        {
            DNDS_HD_assert(hasCoupling);
            return selected.measure * ModeSign(selected, row) * coupling(CanonicalFace(selected, ordinal), modes * modes + CanonicalMode(selected, row));
        }
        /// Nonconstant Taylor coefficients of the donor polynomial in the
        /// receiver's root frame. All donor modes participate before selecting
        /// the receiver order. No physical solution-vector reflection is done.
        /// A root boundary uses xi'_normal=2*side-xi_normal, i.e. the reflected
        /// self polynomial; the limiter independently chooses mirrored zones.
        DNDS_DEVICE_CALLABLE real Secondary(const CartesianReconstructionCellTemplate &selected, index ordinal, int row, int column) const
        {
            DNDS_HD_assert(hasSecondary && row >= 0 && row < modes && column >= 0 && column < modes);
            return ModeSign(selected, row) * ModeSign(selected, column) *
                   secondary(CanonicalFace(selected, ordinal), CanonicalMode(selected, row) + modes * CanonicalMode(selected, column));
        }
        DNDS_DEVICE_CALLABLE real Injection(const CartesianReconstructionCellTemplate &selected, index ordinal, index q, int row) const
        {
            DNDS_HD_assert(hasCoupling);
            const auto token = lookup(selected.raw, 1 + ordinal);
            DNDS_HD_assert(((token >> 3) & 3u) == 3u && q >= 0 && q < rule.RowCount());
            const unsigned normal = token & 3u;
            std::array<real, 3> coordinate{};
            for (int axis = 0; axis < dim; ++axis)
                coordinate[axis] = unsigned(axis) == normal ? ((token & 4u) ? 1 : -1) : rule(q, unsigned(axis) < normal ? axis : axis - 1);
            // Evaluate the original root-frame mode at the original rule q.
            // This avoids a reflected/permuted quadrature-index lookup, while
            // retaining the shared boundary functional factor and cube moment.
            const auto point = Math::TaylorPointEvaluation::FromNormalized(coordinate, 1.);
            const real value = basis.Derivative(0, row + 1, point) - moments[row + 1];
            return selected.measure * coupling(CanonicalFace(selected, ordinal), modes * modes + modes) * rule(q, 3) * value;
        }
        DNDS_DEVICE_CALLABLE int Rank(const CartesianReconstructionCellTemplate &selected) const
        {
            DNDS_HD_assert(hasDiagnostics && selected.inverse >= 0);
            return int(inverse(selected.inverse, DiagnosticsColumn()));
        }
        /// The same class/level SVD diagnostics used to filter the inverse.
        /// Diagnostics-only banks retain four values per class/level, not n*n.
        DNDS_DEVICE_CALLABLE HardEigen::SVDInverseDiagnostics Diagnostics(const CartesianReconstructionCellTemplate &selected) const
        {
            DNDS_HD_assert(hasDiagnostics && selected.inverse >= 0);
            const auto column = DiagnosticsColumn();
            return {modes, Eigen::Index(inverse(selected.inverse, column)), inverse(selected.inverse, column + 3),
                    inverse(selected.inverse, column + 1), inverse(selected.inverse, column + 2)};
        }
    };

    /// Immutable per-rank requested-class bank. No collectives or global mesh
    /// replicas; the caller coordinates setup validation across ranks. The
    /// enclosing reconstruction owner retains the source mesh publication.
    /// Degrees 1..3 use analytic Euclidean cube means and Frobenius derivative
    /// contractions. GWNone/manual/BaryDiff and one root BC class are admitted;
    /// Optional secondary tables share oriented interactions across signatures;
    /// they contain no boundary value/vector policy. Other profiles are separate.
    template <int dim>
    class CartesianReconstructionBank
    {
        struct State;
        std::shared_ptr<const State> _state;
        explicit CartesianReconstructionBank(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        class Read
        {
            friend class CartesianReconstructionBank;
            std::shared_ptr<const State> _state;
            Runtime::Array<uint32_t>::ReadLease _lookup;
            Runtime::Array<real>::ReadLease _matrix, _inverse, _coupling, _rule, _secondary;
            CartesianReconstructionBankView<dim> _view;
            Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context);

        public:
            Read(const Read &) = delete;
            Read(Read &&) noexcept = default;
            const CartesianReconstructionBankView<dim> &View() const { return _view; }
            void Complete(const Runtime::Completion &completion)
            {
                _lookup.Complete(completion);
                _matrix.Complete(completion);
                _inverse.Complete(completion);
                _coupling.Complete(completion);
                _rule.Complete(completion);
                _secondary.Complete(completion);
            }
        };
        /// Compatibility profile retaining raw A, inverse, coupling, rule and
        /// spectral diagnostics, plus optional secondary transforms. Production
        /// owners use the explicit capability overload to omit unused tables.
        static CartesianReconstructionBank Build(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                                                 const ReconstructionSettings &settings, const Runtime::Array<real> &faceRule,
                                                 bool secondary = false);
        static CartesianReconstructionBank Build(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
                                                 const ReconstructionSettings &settings, const Runtime::Array<real> &faceRule,
                                                 const ReconstructionCapabilities &capabilities);
        CartesianReconstructionBank Placed(Runtime::Device device, Runtime::ExecutionContext context) const;
        Read AcquireRead(Runtime::ExecutionContext context = {}) const;
        void ValidateFor(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh) const;
        Runtime::Device Device() const;
        index RawCount() const;
        index CanonicalCount() const;
        index InverseCount() const;
        /// Requested class/level rows serving inverse and/or diagnostics.
        index SpectrumCount() const;
        index InteractionCount() const;
        ReconstructionStorageReport StorageReport() const;
    };

    extern template class CartesianReconstructionBank<2>;
    extern template class CartesianReconstructionBank<3>;
}
