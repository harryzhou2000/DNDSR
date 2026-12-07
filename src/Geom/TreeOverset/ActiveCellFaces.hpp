#pragma once

#include "Geom/Access/EntityField.hpp"
#include "Geom/Access/MeshView.hpp"
#include <functional>

namespace DNDS::Geom::TreeOverset
{
    enum class ActiveFaceKind : uint8_t
    {
        Neighbor,
        PhysicalBoundary,
        OversetFar,
        OversetHole,
        PhysicalSolid
    };

    /// Shared topology projection policy for an inactive interior neighbor.
    /// The callback reads preprepared local/ghost metadata only, never MPI.
    /// Overset remains the default for existing assembly callers.
    struct InactiveBoundaryPolicy
    {
        enum class Kind : uint8_t
        {
            Overset,
            PhysicalSolid
        };
        Kind kind = Kind::Overset;
        uint64_t identity = 0;
        std::function<int32_t(index activeCell, index face, index inactiveCell)> physicalZone;
    };

    /// One incidence of a face on an active, owned cell. A hole is never an
    /// ordinary neighbor: neighbor is present ONLY for Kind::Neighbor. slot and
    /// back retain the original incidence, including self-periodic occurrences.
    struct ActiveFaceIncidence
    {
        index face = UnInitIndex, neighbor = UnInitIndex;
        rowsize slot = 0;
        int32_t zone = 0;
        ActiveFaceKind kind = ActiveFaceKind::PhysicalBoundary;
        bool back = false;
        bool IsOverset() const { return kind == ActiveFaceKind::OversetFar || kind == ActiveFaceKind::OversetHole; }
    };

    struct ActiveFaceReceiver
    {
        index cell = UnInitIndex;
        ActiveFaceIncidence incidence;
    };

    /// Borrowed CPU operator descriptor. Material cell/face numbering is
    /// unchanged. Inactive owned rows have no operator incidences. The compact
    /// owned list and every receiver are owned by the active CELL's rank, which
    /// can differ from the original face owner. Retain Read through CPU work.
    struct ActiveCellFacesView
    {
        Runtime::ArrayView<const uint8_t> active;
        Runtime::ArrayView<const index> owned;
        Runtime::ArrayView<const ActiveFaceIncidence> faces;
        Runtime::ArrayView<const ActiveFaceReceiver> receivers;
        bool IsActive(index localCell) const { return active(localCell, 0) != 0; }
        auto CellFaces(index ownedCell) const { return faces[ownedCell]; }
    };

    /// Immutable topology/mask projection, with a native EntitySpace and one
    /// ordinary owned-to-ghost mask exchange. Construction is collective on
    /// the DOMAIN context; a coupling coordinator must separately arrange absent
    /// domains and error propagation. No global entity list is constructed.
    class ActiveCellFaces
    {
        struct State;
        std::shared_ptr<const State> _state;
        explicit ActiveCellFaces(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        class Read
        {
            friend class ActiveCellFaces;
            std::shared_ptr<const State> _state;
            EntitySpace::NumberingRead _numbering;
            Runtime::Array<uint8_t>::ReadLease _active;
            Runtime::Array<index>::ReadLease _owned;
            Runtime::Array<ActiveFaceIncidence>::ReadLease _faces;
            Runtime::Array<ActiveFaceReceiver>::ReadLease _receivers;
            explicit Read(std::shared_ptr<const State> state);

        public:
            ActiveCellFacesView HostView() const;
        };

        /// incidence is borrowed only during this call. sourceGeometry and
        /// masks identify retained immutable publications. validateSource must
        /// be local and read-only. farZones names explicit absent-parent faces;
        /// a physical boundary with no configured BC remains physical here and
        /// must be rejected by a numerical BC consumer until it is configured.
        static ActiveCellFaces Prepare(
            std::shared_ptr<Runtime::CommunicationContext> context, EntitySpace cells,
            CellFaceIncidenceView incidence, std::vector<uint8_t> ownedActive,
            std::vector<int32_t> farZones, std::shared_ptr<const void> sourceGeometry,
            std::shared_ptr<const void> masks, std::function<void()> validateSource,
            InactiveBoundaryPolicy inactiveBoundary = {});

        void Validate() const;
        void ValidateFor(const EntitySpace &cells, const std::shared_ptr<const void> &geometry,
                         const std::shared_ptr<const void> &masks) const;
        const EntitySpace &Cells() const;
        index NumActiveOwned() const;
        index NumReceivers() const;
        Read AcquireRead() const;
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
