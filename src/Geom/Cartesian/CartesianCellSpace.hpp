#pragma once

#include "CartesianTreeMesh.hpp"
#include "Geom/Access/EntityField.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Immutable owned flags in one retained cell order. Copies share the
    /// same publication. Constructing a new mask always creates a new identity.
    class CellActivity
    {
        struct State
        {
            EntitySpace cells;
            std::vector<uint8_t> flags;

            State(EntitySpace order, const std::vector<uint8_t> &values)
                : cells(std::move(order)), flags(values) {}
        };
        std::shared_ptr<const State> _state;

    public:
        CellActivity(EntitySpace cells, const std::vector<uint8_t> &flags)
        {
            cells.Validate();
            DNDS_check_throw_info(cells.Kind() == EntityKind::Cell && flags.size() == size_t(cells.NumOwned()),
                                  "activity requires one flag per owned cell");
            for (auto flag : flags)
                DNDS_check_throw_info(flag <= 1, "invalid Cartesian activity flag");
            _state = std::make_shared<State>(std::move(cells), flags);
        }
        const EntitySpace &Cells() const { return _state->cells; }
        const std::vector<uint8_t> &Flags() const { return _state->flags; }
        std::shared_ptr<const void> Publication() const { return _state; }
        void ValidateFor(const EntitySpace &space) const
        {
            DNDS_check_throw_info(_state && Cells().SameOrder(space), "activity belongs to a different cell space");
        }
    };

    /// Native cell/field association for one immutable Cartesian publication.
    /// Owned rows are curve ordered; ghost rows use ascending owner/local order,
    /// exactly matching the mesh view and ordinary EntitySpace halo routes.
    /// No dummy UnstructuredMesh or global entity list is constructed.
    template <int dim>
    class CartesianCellSpace
    {
        struct State
        {
            std::shared_ptr<const uint8_t> identity = std::make_shared<const uint8_t>(0);
            CartesianTreeMesh<dim> mesh;
            EntitySpace cells;
            State(CartesianTreeMesh<dim> source, EntitySpace space) : mesh(std::move(source)), cells(std::move(space)) {}
        };
        std::shared_ptr<const State> _state;
        explicit CartesianCellSpace(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        static CartesianCellSpace Build(CartesianTreeMesh<dim> mesh)
        {
            const auto &tree = mesh.Topology();
            const auto context = tree.Context();
            const auto counts = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{uint64_t(tree.OwnedCount())});
            std::vector<index> offsets;
            std::vector<index> ghosts;
            context->LocalStage([&]
                                {
                offsets.push_back(0);
                for (const auto &count : counts)
                {
                    DNDS_check_throw_info(count[0] <= uint64_t(INT64_MAX - offsets.back()), "Cartesian cell numbering overflow");
                    offsets.push_back(offsets.back() + index(count[0]));
                }
                const auto read = mesh.AcquireRead();
                const auto view = read.HostView();
                ghosts.reserve(size_t(view.localCells-view.ownedCells));
                for (index row = 0; row < view.localCells; ++row)
                {
                    const auto owner = view.cellOwners(row,0), local = view.cellOwners(row,1);
                    DNDS_check_throw_info(owner >= 0 && owner < tree.Size() && local >= 0 &&
                        local < offsets[size_t(owner)+1]-offsets[size_t(owner)], "invalid Cartesian cell owner row");
                    if (row < view.ownedCells)
                        DNDS_check_throw_info(owner == tree.Rank() && local == row, "Cartesian owned order differs from tree");
                    else
                    {
                        DNDS_check_throw_info(owner != tree.Rank(), "Cartesian ghost is locally owned");
                        const auto global = offsets[size_t(owner)] + local;
                        DNDS_check_throw_info(ghosts.empty() || ghosts.back() < global, "Cartesian ghost order is not canonical");
                        ghosts.push_back(global);
                    }
                } });
            auto cells = EntitySpace::CreateOwned(EntityKind::Cell, MPIInfo(context->Communicator()), tree.OwnedCount())
                             .WithCommunication(context)
                             .WithGhosts(ghosts);
            std::shared_ptr<const State> result;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(cells.NumGhost() == index(ghosts.size()), "Cartesian field ghost extent changed");
                for (size_t row=0; row<ghosts.size(); ++row)
                    DNDS_check_throw_info(cells.LocalToGlobal(cells.NumOwned()+index(row)) == ghosts[row], "Cartesian field ghost order changed");
                result = std::make_shared<State>(std::move(mesh),std::move(cells)); });
            return CartesianCellSpace(std::move(result));
        }
        const EntitySpace &Cells() const { return _state->cells; }
        const CartesianTreeMesh<dim> &Mesh() const { return _state->mesh; }
        std::shared_ptr<const void> Publication() const { return _state->identity; }
        /// Place compact mesh input without rebuilding numbering or halo routes.
        /// Field payload placement remains the EntityField/Runtime caller's task.
        CartesianCellSpace Placed(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            auto mesh = Mesh().Placed(device, context);
            if (device == Mesh().GetDevice())
                return *this;
            auto state = std::make_shared<State>(std::move(mesh), Cells());
            state->identity = _state->identity;
            return CartesianCellSpace(std::move(state));
        }
        void ValidateFor(const CartesianTreeMesh<dim> &mesh) const
        {
            Cells().Validate();
            // Retained tree identity includes topology and ownership. Root
            // geometry comes from the retained mesh, never another caller copy.
            DNDS_check_throw_info(mesh.Publication() == _state->mesh.Publication(), "Cartesian cell space belongs to another mesh publication");
        }
        /// Unique within this leaf publication and stable for an unchanged leaf
        /// across repartition. Use the FULL (level,anchor) key for AMR history:
        /// a parent and its first descendant can have the same interval begin.
        index OwnedRouteCellId(index row) const
        {
            const auto &tree = Mesh().Topology();
            const auto code = tree.Codec().Interval(tree.OwnedNode(row)).begin;
            DNDS_check_throw_info(code <= uint64_t(INT64_MAX), "Cartesian route cell identity overflow");
            return index(code);
        }
        template <class T>
        EntityField<T> BuildField(index width, index stride = -1) const
        {
            Cells().Validate();
            DNDS_check_throw_info(width > 0 && (stride == -1 || stride >= width), "invalid Cartesian field layout");
            return EntityField<T>(Cells(), Runtime::Array<T>(Runtime::RowLayout::Dense(size_t(Cells().NumOwned()), width,
                                                                                       stride == -1 ? width : stride)));
        }
    };
}
