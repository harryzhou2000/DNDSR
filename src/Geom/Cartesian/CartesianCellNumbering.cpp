#include "CartesianCellNumbering.hpp"
#include "Geom/Access/GeometryRows.hpp"
#include "Geom/TreeOverset/ActiveCellFaces.hpp"
#include <algorithm>

namespace DNDS::Geom::Cartesian
{
    struct CartesianCellNumbering::State
    {
        EntitySpace leaves, cells;
        std::vector<index> cellToLeaf, leafToCell;
        explicit State(const EntitySpace &source) : leaves(source), cells(source) {}
    };

    CartesianCellNumbering CartesianCellNumbering::Build(const TreeOverset::ActiveCellFaces &faces)
    {
        const auto &leaves = faces.Cells();
        std::vector<uint8_t> support;
        leaves.LocalStage([&]
                          {
            const auto read = faces.AcquireRead();
            const auto view = read.HostView();
            support.resize(size_t(leaves.NumOwned()));
            for (index i = 0; i < leaves.NumOwned(); ++i)
                support[size_t(i)] = view.IsActive(i); });
        return Build(leaves, support);
    }

    CartesianCellNumbering CartesianCellNumbering::Build(const EntitySpace &leaves, const std::vector<uint8_t> &support)
    {
        std::shared_ptr<State> state;
        index owned = 0;
        leaves.LocalStage([&]
                          {
            leaves.Validate();
            DNDS_check_throw_info(leaves.Kind() == EntityKind::Cell && support.size() == size_t(leaves.NumOwned()),
                                  "Cartesian support must cover each owned leaf");
            for (auto value : support)
            {
                DNDS_check_throw_info(value <= 1, "Cartesian support flags must be Boolean");
                owned += value;
            }
            state = std::make_shared<State>(leaves); });
        const auto compact = leaves.CreateSibling(EntityKind::Cell, owned);
        if (compact.NumGlobal() == leaves.NumGlobal())
            return CartesianCellNumbering(std::move(state));

        // The owner assigns global numerical IDs. A receiver cannot infer
        // an owner's compact ordinal from its own subset of material ghosts.
        Runtime::Array<index> ids;
        leaves.LocalStage([&]
                          {
            state->leafToCell.assign(size_t(leaves.NumLocal()), UnInitIndex);
            state->cellToLeaf.reserve(size_t(owned + leaves.NumGhost()));
            ids = Runtime::Array<index>(Runtime::RowLayout::Dense(leaves.NumOwned(), 1));
            auto write = ids.Write();
            const auto rows = write.View<Runtime::FixedRows<1, 1>>();
            const auto order = compact.ReadNumbering();
            for (index leaf = 0; leaf < leaves.NumOwned(); ++leaf)
            {
                rows(leaf, 0) = UnInitIndex;
                if (!support[size_t(leaf)]) continue;
                const index cell = index(state->cellToLeaf.size());
                state->leafToCell[size_t(leaf)] = cell;
                state->cellToLeaf.push_back(leaf);
                rows(leaf, 0) = order.LocalToGlobal(cell);
            } });
        EntityField<index> field(leaves, ids);
        auto route = field.BuildHaloRoute(leaves);
        auto binding = route.Bind(field, leaves);
        auto operation = binding.Begin();
        operation.Wait();
        std::vector<index> globals;
        leaves.LocalStage([&]
                          {
            const auto ghosts = binding.GhostValues().Read();
            const auto rows = ReadGeometryRows<1>(ghosts);
            for (index i = 0; i < leaves.NumGhost(); ++i)
            {
                const auto global = rows(i, 0);
                if (global == UnInitIndex) continue;
                const auto leaf = leaves.NumOwned() + i;
                DNDS_check_throw_info(global >= 0 && global < compact.NumGlobal() &&
                    compact.Owner(global) == leaves.Owner(leaves.LocalToGlobal(leaf)) &&
                    (globals.empty() || globals.back() < global), "Cartesian compact ghost order or ownership changed");
                state->leafToCell[size_t(leaf)] = index(state->cellToLeaf.size());
                state->cellToLeaf.push_back(leaf);
                globals.push_back(global);
            } });
        state->cells = compact.WithGhosts(globals);
        leaves.LocalStage([&]
                          {
            DNDS_check_throw_info(state->cells.NumLocal() == index(state->cellToLeaf.size()),
                                  "Cartesian compact ghost closure changed size");
            for (index i = 0; i < state->cells.NumGhost(); ++i)
                DNDS_check_throw_info(state->cells.LocalToGlobal(owned+i) == globals[size_t(i)],
                                      "Cartesian compact ghost publication changed order"); });
        return CartesianCellNumbering(std::move(state));
    }

    const EntitySpace &CartesianCellNumbering::Cells() const { return _state->cells; }
    const EntitySpace &CartesianCellNumbering::Leaves() const { return _state->leaves; }
    bool CartesianCellNumbering::IsIdentity() const { return _state->cells.NumGlobal() == _state->leaves.NumGlobal(); }

    index CartesianCellNumbering::CellToLeaf(index cell) const
    {
        DNDS_check_throw_info(cell >= 0 && cell < Cells().NumLocal(), "Cartesian cell outside numerical support");
        return IsIdentity() ? cell : _state->cellToLeaf[size_t(cell)];
    }

    index CartesianCellNumbering::LeafToCell(index leaf) const
    {
        DNDS_check_throw_info(leaf >= 0 && leaf < Leaves().NumLocal(), "Cartesian leaf outside material closure");
        return IsIdentity() ? leaf : _state->leafToCell[size_t(leaf)];
    }
}
