#pragma once

#include "CartesianCellSpace.hpp"
#include "CartesianCellNumbering.hpp"
#include <optional>

namespace DNDS::Geom::Cartesian
{
    /// A local numerical projection of one retained leaf publication. Face IDs
    /// and integration geometry remain in the original mesh order.
    template <int dim>
    class CartesianActiveSpace
    {
        struct State
        {
            CartesianCellSpace<dim> leaves;
            CartesianCellNumbering numbering;
            Runtime::Array<uint32_t> keys;
            Runtime::Array<index> owners, faces, faceCells;
            Runtime::Array<uint8_t> offsets;
            Runtime::Array<NodePeriodicBits> bits;
            State(CartesianCellSpace<dim> l, CartesianCellNumbering n) : leaves(std::move(l)), numbering(std::move(n)) {}
        };
        std::shared_ptr<const State> _state;
        explicit CartesianActiveSpace(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        class Read
        {
            std::shared_ptr<const State> _state;
            typename CartesianTreeMesh<dim>::Read _mesh;
            std::unique_ptr<EntitySpace::NumberingRead> _leafNumbering, _cellNumbering;
            std::optional<Runtime::Array<uint32_t>::ReadLease> _keys;
            std::optional<Runtime::Array<index>::ReadLease> _owners, _faces, _faceCells;
            std::optional<Runtime::Array<uint8_t>::ReadLease> _offsets;
            std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> _bits;
            Runtime::ExecutionContext _context;
            Runtime::Completion _completion;
            bool _completed = false;
            friend class CartesianActiveSpace;
            Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context)
                : _state(std::move(state)), _mesh(_state->leaves.Mesh().AcquireRead(context)),
                  _leafNumbering(std::make_unique<EntitySpace::NumberingRead>(_state->numbering.Leaves().ReadNumbering())),
                  _cellNumbering(std::make_unique<EntitySpace::NumberingRead>(_state->numbering.Cells().ReadNumbering())), _context(context)
            {
                if (!_state->numbering.IsIdentity())
                {
                    _keys.emplace(_state->keys.Read(context));
                    _owners.emplace(_state->owners.Read(context));
                    _faces.emplace(_state->faces.Read(context));
                    _faceCells.emplace(_state->faceCells.Read(context));
                    _offsets.emplace(_state->offsets.Read(context));
                    if (_state->leaves.Mesh().Periodic().Mask())
                        _bits.emplace(_state->bits.Read(context));
                }
                View().ValidateDevice(context.device);
            }

        public:
            Read(const Read &) = delete;
            Read(Read &&) noexcept = default;
            ~Read()
            {
                try
                {
                    Wait();
                }
                catch (...)
                {
                }
            }
            CartesianMeshKernelView<dim> View() const
            {
                DNDS_check_throw_info(_state && !_completed, "active Cartesian read was moved or sealed");
                auto view = _mesh.View();
                if (_keys)
                {
                    view.cellKeys = ReadGeometryRows<dim + 1>(*_keys);
                    view.cellOwners = ReadGeometryRows<2>(*_owners);
                    view.cellFaces = ReadIncidenceRows(*_faces);
                    view.faceCells = ReadGeometryRows<2>(*_faceCells);
                    view.sideOffsets = ReadGeometryRows<2 * dim + 1>(*_offsets);
                    if (_bits)
                        view.cellFaceBits = ReadIncidenceRows(*_bits);
                    view.ownedCells = _state->numbering.Cells().NumOwned();
                    view.localCells = _state->numbering.Cells().NumLocal();
                    view.publicationIdentity = _state->numbering.Publication().get();
                    view.projectedCells = true;
                }
                return view;
            }
            void Complete(Runtime::Completion completion)
            {
                DNDS_check_throw_info(_state && !_completed && completion.Matches(_context), "active Cartesian completion mismatch");
                _completion = std::move(completion);
                _completed = true;
                _mesh.Complete(_completion);
                if (_keys)
                {
                    _keys->Complete(_completion);
                    _owners->Complete(_completion);
                    _faces->Complete(_completion);
                    _faceCells->Complete(_completion);
                    _offsets->Complete(_completion);
                    if (_bits)
                        _bits->Complete(_completion);
                }
            }
            void Wait()
            {
                if (!_state)
                    return;
                if (!_completed)
                    Complete(Runtime::Completion::Record(_context));
                _completion.Wait();
            }
        };

        static CartesianActiveSpace Build(const CartesianCellSpace<dim> &leaves, const CartesianCellNumbering &numbering)
        {
            leaves.ValidateFor(leaves.Mesh());
            DNDS_check_throw_info(leaves.Mesh().GetDevice() == Runtime::Device::Host() &&
                                      leaves.Cells().SameOrder(numbering.Leaves()),
                                  "compact Cartesian numbering has a different leaf publication");
            numbering.Cells().Validate();
            auto state = std::make_shared<State>(leaves, numbering);
            if (numbering.IsIdentity())
                return CartesianActiveSpace(std::move(state));
            const auto read = leaves.Mesh().AcquireRead();
            const auto view = read.View();
            const auto &cells = numbering.Cells();
            std::vector<index> geometry(size_t(view.localCells), UnInitIndex);
            std::vector<index> inverse;
            inverse.reserve(size_t(view.localCells));
            for (index cell = 0; cell < cells.NumLocal(); ++cell)
            {
                const auto leaf = numbering.CellToLeaf(cell);
                DNDS_check_throw_info(leaf >= 0 && leaf < view.localCells && geometry[size_t(leaf)] == UnInitIndex &&
                                          numbering.LeafToCell(leaf) == cell &&
                                          ((cell < cells.NumOwned()) == (leaf < view.ownedCells)),
                                      "invalid compact Cartesian mapping");
                geometry[size_t(leaf)] = cell;
                inverse.push_back(leaf);
            }
            for (index leaf = 0; leaf < view.localCells; ++leaf)
                if (geometry[size_t(leaf)] == UnInitIndex)
                {
                    DNDS_check_throw_info(numbering.LeafToCell(leaf) == UnInitIndex, "inconsistent excluded Cartesian leaf");
                    geometry[size_t(leaf)] = index(inverse.size());
                    inverse.push_back(leaf);
                }
            state->keys = Runtime::BuildArrayRows<uint32_t>(inverse.size(), [](size_t)
                                                            { return dim + 1; }, [&](size_t row, auto out)
                                                            { for (int j = 0; j <= dim; ++j) out[j] = view.cellKeys(inverse[row], j); }, dim + 1);
            const auto cellNumbering = cells.ReadNumbering();
            state->owners = Runtime::BuildArrayRows<index>(size_t(cells.NumLocal()), [](size_t)
                                                           { return 2; }, [&](size_t row, auto out)
                                                           { const auto owner = cellNumbering.OwnerRow(cellNumbering.LocalToGlobal(index(row))); out[0] = owner.first; out[1] = owner.second; }, 2);
            state->faces = Runtime::BuildArrayRows<index>(size_t(cells.NumOwned()), [&](size_t row)
                                                          { return view.cellFaces[numbering.CellToLeaf(index(row))].size(); }, [&](size_t row, auto out)
                                                          { const auto in = view.cellFaces[numbering.CellToLeaf(index(row))]; std::copy(in.begin(), in.end(), out.begin()); });
            state->offsets = Runtime::BuildArrayRows<uint8_t>(size_t(cells.NumOwned()), [](size_t)
                                                              { return 2 * dim + 1; }, [&](size_t row, auto out)
                                                              { for (int j = 0; j <= 2 * dim; ++j) out[j] = view.sideOffsets(numbering.CellToLeaf(index(row)), j); }, 2 * dim + 1);
            if (view.periodic.Mask())
                state->bits = Runtime::BuildArrayRows<NodePeriodicBits>(size_t(cells.NumOwned()), [&](size_t row)
                                                                        { return view.cellFaceBits[numbering.CellToLeaf(index(row))].size(); }, [&](size_t row, auto out)
                                                                        { const auto in = view.cellFaceBits[numbering.CellToLeaf(index(row))]; std::copy(in.begin(), in.end(), out.begin()); });
            state->faceCells = Runtime::BuildArrayRows<index>(size_t(view.localFaces), [](size_t)
                                                              { return 2; }, [&](size_t row, auto out)
                                                              { for (int j = 0; j < 2; ++j) { const auto leaf = view.faceCells(index(row), j); out[j] = leaf == UnInitIndex ? leaf : geometry.at(size_t(leaf)); } }, 2);
            state->keys.SetName("Geom/Cartesian/ActiveSpace/cellKeys", DNDS_ALLOCATION_SITE());
            state->owners.SetName("Geom/Cartesian/ActiveSpace/cellOwners", DNDS_ALLOCATION_SITE());
            state->faces.SetName("Geom/Cartesian/ActiveSpace/cellFaces", DNDS_ALLOCATION_SITE());
            state->faceCells.SetName("Geom/Cartesian/ActiveSpace/faceCells", DNDS_ALLOCATION_SITE());
            state->offsets.SetName("Geom/Cartesian/ActiveSpace/sideOffsets", DNDS_ALLOCATION_SITE());
            if (leaves.Mesh().Periodic().Mask())
                state->bits.SetName("Geom/Cartesian/ActiveSpace/cellFacePeriodicBits", DNDS_ALLOCATION_SITE());
            return CartesianActiveSpace(std::move(state));
        }
        const CartesianCellNumbering &Numbering() const { return _state->numbering; }
        const CartesianCellSpace<dim> &LeafSpace() const { return _state->leaves; }
        CartesianActiveSpace Placed(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            const auto current = _state->leaves.Mesh().GetDevice();
            DNDS_check_throw_info(device.IsValid() && context.device == (device == Runtime::Device::Host() ? current : device), "active Cartesian placement context mismatch");
            if (device == current)
                return *this;
            auto state = std::make_shared<State>(*_state);
            state->leaves = _state->leaves.Placed(device, context);
            if (!state->numbering.IsIdentity())
            {
                state->keys = _state->keys.To(device, context);
                state->owners = _state->owners.To(device, context);
                state->faces = _state->faces.To(device, context);
                state->faceCells = _state->faceCells.To(device, context);
                state->offsets = _state->offsets.To(device, context);
                if (state->leaves.Mesh().Periodic().Mask())
                    state->bits = _state->bits.To(device, context);
            }
            return CartesianActiveSpace(std::move(state));
        }
        Read AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            DNDS_check_throw_info(_state && context.device == _state->leaves.Mesh().GetDevice(), "active Cartesian read placement mismatch");
            _state->numbering.Cells().Validate();
            _state->numbering.Leaves().Validate();
            return Read(_state, context);
        }
    };
}
