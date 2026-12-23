#pragma once

#include "CFV/Transition/ParentRangeTransfer.hpp"
#include "CFV/Transition/DerivedDataPolicy.hpp"
#include "Geom/Transition/MeshTransition.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <nlohmann/json.hpp>
#include <map>
#include <optional>
#include <variant>

namespace DNDS::CFV
{
    struct DerivedTransferRecord
    {
        std::string field;
        uint64_t ownedBytes = 0;
        bool migrated = false;
        std::string reason;
    };

    template <int dim>
    struct CartesianDerivedTransfer
    {
        static constexpr int dimension = dim;
        Geom::Cartesian::CartesianCellSpace<dim> sourceSpace, destinationSpace;
        Geom::Cartesian::CartesianSolidMask<dim> sourceSolid, destinationSolid;
        std::shared_ptr<const Geom::Cartesian::CartesianCellNumbering> sourceNumbering, destinationNumbering;
    };

    /// Setup transaction borrowed from Geom. Numerical owners use the same
    /// authoritative cell route and independently decide which derived values
    /// have a valid correspondence. No Geom callback owns a CFV/Cauchy array.
    class DerivedDataTransfer
    {
        const Geom::PreparedMeshTransition *_mesh = nullptr;
        std::optional<std::variant<CartesianDerivedTransfer<2>, CartesianDerivedTransfer<3>>> _cartesian;
        Runtime::RowTransferPlan _cells;
        std::unique_ptr<ParentRangeTransfer> _cellValues;
        std::vector<DerivedTransferRecord> _records;
        std::map<std::string, std::unique_ptr<ParentRangeTransfer>> _cellChildren;
        static std::vector<index> UnitPrefix(index rows)
        {
            std::vector<index> result(size_t(rows) + 1);
            std::iota(result.begin(), result.end(), index(0));
            return result;
        }
        static Runtime::RowTransferPlan CellRoute(const Geom::PreparedMeshTransition &mesh)
        {
            return mesh.ParentRows(Geom::EntityKind::Cell);
        }

    public:
        explicit DerivedDataTransfer(const Geom::PreparedMeshTransition &mesh)
            : _mesh(&mesh), _cells(CellRoute(mesh)), _cellValues(std::make_unique<ParentRangeTransfer>(_cells, UnitPrefix(_cells.SourceRows()))) {}
        /// The Geom replay proves every routed key/level and physical solid
        /// boundary before any numerical state is copied. This is a pure
        /// ownership transition; equal row counts alone never admit AMR.
        template <int dim>
        DerivedDataTransfer(const Geom::Cartesian::CartesianCellSpace<dim> &source,
                            const Geom::Cartesian::CartesianSolidMask<dim> &solid,
                            const Geom::Cartesian::CartesianCellSpace<dim> &destination,
                            Runtime::RowTransferPlan cells,
                            std::shared_ptr<const Geom::Cartesian::CartesianCellNumbering> numbering = {})
            : _cells(std::move(cells))
        {
            const auto snapshot = Geom::Cartesian::CartesianSolidSnapshot<dim>::Capture(source, solid);
            const auto routed = snapshot.Routed(_cells, destination);
            auto destinationSolid = routed.Replay(destination);
            const auto context = _cells.Context();
            Geom::Setup::AgreeControl(context, std::array<uint64_t, 1>{bool(numbering)});
            if (!numbering)
                numbering = std::make_shared<const Geom::Cartesian::CartesianCellNumbering>(
                    Geom::Cartesian::CartesianCellNumbering::Build(solid.Faces()));
            Runtime::Array<uint8_t> oldSupport, newSupport;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(numbering && numbering->Leaves().SameOrder(source.Cells()) &&
                                          _cells.SourceRows() == source.Cells().NumOwned() &&
                                          _cells.DestinationRows() == destination.Cells().NumOwned(),
                                      "Cartesian migration numbering or leaf route differs");
                oldSupport = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(_cells.SourceRows(), 1));
                newSupport = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(_cells.DestinationRows(), 1));
                auto write = oldSupport.Write();
                auto flags = write.View();
                for (index leaf = 0; leaf < _cells.SourceRows(); ++leaf)
                    flags(leaf, 0) = numbering->LeafToCell(leaf) != UnInitIndex; });
            Runtime::PayloadPlan(_cells, oldSupport.Layout(), newSupport.Layout(), Runtime::ElementSchema::For<uint8_t>())
                .Bind(oldSupport, newSupport)
                .Begin()
                .Wait();
            std::vector<uint8_t> support;
            context->LocalStage([&]
                                {
                const auto read = newSupport.Read();
                const auto flags = read.View();
                support.resize(size_t(_cells.DestinationRows()));
                for (index leaf = 0; leaf < _cells.DestinationRows(); ++leaf)
                    support[size_t(leaf)] = flags(leaf, 0); });
            auto target = std::make_shared<const Geom::Cartesian::CartesianCellNumbering>(
                Geom::Cartesian::CartesianCellNumbering::Build(destination.Cells(), support));
            std::vector<std::vector<index>> send(_cells.SendRows().size()), receive(_cells.ReceiveRows().size());
            context->LocalStage([&]
                                {
                for (size_t peer = 0; peer < send.size(); ++peer)
                {
                    for (const auto leaf : _cells.SendRows()[peer])
                    {
                        const auto cell = numbering->LeafToCell(leaf);
                        if (cell != UnInitIndex)
                            send[peer].push_back(cell);
                    }
                    for (const auto leaf : _cells.ReceiveRows()[peer])
                    {
                        const auto cell = target->LeafToCell(leaf);
                        if (cell != UnInitIndex)
                            receive[peer].push_back(cell);
                    }
                } });
            _cells = Runtime::RowTransferPlan::Known(context, numbering->Cells().NumOwned(), target->Cells().NumOwned(),
                                                     std::move(send), std::move(receive));
            _cellValues = std::make_unique<ParentRangeTransfer>(_cells, UnitPrefix(_cells.SourceRows()));
            _cartesian.emplace(CartesianDerivedTransfer<dim>{source, destination, solid, std::move(destinationSolid),
                                                             std::move(numbering), std::move(target)});
        }
        bool IsCartesian() const { return bool(_cartesian); }
        const Geom::PreparedMeshTransition &Mesh() const
        {
            DNDS_check_throw_info(_mesh, "this cell transfer has no unstructured mesh transition");
            return *_mesh;
        }
        template <class Function>
        decltype(auto) VisitCartesian(Function &&function) const
        {
            DNDS_check_throw_info(_cartesian, "this cell transfer has no Cartesian geometry");
            return std::visit(std::forward<Function>(function), *_cartesian);
        }
        const Runtime::RowTransferPlan &Cells() const { return _cells; }
        const ParentRangeTransfer &CellChildren(const std::string &rule, std::vector<index> prefix)
        {
            auto found = _cellChildren.find(rule);
            if (found != _cellChildren.end())
            {
                DNDS_check_throw_info(found->second->SourceOffsets() == prefix, "derived child rule reused with another ordering");
                return *found->second;
            }
            auto route = std::make_unique<ParentRangeTransfer>(_cells, std::move(prefix));
            return *_cellChildren.emplace(rule, std::move(route)).first->second;
        }
        const std::vector<DerivedTransferRecord> &Records() const { return _records; }
        void Record(std::string field, uint64_t bytes, bool migrated, std::string reason = {})
        {
            _records.push_back({std::move(field), bytes, migrated, std::move(reason)});
        }
        template <class T>
        void CopyCells(const Runtime::Array<T> &source, Runtime::Array<T> &destination, index width, const std::string &name)
        {
            _cellValues->Copy(source, destination, width);
            Record(name, IndexBounds::Multiply<uint64_t>(_cells.DestinationRows(), IndexBounds::Multiply<uint64_t>(width, sizeof(T), "derived row bytes"), "derived cell bytes"), true);
        }
    };
}
