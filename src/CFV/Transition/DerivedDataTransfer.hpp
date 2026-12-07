#pragma once

#include "CFV/Transition/ParentRangeTransfer.hpp"
#include "CFV/Transition/DerivedDataPolicy.hpp"
#include "Geom/Transition/MeshTransition.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include <nlohmann/json.hpp>
#include <map>

namespace DNDS::CFV
{
    struct DerivedTransferRecord
    {
        std::string field;
        uint64_t ownedBytes = 0;
        bool migrated = false;
        std::string reason;
    };

    /// Setup transaction borrowed from Geom. Numerical owners use the same
    /// authoritative cell route and independently decide which derived values
    /// have a valid correspondence. No Geom callback owns a CFV/Cauchy array.
    class DerivedDataTransfer
    {
        const Geom::PreparedMeshTransition *_mesh;
        Runtime::RowTransferPlan _cells;
        ParentRangeTransfer _cellValues;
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
            : _mesh(&mesh), _cells(CellRoute(mesh)), _cellValues(_cells, UnitPrefix(_cells.SourceRows())) {}
        const Geom::PreparedMeshTransition &Mesh() const { return *_mesh; }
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
            _cellValues.Copy(source, destination, width);
            Record(name, IndexBounds::Multiply<uint64_t>(_cells.DestinationRows(), IndexBounds::Multiply<uint64_t>(width, sizeof(T), "derived row bytes"), "derived cell bytes"), true);
        }
    };
}
