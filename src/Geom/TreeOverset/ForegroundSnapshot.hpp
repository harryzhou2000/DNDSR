#pragma once

#include "MaterialGeometry.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include <iterator>
#include "Geom/Access/EntityField.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// A concatenation of immutable native sources or explicitly supplied
    /// real P1 rows. Copying the index shares the sources. Access by value
    /// gathers one cell into caller scratch and keeps no expanded cell table.
    class MaterialRows
    {
        struct Native;
        struct Block
        {
            size_t begin = 0, end = 0;
            std::shared_ptr<const Native> native;
            std::shared_ptr<const std::vector<MaterialCell>> rows;
        };
        std::vector<Block> _blocks;
        size_t _size = 0;
        const Block &At(size_t row) const;
        friend struct ForegroundSnapshot;

    public:
        MaterialRows() = default;
        MaterialRows(std::vector<MaterialCell> rows);
        MaterialRows(std::initializer_list<MaterialCell> rows) : MaterialRows(std::vector<MaterialCell>(rows)) {}
        void Append(const MaterialRows &body);
        size_t size() const { return _size; }
        bool empty() const { return !_size; }
        size_t Offset(uint32_t body, const MaterialRows &capture) const;
        MaterialFaces Faces(size_t row) const;
        uint32_t Body(size_t row) const;
        MaterialCell operator[](size_t row) const;
        MaterialCell at(size_t row) const { return (*this)[row]; }
        index NativeRow(size_t row) const { return index(row - At(row).begin); }
        std::array<real, 16> NumericalDistance(size_t row) const;
        /// Marks native support faces for the proposed flags. All member
        /// halos are posted through one coupling-wide batch before reads.
        std::vector<uint8_t> SelectedFaces(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                           size_t bodies, const Runtime::Array<uint8_t> &active) const;
        bool NativeTopology() const;
        /// A declared physical wall must have at least one native face on
        /// the coupling group, even if this rank owns no such face.
        bool DeclaresWall(uint32_t body) const;
        struct Iterator
        {
            using iterator_category = std::input_iterator_tag;
            using value_type = MaterialCell;
            using difference_type = std::ptrdiff_t;
            using reference = MaterialCell;
            using pointer = void;
            const MaterialRows &source;
            size_t position;
            MaterialCell operator*() const { return source[position]; }
            Iterator &operator++()
            {
                ++position;
                return *this;
            }
            bool operator!=(const Iterator &other) const { return position != other.position; }
            bool operator==(const Iterator &other) const { return position == other.position; }
        };
        Iterator begin() const { return {*this, 0}; }
        Iterator end() const { return {*this, _size}; }
    };

    /// A stationary owned material snapshot in native cell order. It pins
    /// the immutable topology and freezes field values per node. No geometry
    /// or distance is interpolated during capture.
    /// The controller supplies all FG slots, including absent ones. Owner
    /// ranks are translated into the coupling group for the joint node pull.
    /// Capture is the one-slot standalone adapter.
    struct ForegroundSnapshot
    {
        std::shared_ptr<const UnstructuredMeshState> source;
        EntitySpace cellSpace;
        uint32_t body = 0;
        uint64_t fieldVersion = 0;
        MaterialRows cells;

        /// Mesh and fields are borrowed through CaptureBatch.
        /// A missing mesh still names its body, generation and field pair.
        struct Input
        {
            OptionalRef<UnstructuredMesh> mesh;
            uint32_t body;
            OptionalRef<const EntityField<real>> distance;
            OptionalRef<const EntityField<real>> error;
            uint64_t version;
            std::string distanceName, errorName;
            FittedBoundary boundary;
        };
        static std::vector<std::optional<ForegroundSnapshot>> CaptureBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &, const std::vector<Input> &);
        static ForegroundSnapshot Capture(UnstructuredMesh &mesh, uint32_t body,
                                          EntityField<real> &nodalDistanceAndError,
                                          const EntityField<real> &cellInterpolationError,
                                          uint64_t fieldVersion);
    };
}
