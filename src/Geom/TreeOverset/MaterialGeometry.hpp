#pragma once

#include "Geom/Elements/Geometry/P1Queries.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <map>

namespace DNDS::Geom::TreeOverset
{
    /// A body is closed in the represented domain. An optional symmetry
    /// side is a logical closure, never a source of contacts or wall loads.
    struct FittedSymmetry
    {
        int side = -1, zone = 0;
        real tolerance = 0;
        bool Enabled() const { return side >= 0; }
    };

    struct FittedBoundary
    {
        std::vector<int> wallZones;
        FittedSymmetry symmetry;
    };

    /// Local face bits always use the Elements registry's original cell slots.
    /// An interior cut is emitted by the selected parent, whichever side owns
    /// the native face. A wall remains identifiable after support cancellation.
    struct MaterialFaces
    {
        uint8_t wall = 0, exterior = 0, symmetry = 0;
        static constexpr uint8_t Bit(int slot) { return uint8_t(1u << slot); }
    };

    struct MaterialFace
    {
        Elem::ElemType type = Elem::UnknownElem;
        std::array<real, 12> coordinates{};
        ElementsGeometry::P1GeometryView Geometry() const &
        {
            return {type, coordinates.data(), Elem::Element{type}.GetNumNodes()};
        }
        ElementsGeometry::P1GeometryView Geometry() && = delete;
    };

    /// Fixed-size gather/transport value for one real FG cell. A native
    /// snapshot stores the node field once, independently of cell valence.
    struct MaterialCell
    {
        uint32_t body = 0;
        MaterialFaces faces;
        index persistentId = -1;
        Elem::ElemType type = Elem::UnknownElem;
        std::array<real, 24> coordinates{};
        std::array<real, 8> distance{}, nodalError{};
        real interpolationError = 0;

        ElementsGeometry::P1GeometryView Geometry() const &
        {
            return {type, coordinates.data(), ElementsGeometry::Capabilities(type).nodes};
        }
        ElementsGeometry::P1GeometryView Geometry() && = delete;
        MaterialFace Face(unsigned slot) const
        {
            Elem::Element element{type};
            DNDS_check_throw_info(slot < unsigned(element.GetNumFaces()), "invalid material face slot");
            const std::array<int, 8> corners{0, 1, 2, 3, 4, 5, 6, 7};
            std::array<int, 4> nodes{};
            element.ExtractFaceNodes(slot, corners, nodes);
            MaterialFace result;
            result.type = element.ObtainFace(slot).type;
            const auto count = element.ObtainFace(slot).GetNumNodes();
            for (int i = 0; i < count; ++i)
                std::copy_n(coordinates.begin() + nodes[i] * 3, 3, result.coordinates.begin() + i * 3);
            return result;
        }
        void Validate(int dimension) const;
    };

    /// Geometry and bounded material distances share one unique-row packet.
    struct MaterialPayload
    {
        static constexpr size_t Coordinates = std::tuple_size_v<decltype(MaterialCell::coordinates)>;
        static constexpr size_t Nodes = std::tuple_size_v<decltype(MaterialCell::distance)>;
        static constexpr size_t Width = Coordinates + 2 * Nodes + 1;
        static_assert(sizeof(real) == sizeof(uint64_t));
        using Values = std::array<real, Width>;

        static Values Encode(const MaterialCell &cell)
        {
            Values values;
            auto next = std::copy(cell.coordinates.begin(), cell.coordinates.end(), values.begin());
            next = std::copy(cell.distance.begin(), cell.distance.end(), next);
            next = std::copy(cell.nodalError.begin(), cell.nodalError.end(), next);
            *next = cell.interpolationError;
            return values;
        }

        template <class Row>
        static void Decode(const Row &values, MaterialCell &cell)
        {
            DNDS_check_throw_info(values.size() == Width, "incomplete material geometry payload");
            std::copy_n(values.begin(), Coordinates, cell.coordinates.begin());
            std::copy_n(values.begin() + Coordinates, Nodes, cell.distance.begin());
            std::copy_n(values.begin() + Coordinates + Nodes, Nodes, cell.nodalError.begin());
            cell.interpolationError = values[Width - 1];
        }
    };
}
