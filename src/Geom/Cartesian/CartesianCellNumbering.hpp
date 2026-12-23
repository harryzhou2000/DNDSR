#pragma once

#include "Geom/Access/EntitySpace.hpp"

namespace DNDS::Geom::TreeOverset
{
    class ActiveCellFaces;
}

namespace DNDS::Geom::Cartesian
{
    /// Immutable ordering of numerical cells on a retained leaf closure.
    /// Moving stages may share support while exposing different equations.
    /// Only Build communicates. Conversions are local setup operations.
    class CartesianCellNumbering
    {
        struct State;
        std::shared_ptr<const State> _state;
        explicit CartesianCellNumbering(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        static CartesianCellNumbering Build(const EntitySpace &leaves, const std::vector<uint8_t> &ownedSupport);
        static CartesianCellNumbering Build(const TreeOverset::ActiveCellFaces &faces);
        const EntitySpace &Leaves() const;
        const EntitySpace &Cells() const;
        /// True only when all ranks have the original owner and ghost rows.
        bool IsIdentity() const;
        index CellToLeaf(index cell) const;
        /// An excluded material leaf returns UnInitIndex.
        index LeafToCell(index leaf) const;
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
