#pragma once

#include "CartesianMeshView.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Enumerate one rank-local component of clear owned leaves, including
    /// all hanging subfaces. The caller premarks possible wall contacts.
    /// Periodic translations cannot certify continuity of a physical side.
    template <int dim, class Visit>
    DNDS_LOCAL_OPERATOR void VisitClearComponent(const CartesianMeshView<dim> &view, size_t seed,
                                                 std::vector<uint8_t> &visited, std::vector<index> &rows, Visit visit)
    {
        rows.clear();
        rows.push_back(index(seed));
        visited[seed] = 1;
        for (size_t head = 0; head < rows.size(); ++head)
        {
            const auto row = rows[head];
            visit(size_t(row));
            for (const auto face : view.CellFaces(row))
            {
                if (view.IsPeriodicFace(face))
                    continue;
                const index other = view.OtherCell(row, face);
                if (other >= 0 && size_t(other) < visited.size() && !visited[size_t(other)])
                {
                    visited[size_t(other)] = 1;
                    rows.push_back(other);
                }
            }
        }
    }
}
