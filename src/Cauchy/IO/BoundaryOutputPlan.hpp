#pragma once

#include "Cauchy/IO/BoundaryOutputGeometry.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/IO/NativeMeshOutput.hpp"

namespace DNDS::Cauchy
{
    class PreparedDomainGeometry;
    struct BoundaryOutputGeometry
    {
        std::shared_ptr<Geom::UnstructuredMesh> mesh;
        /// Numerical gather map in FV order. Statistics require only rows
        /// and the optional CUDA mirror. File geometry is prepared lazily.
        Runtime::Array<BoundaryOutputRow> rows;
        std::optional<Runtime::RowTransferPlan> route;
        Runtime::Array<real> normals;
        std::shared_ptr<const std::vector<int>> zones;
        std::shared_ptr<const std::vector<std::pair<int, std::string>>> names;
        /// Active boundary patches are output-only P1 buffers,
        /// ordered by the owned active parent, never a synthetic solver mesh.
        std::shared_ptr<const Geom::NativeMeshOutput> patches;
        /// Reuse the immutable gather map on each accepted CUDA sample.
        std::optional<Runtime::Array<BoundaryOutputRow>> deviceRows;

        /// Local file row to numerical row. Empty for identity order
        /// and for remote file ownership, where route handles all rows.
        std::vector<index> fileToFV;
        bool HasFileLayout() const { return mesh || patches; }

        static BoundaryOutputGeometry FromActiveFaces(const PreparedDomainGeometry &,
                                                      const std::vector<BoundaryOutputRow> &,
                                                      std::vector<std::pair<int, std::string>>);

        /// Redistribute a complete payload from parent-face ownership to file ownership.
        /// A writer on a duplicate communicator reuses the discovered peer row ordering.
        Runtime::Array<real> InFileOrder(Runtime::Array<real>, std::shared_ptr<Runtime::CommunicationContext>) const;
    };
}
