#include "Cauchy/IO/BoundaryOutputPlan.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        template <int dim>
        BoundaryOutputGeometry CartesianPatches(const CartesianDomainSource<dim> &source,
                                                const std::vector<BoundaryOutputRow> &sourceRows,
                                                std::vector<std::pair<int, std::string>> names)
        {
            const auto &mesh = source.space.Mesh();
            const auto context = mesh.Topology().Context();
            const auto counts = Geom::Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{sourceRows.size()});
            const MPIInfo mpi(context->Communicator());
            constexpr index corners = 1 << (dim - 1);
            BoundaryOutputGeometry result;
            auto patches = std::make_shared<Geom::NativeMeshOutput>();
            auto zones = std::make_shared<std::vector<int>>();
            context->LocalStage([&]
                                {
                index offset = 0, total = 0;
                for (int rank = 0; rank < mpi.size; ++rank)
                {
                    if (rank < mpi.rank) offset = CheckedSize::Add(offset, index(counts[size_t(rank)][0]));
                    total = CheckedSize::Add(total, index(counts[size_t(rank)][0]));
                }
                const index rows = index(sourceRows.size()), points = CheckedSize::Multiply(rows, corners);
                patches->cellOffset = offset;
                patches->nodeOffset = CheckedSize::Multiply(offset, corners);
                patches->globalCells = total;
                patches->globalNodes = patches->globalConnectivity = CheckedSize::Multiply(total, corners);
                patches->coordinates = R::Array<real>(R::RowLayout::Dense(points, 3));
                patches->pointSourceRows.resize(size_t(points));
                patches->connectivity.resize(size_t(points));
                patches->offsets.resize(size_t(rows + 1));
                patches->types.assign(size_t(rows), dim == 2 ? 3 : 9);
                result.rows = R::Array<BoundaryOutputRow>(R::RowLayout::Dense(rows, 1));
                result.normals = R::Array<real>(R::RowLayout::Dense(rows, 3));
                zones->resize(size_t(rows));
                const auto meshRead = mesh.AcquireRead();
                const auto view = meshRead.HostView();
                const auto solidRead = source.solid.AcquireRead();
                const auto solid = solidRead.HostView();
                auto coordinates = patches->coordinates.Write();
                auto rowWrite = result.rows.Write();
                auto normalWrite = result.normals.Write();
                constexpr unsigned order[]{0, 1, 3, 2};
                for (index row = 0; row < rows; ++row)
                {
                    auto selected = sourceRows[size_t(row)];
                    DNDS_check_throw_info(selected.cell >= 0 && selected.cell < view.ownedCells && solid.IsActive(selected.cell) &&
                        selected.face >= 0 && selected.face < view.localFaces, "Cartesian output requires an owned active physical boundary parent");
                    const auto parents = view.FaceCells(selected.face);
                    const unsigned parent = parents[0] == selected.cell ? 0u : 1u;
                    DNDS_check_throw_info(parents[parent] == selected.cell &&
                        (parents[1 - parent] == UnInitIndex || !solid.IsActive(parents[1 - parent])),
                        "Cartesian output row is not a physical boundary");
                    std::array<Eigen::Vector3d, corners> physical;
                    for (index corner = 0; corner < corners; ++corner)
                    {
                        Geom::Cartesian::Point<dim - 1> reference{};
                        for (int a = 0; a < dim - 1; ++a) reference[size_t(a)] = ((order[corner] >> a) & 1u) ? 1 : -1;
                        const auto world = view.FacePointInParent(selected.face, parent, reference);
                        physical[size_t(corner)].setZero();
                        for (int a = 0; a < dim; ++a) physical[size_t(corner)][a] = world[size_t(a)];
                    }
                    if constexpr (dim == 3)
                    {
                        const Eigen::Vector3d cross = (physical[1] - physical[0]).cross(physical[3] - physical[0]);
                        real sign = 0;
                        for (int a = 0; a < 3; ++a) sign += cross[a] * selected.normal[a];
                        if (sign < 0) std::swap(physical[1], physical[3]);
                    }
                    // Cartesian patches are planar even at a split or periodic
                    // wall: the active outward normal is exact at every point.
                    selected.centerNormal = true;
                    rowWrite.View()(row, 0) = selected;
                    (*zones)[size_t(row)] = selected.zone;
                    for (int a = 0; a < 3; ++a) normalWrite.View()(row, a) = selected.normal[a] * selected.area;
                    for (index corner = 0; corner < corners; ++corner)
                    {
                        const index point = row * corners + corner;
                        for (int a = 0; a < 3; ++a) coordinates.View()(point, a) = physical[size_t(corner)][a];
                        patches->pointSourceRows[size_t(point)] = point;
                        patches->connectivity[size_t(point)] = patches->nodeOffset + point;
                    }
                    patches->offsets[size_t(row)] = patches->nodeOffset + row * corners;
                }
                patches->offsets.back() = patches->nodeOffset + points; });
            result.zones = std::move(zones);
            result.names = std::make_shared<const std::vector<std::pair<int, std::string>>>(std::move(names));
            result.patches = std::move(patches);
            return result;
        }
    }

    BoundaryOutputGeometry BoundaryOutputGeometry::FromCartesian(const PreparedDomainGeometry &geometry,
                                                                 const std::vector<BoundaryOutputRow> &rows,
                                                                 std::vector<std::pair<int, std::string>> names)
    {
        return geometry.VisitSource([&](const auto &source) -> BoundaryOutputGeometry
                                    {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
            {
                DNDS_check_throw_info(false, "Cartesian boundary output requires Cartesian geometry");
                return {};
            }
            else return CartesianPatches(source, rows, std::move(names)); });
    }
    R::Array<real> BoundaryOutputGeometry::InFileOrder(R::Array<real> source, std::shared_ptr<R::CommunicationContext> io) const
    {
        if (!route)
            return source;
        const MPIInfo mpi(io->Communicator());
        std::optional<R::RowTransferPlan> writerRoute;
        if (route->Context() != io)
        {
            int relation = MPI_UNEQUAL;
            MPI_Comm_compare(route->Communicator(), mpi.comm, &relation);
            DNDS_check_throw_info(relation == MPI_IDENT || relation == MPI_CONGRUENT, "boundary output requires the mesh rank order");
            writerRoute.emplace(R::RowTransferPlan::Known(io, route->SourceRows(), route->DestinationRows(), route->SendRows(), route->ReceiveRows()));
        }
        const auto &active = writerRoute ? *writerRoute : *route;
        R::Array<real> destination;
        MPI::LocalStage(mpi, [&]
                        { destination = R::Array<real>(R::RowLayout::Dense(route->DestinationRows(), source.Layout().Width())); });
        R::PayloadPlan payload(active, source.Layout(), destination.Layout(), R::ElementSchema::For<real>());
        R::TransferOptions options;
        options.mode = R::TransferMode::Transient;
        options.context = io;
        payload.Bind(source, destination, R::TransferTransport::Direct, options).Begin().Wait();
        return destination;
    }
}
