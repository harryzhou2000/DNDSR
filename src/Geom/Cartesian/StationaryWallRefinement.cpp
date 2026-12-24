#include "StationaryWallRefinement.hpp"
#include "StationaryWallSupport.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        template <int dim>
        CartesianSolidMask<dim> RefineCertificates(const CartesianCellSpace<dim> &before,
                                                   const CartesianCellSpace<dim> &after,
                                                   const CartesianSolidMask<dim> &certified,
                                                   const StationaryWallSupport &support,
                                                   const SolidGuardSettings &guards)
        {
            const auto &oldTree = before.Mesh().Topology();
            const auto &tree = after.Mesh().Topology();
            const auto &context = tree.Context();
            const auto &root = after.Mesh().Root();
            const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
            const auto oldRecords = certified.AcquireRead();
            std::vector<SolidCellRecord> records;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(oldTree.Directory().Cuts() == tree.Directory().Cuts(),
                                      "wall certificate refinement changed ownership");
                struct ChildContact
                {
                    index row;
                    real parentSide;
                };
                std::vector<ChildContact> contacts;
                records.resize(size_t(tree.OwnedCount()));
                index childRow = 0;
                const auto old = oldRecords.HostView();
                for (index parentRow = 0; parentRow < oldTree.OwnedCount(); ++parentRow)
                {
                    const auto parent = oldTree.OwnedNode(parentRow);
                    const auto side = oldTree.Topology().Side(parent);
                    const auto inherited = old.Record(parentRow);
                    const auto first = childRow;
                    for (; childRow < tree.OwnedCount(); ++childRow)
                    {
                        const auto child = tree.OwnedNode(childRow);
                        bool covered = child.level >= parent.level;
                        for (int axis = 0; axis < dim; ++axis)
                            covered = covered && child.anchor[axis] >= parent.anchor[axis] &&
                                      child.anchor[axis] < parent.anchor[axis] + side;
                        if (!covered) break;
                        records[size_t(childRow)] = inherited;
                        if (inherited.kind == SolidCellKind::ForcingBand && child != parent)
                            contacts.push_back({childRow, std::ldexp(root.side, -int(parent.level))});
                    }
                    DNDS_check_throw_info(childRow > first, "wall refinement lost an owned parent certificate");
                }
                DNDS_check_throw_info(childRow == tree.OwnedCount(), "refined leaf lacks an owned source certificate");
                OMP::ForSetupRows(0, index(contacts.size()), [&](index i)
                                  {
                    const auto &entry = contacts[size_t(i)];
                    const auto key = tree.OwnedNode(entry.row);
                    auto &record = records[size_t(entry.row)];
                    const auto relation = support.CertifyRefinedBox(geometry.CellBounds(key),
                                                                    geometry.ExactSample(key, 1u << dim), entry.parentSide);
                    if (relation == RegionBoxRelation::Outside) record = {};
                    else if (relation == RegionBoxRelation::Inside) record.kind = SolidCellKind::Hole; }); });
            return CartesianSolidMask<dim>::PrepareCertified(after, records, guards);
        }
    }

    template <int dim>
    void RefineStationaryWall(StaticMesh<dim> &mesh, const CartesianInput::CartesianMeshSettings &settings,
                              Diagnostics::SetupProgress progress)
    {
        const auto &refine = settings.wallRefinement;
        if (refine.maximumLevel < 0)
            return;
        auto stage = progress.Stage("mesh/IBM-wall-refinement");
        const auto context = mesh.space.Mesh().Topology().Context();
        const MPIInfo mpi(context->Communicator());
        context->LocalStage([&]
                            {
            const auto &tree = mesh.space.Mesh().Topology();
            DNDS_check_throw_info(mesh.wall && settings.wall.bodies.size() == 1 &&
                                      unsigned(refine.maximumLevel) <= tree.Topology().Height(),
                                  "stationary IBM wall refinement needs one imported body and a level within the actual tree lattice"); });
        const auto &body = settings.wall.bodies.front();
        SolidGuardSettings guards;
        guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
        guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
        context->LocalStage([&]
                            {
            for (const auto &point : settings.requiredFluidProbes)
                guards.requiredFluidProbes.emplace_back(point[0], point[1], point[2]); });
        for (int pass = 0;; ++pass)
        {
            const auto support = StationaryWallSupport::Prepare(mesh.space, mesh.solid, *mesh.wall, body.id, body.zone,
                                                                size_t(settings.wall.maximumFacetsPerRound), StationaryWallSupport::Purpose::FaceRefinement);
            const auto numerical = CartesianSolidMask<dim>::PrepareImmersed(mesh.space, support.Centers(), guards);
            const auto scan = support.MarkFacesForRefinement(mesh.space, numerical, unsigned(refine.maximumLevel),
                                                             refine.fluxOrder, refine.reconstructionOrder,
                                                             settings.wall.requireInteriorFaceVisibility);
            const auto &tree = mesh.space.Mesh().Topology();
            std::array<index, 4> counts{tree.OwnedCount(), scan.failedFaces, scan.atMaximumLevel,
                                        index(std::count(scan.owned.begin(), scan.owned.end(), uint8_t(1)))};
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(counts, context->Communicator());
            if (!mpi.rank)
                log() << "IBM wall refinement pass " << pass << ": leaves=" << counts[0] << " failed-face checks=" << counts[1]
                      << " at maximum level=" << counts[2] << " marked leaves=" << counts[3] << std::endl;
            if (counts[1] == 0)
                return;
            context->LocalStage([&]
                                { DNDS_check_throw_info(counts[2] == 0 && counts[3] > 0 && pass < refine.maximumPasses,
                                                        "stationary IBM face checks still fail at the allowed refinement limit" +
                                                            (scan.firstFailure.empty() ? std::string{} : ": " + scan.firstFailure)); });
            auto balanced = tree.RefineOwned(scan.owned).Balance(StaticBalance(settings), tree.Topology().Height());
            auto next = CartesianCellSpace<dim>::Build(mesh.space.Mesh().Rebuilt(std::move(balanced)));
            guards.generation = mesh.solid.Generation() + 1;
            mesh.solid = RefineCertificates(mesh.space, next, mesh.solid, support, guards);
            mesh.space = std::move(next);
        }
    }

    template void RefineStationaryWall(StaticMesh<2> &, const CartesianInput::CartesianMeshSettings &, Diagnostics::SetupProgress);
    template void RefineStationaryWall(StaticMesh<3> &, const CartesianInput::CartesianMeshSettings &, Diagnostics::SetupProgress);
}
