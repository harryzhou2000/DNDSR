#include "Cauchy/Geometry/PrepareCartesianDomainGeometry.hpp"
#include "Geom/Cartesian/PreparedCartesianWall.hpp"
#include "Geom/Cartesian/PreparedWallSizing.hpp"
#include "Geom/IO/BoundaryCGNS.hpp"
#include "Geom/Setup/RecordBatch.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        template <int dim>
        PreparedDomainGeometry Prepare(const CartesianMeshSettings &settings,
                                       const std::shared_ptr<Runtime::CommunicationContext> &context,
                                       Diagnostics::SetupProgress progress)
        {
            namespace C = Geom::Cartesian;
            C::CartesianRoot<dim> root;
            C::SizeField<dim> field;
            C::SizeUpdateSettings adaptation;
            C::PeriodicAxes<dim> periodic;
            std::array<int32_t, 2 * dim> zones;
            C::SolidGuardSettings guards;
            std::vector<C::SolidBodyCertificate> bodies;
            context->LocalStage([&]
                                {
                root.side = settings.side;
                for (int axis = 0; axis < dim; ++axis)
                {
                    root.origin[axis] = settings.origin[axis];
                    periodic.enabled[axis] = settings.periodicAxes[axis];
                    for (int row = 0; row < dim; ++row)
                        root.axes[row][axis] = settings.axes[row][axis];
                }
                for (int side = 0; side < 2 * dim; ++side)
                    zones[side] = periodic.enabled[side / 2] ? 0 : settings.boundaryZones[side];
                std::vector<C::SizeField<dim>> providers{Geom::Sizing::ConstantSize<dim>(settings.baseSize)};
                for (const auto &input : settings.sizeRegions)
                    providers.push_back(Geom::Sizing::RegionSize<dim>(input.region.Build(dim), input.size, settings.baseSize));
                field = Geom::Sizing::MinimumSizeField<dim>(std::move(providers), 1);
                adaptation.minimumSide = settings.minimumSide > 0 ? settings.minimumSide : std::ldexp(settings.side, -settings.maximumLevel);
                adaptation.maximumLevel = unsigned(settings.maximumLevel);
                // Permit finite level-wise propagation of balancing repairs;
                // zero is an intentional no-repair budget in the tree API.
                adaptation.balanceRoundLimit = unsigned(settings.maximumLevel) + 1;
                adaptation.balanceMode = settings.balance == "face" ? Geom::DyadicTree::BalanceMode::Face :
                    settings.balance == "faceEdge" ? Geom::DyadicTree::BalanceMode::FaceEdge : Geom::DyadicTree::BalanceMode::Full;
                guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
                guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
                for (const auto &point : settings.requiredFluidProbes)
                    guards.requiredFluidProbes.emplace_back(point[0], point[1], point[2]);
                for (const auto &input : settings.solids)
                    bodies.push_back(C::SolidBodyCertificate::Analytic(input.id, input.zone, input.region.Build(dim))); });

            std::optional<Geom::BoundaryGeometry> wall;
            C::SizePreparation<dim> sizingPreparation;
            if (!settings.wall.file.empty())
            {
                auto stage = progress.Stage("mesh/read-boundary");
                Geom::BoundaryCGNSOptions options;
                std::vector<C::WallSizeRule> sizing;
                context->LocalStage([&]
                                    {
                    options.physicalDimension = dim;
                    options.readerRank = settings.wall.readerRank;
                    for (const auto &input : settings.wall.bodies)
                    {
                        Geom::BoundaryWallSelection selection{input.id, input.name, {}};
                        for (const auto &patch : input.patches)
                            selection.patches.push_back({patch.id, patch.nameOrPath});
                        options.walls.push_back(std::move(selection));
                        if (input.size > 0)
                            sizing.push_back({input.id, input.size, input.band});
                    } });
                wall.emplace(Geom::ReadBoundaryCGNS(MPIInfo(context->Communicator()), settings.wall.file, options, context));
                if (!sizing.empty())
                    sizingPreparation = C::PreparedWallSizing<dim>::Prepare(
                                            *wall, context, std::move(sizing), {size_t(settings.wall.maximumFacetsPerRound), 1})
                                            .Preparation();
            }
            auto stage = progress.Stage("mesh/tree-initialize");
            auto tree = C::InitializeTree<dim>(context, unsigned(settings.height),
                                               settings.ordering == "morton" ? Geom::DyadicTree::SfcOrdering::Morton : Geom::DyadicTree::SfcOrdering::Hilbert,
                                               root, field, 1, adaptation, nullptr, sizingPreparation, nullptr, periodic);
            auto mesh = C::CartesianTreeMesh<dim>::Build(std::move(tree), root, nullptr, zones, periodic);
            auto space = C::CartesianCellSpace<dim>::Build(std::move(mesh));
            if (wall)
            {
                auto wallStage = progress.Stage("mesh/tree-wall");
                std::vector<C::WallBodyZones> wallZones;
                context->LocalStage([&]
                                    {
                    for (const auto &input : settings.wall.bodies)
                        wallZones.push_back({input.id, input.zone, {}}); });
                Geom::BoundaryQuerySettings queries;
                queries.maximumRequestsPerRound = size_t(settings.wall.maximumRequestsPerRound);
                auto boundary = Geom::PreparedBoundaryQueries::Prepare(*wall, context, queries);
                auto prepared = C::PreparedCartesianWall<dim>::Prepare(space, std::move(boundary), std::move(wallZones),
                                                                       guards.requiredFluidProbes, {size_t(settings.wall.maximumFacetsPerRound), 1});
                context->LocalStage([&]
                                    {
                    auto imported = prepared.Certificates();
                    bodies.insert(bodies.end(), std::make_move_iterator(imported.begin()), std::make_move_iterator(imported.end())); });
            }
            auto solid = C::CartesianSolidMask<dim>::Prepare(space, std::move(bodies), guards);
            std::optional<PreparedDomainGeometry> result;
            context->LocalStage([&]
                                { result.emplace(std::move(space), std::move(solid)); });
            return std::move(*result);
        }
    }

    PreparedDomainGeometry PrepareCartesianDomainGeometry(int dimension, const CartesianMeshSettings &settings,
                                                          std::shared_ptr<Runtime::CommunicationContext> communication, Diagnostics::SetupProgress progress)
    {
        DNDS_check_throw_info(communication, "Cartesian domain ingress requires an explicit communication context");
        std::string controls;
        communication->LocalStage([&]
                                  {
            settings.Validate(dimension);
            DNDS_check_throw_info(settings.wall.readerRank < MPIInfo(communication->Communicator()).size, "bare-BC reader rank outside domain");
            controls = nlohmann::ordered_json(settings).dump(); });
        Geom::Setup::AgreeControl(communication, std::array<uint64_t, 1>{uint64_t(dimension)});
        Geom::Setup::AgreeControl(communication, controls);
        return dimension == 2 ? Prepare<2>(settings, communication, progress) : Prepare<3>(settings, communication, progress);
    }
}
