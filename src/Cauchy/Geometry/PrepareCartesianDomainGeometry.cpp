#include "Cauchy/Geometry/PrepareCartesianDomainGeometry.hpp"
#include "Geom/Cartesian/PreparedCartesianWall.hpp"
#include "Geom/Cartesian/PreparedWallSizing.hpp"
#include "Geom/IO/BoundaryCGNS.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace DNDS::Cauchy
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        // One max reduction for all optional setup diagnostics. Each field
        // is a rank maximum, so timings need not sum to the rank-zero wall.
        void ReportSetup(const std::shared_ptr<Runtime::CommunicationContext> &context,
                         const Geom::Cartesian::SizeUpdateCounters &size,
                         const Geom::DyadicTree::TreeQueryCounters &mesh, uint64_t solidBoxes,
                         double initialize, double assembly, double space, double solid)
        {
            const auto &balance = size.balance.queries;
            const std::array<const char *, 18> names{
                "sizing_s", "repartition_s", "balance_other_s", "contacts_s", "assembly_s", "cell_space_s", "solid_s",
                "size_boxes", "solid_boxes", "peak_leaves", "probes", "remote_probes", "served_probes", "peak_pending",
                "peak_received", "contact_sent_bytes", "migration_sent_bytes", "assembly_probes"};
            std::array<double, names.size()> maxima{
                initialize - size.balanceSeconds - size.repartitionSeconds, size.repartitionSeconds,
                size.balanceSeconds - balance.contactSeconds, balance.contactSeconds + mesh.contactSeconds,
                assembly - mesh.contactSeconds, space, solid,
                double(size.localWorldBoxes), double(solidBoxes), double(size.peakLocalLeaves),
                double(balance.probes + mesh.probes), double(balance.remoteProbes + mesh.remoteProbes),
                double(balance.servedQueries + mesh.servedQueries), double(std::max(balance.peakPending, mesh.peakPending)),
                double(std::max(balance.peakReceived, mesh.peakReceived)), double(balance.exchange.sentBytes + mesh.exchange.sentBytes),
                double(size.migration.sentBytes), double(mesh.probes)};
            MPI::AllreduceInPlace<MPI::Reduction::Max>(maxima, context->Communicator());
            context->LocalStage([&]
                                {
                if (MPIInfo(context->Communicator()).rank) return;
                nlohmann::ordered_json record;
                for (size_t i = 0; i < names.size(); ++i)
                    record[names[i]] = maxima[i];
                std::fprintf(stderr, "CartesianSetupMax %s\n", record.dump().c_str()); });
        }

        template <int dim>
        PreparedDomainGeometry Prepare(const CartesianMeshSettings &settings,
                                       const std::shared_ptr<Runtime::CommunicationContext> &context,
                                       Diagnostics::SetupProgress progress, bool profile)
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
            C::SizeUpdateCounters sizing;
            Geom::DyadicTree::TreeQueryCounters queries;
            Geom::DyadicTree::LeafFaceContacts<dim> contacts;
            const auto start = Clock::now();
            auto tree = C::InitializeTree<dim>(context, unsigned(settings.height),
                                               settings.ordering == "morton" ? Geom::DyadicTree::SfcOrdering::Morton : Geom::DyadicTree::SfcOrdering::Hilbert,
                                               root, field, 1, adaptation, &sizing, sizingPreparation, nullptr, periodic, &contacts);
            const auto initialized = Clock::now();
            auto mesh = C::CartesianTreeMesh<dim>::Build(std::move(tree), root, &queries, zones, periodic, &contacts);
            contacts = {};
            const auto assembled = Clock::now();
            auto space = C::CartesianCellSpace<dim>::Build(std::move(mesh));
            const auto numbered = Clock::now();
            if (wall)
            {
                auto wallStage = progress.Stage("mesh/tree-wall");
                std::vector<C::WallBodyZones> wallZones;
                context->LocalStage([&]
                                    {
                    for (const auto &input : settings.wall.bodies)
                        wallZones.push_back({input.id, input.zone, {}}); });
                Geom::BoundaryQuerySettings boundaryQueries;
                boundaryQueries.maximumRequestsPerRound = size_t(settings.wall.maximumRequestsPerRound);
                auto boundary = Geom::PreparedBoundaryQueries::Prepare(*wall, context, boundaryQueries);
                auto prepared = C::PreparedCartesianWall<dim>::Prepare(space, std::move(boundary), std::move(wallZones),
                                                                       guards.requiredFluidProbes, {size_t(settings.wall.maximumFacetsPerRound), 1});
                context->LocalStage([&]
                                    {
                    auto imported = prepared.Certificates();
                    bodies.insert(bodies.end(), std::make_move_iterator(imported.begin()), std::make_move_iterator(imported.end())); });
            }
            const uint64_t solidBoxes = bodies.empty() ? 0 : uint64_t(space.Cells().NumOwned());
            const auto maskStart = Clock::now();
            auto solid = C::CartesianSolidMask<dim>::Prepare(space, std::move(bodies), guards);
            if (profile)
                ReportSetup(context, sizing, queries, solidBoxes,
                            std::chrono::duration<double>(initialized - start).count(),
                            std::chrono::duration<double>(assembled - initialized).count(),
                            std::chrono::duration<double>(numbered - assembled).count(),
                            std::chrono::duration<double>(Clock::now() - maskStart).count());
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
        const bool profile = std::getenv("DNDS_CAUCHY_PROFILE_CARTESIAN_SETUP") != nullptr;
        Geom::Setup::AgreeControl(communication, std::array<uint64_t, 2>{uint64_t(dimension), profile});
        Geom::Setup::AgreeControl(communication, controls);
        return dimension == 2 ? Prepare<2>(settings, communication, progress, profile) : Prepare<3>(settings, communication, progress, profile);
    }
}
