#include "Cauchy/Discretization/FiniteVolumePreparation.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/DomainInitialization.hpp"
#include "Cauchy/Core/ConnectedPressureGauge.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"

namespace DNDS::Cauchy
{
    void Simulation::QueueRedistribution(std::vector<Geom::ReorderInput> domains, index afterIteration, int ghostLayers)
    {
        std::vector<DomainRedistributionInput> selected;
        selected.reserve(domains.size());
        for (auto &domain : domains)
            selected.emplace_back(std::move(domain));
        QueueRedistribution(GeometryRedistributionRequest(std::move(selected)), afterIteration, ghostLayers);
    }
    void Simulation::QueueRedistribution(GeometryRedistributionRequest request, index afterIteration, int ghostLayers)
    {
        auto candidate = PrepareRedistribution(request, afterIteration, ghostLayers);
        _pendingRedistribution.emplace(std::move(candidate));
    }

    Simulation::PendingRedistribution Simulation::PrepareRedistribution(
        const GeometryRedistributionRequest &request, index afterIteration, int ghostLayers) const
    {
        DNDS_check_throw_info(!_config.Domains().front().settings.immersedWall.enabled, "immersed ownership changes only through the accepted tree update");
        DNDS_check_throw_info(!_config.TreeOverset(), "change treeOverset ownership through accepted-boundary reassembly");
        DNDS_check_throw_info(!_config.RankLocalLinear(), "rankLocal ownership is fixed after setup");
        const auto control = _placement.ControlContext();
        std::vector<std::optional<PreparedGeometryRedistribution::Request>> requests;
        control->LocalStage([&]
                            {
            DNDS_check_throw_info(!_pendingRedistribution && request.domains.size() == _domains.size() && afterIteration >= 0 && ghostLayers > 0,
                                  "invalid or overlapping simulation redistribution request");
            DNDS_check_throw_info(_config.Time().steady || _config.Time().method != "ssprk3",
                                  "queued redistribution requires a steady or implicit nonlinear iteration boundary");
            requests.resize(_domains.size());
            for (auto i : _placement.LocalDomains())
            {
                const auto &fv = _domains[i]->Discretization();
                requests[i].emplace(PreparedGeometryRedistribution::Request{
                    fv.PreparedGeometry(), request.domains[i], ghostLayers, fv.Metrics().Communication()});
            } });
        index schedule[]{afterIteration, -afterIteration, ghostLayers, -index(ghostLayers)};
        MPI_Allreduce(MPI_IN_PLACE, schedule, 4, MPI_INT64_T, MPI_MAX, _placement.Control());
        DNDS_check_throw_info(schedule[0] == -schedule[1] && schedule[2] == -schedule[3],
                              "redistribution iteration or ghost-layer schedule differs between ranks");
        // Run Geom's actual collective checks, including member-local maps,
        // leaf cut positions and matching schedules, before any trial claim.
        // Only immutable geometry and routes are retained. Solution values
        // are sampled at the requested nonlinear publication boundary.
        return {PreparedGeometryRedistribution::PrepareBatch(control, requests), afterIteration};
    }

    void Simulation::ApplyPendingRedistribution(std::vector<std::optional<NonlinearSession>> &sessions)
    {
        DNDS_check_throw_info(_pendingRedistribution, "missing redistribution request");
        auto geometry = std::move(_pendingRedistribution->geometry);
        _pendingRedistribution.reset();
        const size_t count = _domains.size();
        const auto control = _placement.ControlContext();
        std::vector<index> members;
        std::vector<OptionalRef<CFV::DerivedDataTransfer>> transfers;
        std::vector<std::unique_ptr<Domain>> candidates;
        std::vector<std::optional<NonlinearSession>> replacements;
        std::vector<std::vector<CFV::DerivedTransferRecord>> records;
        std::vector<std::optional<FiniteVolumePreparation::Redistribution>> spatial;
        std::vector<std::optional<Physics::Chemistry::ChemicalWorkerPool>> workers;
        control->LocalStage([&]
                            {
            DNDS_check_throw_info(sessions.size() == count, "inconsistent nonlinear migration slots");
            members = _placement.LocalDomains();
            transfers.resize(count);
            candidates.resize(count);
            replacements.resize(count);
            records.resize(count);
            spatial.resize(count);
            workers.resize(count);
            for (auto i : members)
                _domains[i]->DrainEvaluationDependency();
            _rank->Engine().Synchronize();
            for (auto i : members)
            {
                transfers[i].Emplace(geometry->Transfer(i));
                const auto &domain = *_domains[i];
                const auto &fv = domain.Discretization();
                spatial[i].emplace(FiniteVolumePreparation::Redistribution{
                    fv, *transfers[i], fv.Settings().execution.redistributionSetup, domain._execution.ComputeStream().Context(), {}});
            } });
        auto discrete = FiniteVolumePreparation::Redistribute(*control, _rank, std::move(spatial));
        control->LocalStage([&]
                            {
            for (auto i : members)
            {
                candidates[i].reset(new Domain(Domain::MigrationTag{}, *_domains[i], *discrete[i], {}));
                workers[i] = candidates[i]->ChemicalWorkers();
            } }, "detached domain construction failed on another rank");
        std::unique_ptr<InterfaceCoupling> interfaces;
        if (_interfaces)
            interfaces = std::make_unique<InterfaceCoupling>(_config, control, discrete, workers, std::vector<VolumeConnection>{}, 0, _rank);
        DomainInitialization::Migrate(control, *_rank, _domains, candidates, transfers,
                                      _interfaces ? OptionalRef<const InterfaceCoupling>(*_interfaces) : nullptr,
                                      interfaces ? OptionalRef(*interfaces) : nullptr);
        Geom::Setup::PrepareGroups(control, members, [&](index i)
                                   {
            if (sessions[i])
                replacements[i] = candidates[i]->PrepareGroupSolve(); }, "solver rebinding failed on another group");

        auto pressureGauge = _pressureGauge ? _pressureGauge->Rebound(candidates) : nullptr;
        auto reductions = _controlReductions;
        control->LocalStage([&]
                            {
            for (auto i : members)
            {
                DNDS_check_throw_info(bool(sessions[i]) == bool(replacements[i]), "lost a nonlinear session during migration");
                if (sessions[i])
                    sessions[i]->PrepareRebind(*replacements[i]);
                records[i] = transfers[i]->Records();
            }
            // As at construction, a singleton domain can borrow its own
            // reductions only if it covers the complete control membership.
            if (count == 1 && _placement.Group(0).ranks.size() == size_t(_placement.Size()))
                reductions = candidates[0]->Discretization().Reductions(); },
                            "nonlinear migration admission failed on another rank");
        // Admission has populated only detached controller records. Commit
        // retains each live session object, its monitors and its cursor.
        geometry->Publish();
        for (auto i : members)
            if (replacements[i])
                sessions[i]->PublishRebind(std::move(*replacements[i]));
        _domains.swap(candidates);
        _interfaces.swap(interfaces);
        _pressureGauge.swap(pressureGauge);
        _controlReductions = std::move(reductions);
        _redistributionRecords.swap(records);
    }
}
