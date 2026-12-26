#include "Geom/Setup/PreparationBatch.hpp"
#include "Cauchy/Core/Simulation.hpp"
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
        DNDS_check_throw_info(!_config.Domains().front().settings.immersedWall.enabled, "immersed ownership changes only through the accepted tree update");
        auto &domains = request.domains;
        DNDS_check_throw_info(!_config.TreeOverset(), "change treeOverset ownership through accepted-boundary reassembly");
        DNDS_check_throw_info(!_config.RankLocalLinear(), "rankLocal ownership is fixed after setup");
        _placement.ControlContext()->LocalStage([&]
                                                {
            DNDS_check_throw_info(!_pendingRedistribution && domains.size() == _domains.size() && afterIteration >= 0 && ghostLayers > 0,
                                  "invalid or overlapping simulation redistribution request");
            DNDS_check_throw_info(_config.Time().steady || _config.Time().method != "ssprk3",
                                  "queued redistribution requires a steady or implicit nonlinear iteration boundary"); });
        index schedule[]{afterIteration, -afterIteration, ghostLayers, -index(ghostLayers)};
        MPI_Allreduce(MPI_IN_PLACE, schedule, 4, MPI_INT64_T, MPI_MAX, _placement.Control());
        DNDS_check_throw_info(schedule[0] == -schedule[1] && schedule[2] == -schedule[3],
                              "redistribution iteration or ghost-layer schedule differs between ranks");
        _pendingRedistribution.emplace(PendingRedistribution{std::move(domains), afterIteration, ghostLayers});
    }

    void Simulation::ApplyPendingRedistribution(std::vector<std::optional<NonlinearSession>> &sessions)
    {
        DNDS_check_throw_info(_pendingRedistribution, "missing redistribution request");
        const size_t count = _domains.size();
        std::vector<std::unique_ptr<PreparedGeometryRedistribution>> geometry(count);
        std::vector<CFV::DerivedDataTransfer *> transfers(count, nullptr);
        std::vector<std::unique_ptr<Domain>> candidates(count);
        std::vector<BoundaryMigrationCache> packets(count);
        std::vector<std::optional<NonlinearSession>> replacements(count);
        std::vector<std::vector<CFV::DerivedTransferRecord>> records(count);
        std::vector<std::optional<FiniteVolume>> discrete(count);
        std::vector<std::optional<Physics::Chemistry::ChemicalWorkerPool>> workers(count);
        const auto members = _placement.LocalDomains();
        const auto control = _placement.ControlContext();
        control->LocalStage([&]
                            {
            for (auto i : members)
            {
                _domains[i]->DrainEvaluationDependency();
                _domains[i]->_execution.Synchronize();
            } });
        // Geometry and solver candidates are separate collective providers.
        // A disjoint group can finish its geometry while another is busy.
        // No survivor sees a candidate until the entire phase is admitted.
        Geom::Setup::PrepareGroups(control, members, [&](index i)
                                   {
            const auto &fv = _domains[i]->Discretization();
            geometry[i] = PreparedGeometryRedistribution::Prepare(fv.PreparedGeometry(),
                _pendingRedistribution->domains[i], _pendingRedistribution->ghostLayers, fv.Metrics().Communication());
            transfers[i] = &geometry[i]->Transfer(); }, "geometry redistribution failed on another group");
        Geom::Setup::PrepareGroups(control, members, [&](index i)
                                   {
            const auto &domain = *_domains[i];
            const auto &fv = domain.Discretization();
            const auto context = domain._execution.ComputeStream().Context();
            auto spatial = fv.Redistribute(*transfers[i],fv.Settings().execution.redistributionSetup,context,{});
            candidates[i].reset(new Domain(Domain::MigrationTag{},domain,std::move(spatial),*transfers[i],packets[i],{}));
            discrete[i] = candidates[i]->Discretization();
            workers[i] = candidates[i]->ChemicalWorkers();
            if (sessions[i])
                replacements[i] = candidates[i]->PrepareGroupSolve(); }, "solver redistribution failed on another group");
        std::unique_ptr<InterfaceCoupling> interfaces;
        if (_interfaces)
        {
            interfaces = std::make_unique<InterfaceCoupling>(_config, _placement.ControlContext(), discrete, workers, std::vector<VolumeConnection>{}, 0, _rank);
            interfaces->TransferHistory(*_interfaces, [&](index i, const BoundaryInputs &input)
                                        { return discrete[i]->TransferBoundaryInputs(_domains[i]->Discretization(), input,
                                                                                     *transfers[i], packets[i], workers[i]); });
        }
        auto pressureGauge = _pressureGauge ? _pressureGauge->Rebound(candidates) : nullptr;
        _placement.ControlContext()->LocalStage([&]
                                                {
            for (size_t i = 0; i < count; ++i)
                if (replacements[i]) sessions[i]->ValidateRebind(*replacements[i]); });
        for (size_t i = 0; i < count; ++i)
            if (transfers[i])
                records[i] = transfers[i]->Records();
        // All numerical owners and interface packets exist before publication.
        // Mesh handles are detached transaction slots, so failures above leave
        // every live domain, session and frozen packet usable.
        for (size_t i = 0; i < count; ++i)
            if (geometry[i])
                geometry[i]->Publish();
        for (size_t i = 0; i < count; ++i)
            if (replacements[i])
                sessions[i]->RebindNumerics(std::move(*replacements[i]));
        _domains.swap(candidates);
        _interfaces.swap(interfaces);
        _pressureGauge.swap(pressureGauge);
        if (_domains.size() == 1 && _domains[0])
            _controlReductions = _domains[0]->Discretization().Reductions();
        _redistributionRecords.swap(records);
        _pendingRedistribution.reset();
    }
}
