#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/ConnectedPressureGauge.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"

namespace DNDS::Cauchy
{
    void Simulation::QueueRedistribution(std::vector<Geom::ReorderInput> domains, index afterIteration, int ghostLayers)
    {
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
        std::vector<std::unique_ptr<Geom::MeshTransitionHandle>> handles(count);
        std::vector<std::unique_ptr<Geom::PreparedMeshTransition>> meshes(count);
        std::vector<std::unique_ptr<CFV::DerivedDataTransfer>> transfers(count);
        std::vector<std::unique_ptr<Domain>> candidates(count);
        std::vector<BoundaryMigrationCache> packets(count);
        std::vector<std::optional<NonlinearSession>> replacements(count);
        std::vector<std::vector<CFV::DerivedTransferRecord>> records(count);
        std::vector<std::optional<FiniteVolume>> discrete(count);
        std::vector<std::optional<Physics::Chemistry::ChemicalWorkerPool>> workers(count);
        for (size_t i = 0; i < count; ++i)
            _placement.ControlContext()->LocalStage([&]
                                                    {
            if (const auto &domain = _domains[i])
            {
                domain->DrainEvaluationDependency();
                handles[i] = std::make_unique<Geom::MeshTransitionHandle>(domain->Discretization().Metrics().MeshOwner());
                meshes[i] = std::make_unique<Geom::PreparedMeshTransition>(Geom::PreparedMeshTransition::Prepare(
                    *handles[i], _pendingRedistribution->domains[i], std::vector<Geom::CompanionEntry>{},
                    std::function<void(const char *)>{}, _pendingRedistribution->ghostLayers));
                transfers[i] = std::make_unique<CFV::DerivedDataTransfer>(*meshes[i]);
                candidates[i] = domain->PrepareRedistribution(*transfers[i], packets[i]);
                discrete[i] = candidates[i]->Discretization();
                workers[i] = candidates[i]->ChemicalWorkers();
                if (sessions[i])
                    replacements[i] = candidates[i]->PrepareGroupSolve();
            } });
        std::unique_ptr<InterfaceCoupling> interfaces;
        if (_interfaces)
        {
            interfaces = std::make_unique<InterfaceCoupling>(_config, _placement.ControlContext(), discrete, workers);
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
            if (meshes[i])
                meshes[i]->Publish();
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
