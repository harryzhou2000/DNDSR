#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    struct HistoryBatch::Slot
    {
        Domain *domain = nullptr;
        const DomainSettings *settings = nullptr;
        const std::vector<int> *fluxes = nullptr;
        std::vector<int> fitted;
        std::vector<std::optional<index>> bodies;
        bool endpoint = false, analytic = false;
        explicit Slot(Domain *d = nullptr) : domain(d), endpoint(d != nullptr) {}
        Slot(Domain &d, const DomainSettings &s, const std::vector<int> &zones, const std::vector<int> *integrals)
            : domain(&d), settings(&s), fluxes(integrals)
        {
            const auto &wall = d.Discretization().PreparedGeometry().Immersed();
            for (int zone : zones)
                if ((!wall || !wall->HasZone(zone)) && s.boundaries.count(std::to_string(zone)))
                    fitted.push_back(zone);
            if (wall)
                for (const auto &body : wall->bodies)
                    if (std::find(zones.begin(), zones.end(), body.surface.Zone()) != zones.end())
                        bodies.emplace_back(body.surface.Body());
            endpoint = !d._stepClaim && (!fitted.empty() || (integrals && !integrals->empty() && d._execution.workspace->captureBoundaryFlux));
            const auto &eq = d._problem.equation;
            analytic = !eq.IsACM() && !eq.HasMixture() && !eq.HasRANS() && s.initialProfile.kind == "isentropicVortex";
        }
    };

    void HistoryBatch::Prepare(std::vector<Slot> &slots, const NumericalReductions &control, SpatialBatch &spatial)
    {
        // One member with a stale cache requires all owners of that slot to
        // refresh. Nonmembers leave both requests clear. The second flag
        // selects the warm-only restart path consistently across the group.
        std::vector<int> flags(2 * slots.size());
        control.LocalStage([&]
                           {
            for (size_t i = 0; i < slots.size(); ++i)
            {
                if (!slots[i].endpoint)
                    continue;
                auto &d = *slots[i].domain;
                d._execution.Synchronize();
                const auto &work = *d._execution.workspace;
                const bool reusable = d.EndpointTraceCurrent() &&
                    (!work.captureBoundaryFlux || (d._acceptedFlux && work.boundaryFacialFluxCurrent &&
                     d._acceptedFlux->epoch.trial == d._state.epoch.trial && d._acceptedFlux->evaluationTime == d._state.time));
                flags[2*i] = !reusable;
                flags[2*i+1] = !d._state.reconstruction->FinalizedCurrent();
            } });
        control.Reduce<R::Reduction::Max>(SpanView<int>{flags.data(), index(flags.size())});
        bool refresh = false;
        for (size_t i = 0; i < slots.size(); ++i)
            refresh |= flags[2 * i] != 0;
        if (!refresh)
            return;
        std::vector<R::SessionAccess::Lease> claims;
        std::vector<EndpointInput> requests;
        control.LocalStage([&]
                           {
            for (size_t i = 0; i < slots.size(); ++i)
            {
                if (!slots[i].domain || !flags[2*i])
                    continue;
                DNDS_check_throw_info(slots[i].endpoint, "inconsistent endpoint observation request");
                auto &d = *slots[i].domain;
                claims.push_back(d._trialSlot.Acquire());
                d._acceptedFlux.reset();
                auto &state = d._state;
                EquationDofOperations::Copy(d._execution.Engine(), d._execution.ComputeStream(), state.trial, state.accepted);
                d._execution.Synchronize();
                requests.push_back({{d.Discretization(), state.trial, *state.reconstruction, *d._execution.workspace, state.time},
                                    state.initial, !flags[2*i+1]});
            } });
        spatial.ObserveBoundaries(requests);
        for (size_t i = 0; i < slots.size(); ++i)
            if (slots[i].domain && flags[2 * i])
                slots[i].domain->PublishEndpointFlux();
    }

    void HistoryBatch::PrepareSingle(Domain &d)
    {
        std::vector<Slot> slots{Slot(&d)};
        SpatialBatch spatial(*d._execution.Context().Rank(), d.Discretization());
        Prepare(slots, d.Discretization().Reductions(), spatial);
    }

    void HistoryBatch::PrepareVisualization(Simulation &simulation)
    {
        std::vector<Slot> slots(simulation._domains.size());
        for (auto i : simulation._placement.LocalDomains())
        {
            auto &d = *simulation._domains[i];
            slots[i] = Slot(&d);
            slots[i].endpoint = !d._stepClaim && d._execution.workspace->captureBoundaryFlux;
        }
        Prepare(slots, simulation._controlReductions, *simulation._spatialBatch);
    }

    std::array<real, 14> HistoryBatch::Single(Domain &domain, const DomainSettings &settings, const std::vector<int> &forceZones)
    {
        std::vector<Slot> slots{Slot(domain, settings, forceZones, nullptr)};
        SpatialBatch spatial(*domain._execution.Context().Rank(), domain.Discretization());
        return Measure(slots, domain.Discretization().Reductions(), spatial, false).front().diagnostics;
    }

    std::vector<HistorySample> HistoryBatch::Accepted(Simulation &sim, const std::vector<int> &zones,
                                                      const std::vector<std::vector<int>> &fluxZones, bool record, bool bounds)
    {
        std::vector<Slot> slots(sim._domains.size());
        const std::vector<int> none;
        for (auto i : sim._placement.LocalDomains())
            slots[i] = Slot(*sim._domains[i], sim._config.Domains()[i].settings, record ? zones : none,
                            record ? &fluxZones.at(i) : nullptr);
        return Measure(slots, sim._controlReductions, *sim._spatialBatch, record && bounds);
    }

    std::vector<HistorySample> HistoryBatch::Measure(std::vector<Slot> &slots, const NumericalReductions &control,
                                                     SpatialBatch &spatial, bool bounds)
    {
        // Capture the residual before any flux-only refresh. It belongs to
        // the last spatial evaluation, even for an accepted explicit step.
        std::vector<HistorySample> rows(slots.size());
        control.LocalStage([&]
                           {
            for (size_t i = 0; i < slots.size(); ++i)
            {
                if (!slots[i].domain)
                    continue;
                const auto &slot = slots[i];
                slot.domain->SampleHistory(rows[i], bounds, slot.analytic ? slot.settings : nullptr);
            } });
        Prepare(slots, control, spatial);
        control.LocalStage([&]
                           {
            for (size_t i = 0; i < slots.size(); ++i)
            {
                if (!slots[i].domain)
                    continue;
                auto &d = *slots[i].domain;
                auto &row = rows[i];
                if (slots[i].fluxes)
                    row.fluxes = d.LocalBoundaryFluxes(*slots[i].fluxes);
                if (!slots[i].fitted.empty() && (!d._stepClaim || d._execution.workspace->boundaryMomentumCurrent))
                {
                    const auto force = d.Discretization().LocalBoundaryForce(*d._execution.workspace, slots[i].fitted, d._execution.ComputeStream());
                    for (int k = 0; k < 3; ++k)
                        row.diagnostics[5+k] = force[k];
                }
            } });
        Combine(rows, control, true);
        for (size_t i = 0; i < slots.size(); ++i)
        {
            if (!slots[i].domain)
                continue;
            auto &d = *slots[i].domain;
            auto &v = rows[i].diagnostics;
            v[4] = std::sqrt(v[4]);
            if (d._stepClaim && !rows[i].residualAvailable)
                v[5] = v[6] = v[7] = 0;
            if (d._problem.equation.IsACM())
            {
                v[10] = std::sqrt(v[10] / v[0]);
                v[11] /= v[0];
            }
            else if (slots[i].analytic)
            {
                const real volume = rows[i].volume;
                DNDS_check_throw_info(std::isfinite(volume) && volume > 0, "flow error requires positive global active volume");
                v[10] /= volume;
                v[11] = std::sqrt(v[11] / volume);
            }
            // Physical IBM loads already include the sole domain's integral.
            if (!slots[i].bodies.empty())
            {
                DNDS_check_throw_info(slots.size() == 1, "immersed loads require a single domain");
                for (const auto &loads : d.ObserveImmersed(slots[i].bodies))
                    for (int k = 0; k < 3; ++k)
                        v[5 + k] += loads.pressureForce[k] + loads.viscousForce[k];
            }
        }
        return rows;
    }

    void HistoryBatch::Combine(std::vector<HistorySample> &rows, const NumericalReductions &control, bool accepted)
    {
        // A progress interval may be forced by terminal status independently
        // in each domain. Resolve widths together before building compact
        // packets. A stale boundary cache on one member suppresses its whole
        // integral. A nonmember contributes neither an observation nor a veto.
        constexpr size_t width = 6;
        std::vector<index> shape(rows.size() * width, std::numeric_limits<index>::lowest());
        std::vector<std::vector<real>> flux(rows.size());
        for (size_t i = 0; i < rows.size(); ++i)
        {
            const auto &row = rows[i];
            if (!row.member)
                continue;
            flux[i] = PackBoundaryIntegrals(row.fluxes);
            auto *s = shape.data() + i * width;
            s[0] = index(row.bounds.size());
            s[1] = -s[0];
            s[2] = index(flux[i].size());
            s[3] = -s[2];
            s[4] = !row.residualAvailable;
            s[5] = row.positivity.first != 0 || row.positivity.second != 1;
        }
        control.Reduce<R::Reduction::Max>(SpanView<index>{shape.data(), index(shape.size())});
        bool positivity = false;
        std::vector<index> counts(rows.size());
        std::vector<size_t> sumOffset(rows.size()), maxOffset(rows.size());
        size_t nsum = 0, nmax = 0;
        constexpr size_t sumsPerDomain = 9, maximaPerDomain = 4;
        for (size_t i = 0; i < rows.size(); ++i)
        {
            auto *s = shape.data() + i * width;
            DNDS_check_throw_info(s[0] >= 0 && s[0] == -s[1] && !(s[0] % 2), "incompatible state history slots");
            if (s[3] == 0)
            {
                s[2] = 0;
                rows[i].fluxes.clear();
            }
            DNDS_check_throw_info(s[2] == -s[3], "incompatible boundary history slots");
            positivity |= s[5] != 0;
            sumOffset[i] = nsum;
            maxOffset[i] = nmax;
            nsum += size_t(s[2]) + (accepted ? sumsPerDomain : 0);
            nmax += size_t(s[0]) + (accepted ? maximaPerDomain : 0);
        }
        const auto alpha = nmax;
        if (positivity)
            nmax += rows.size();
        std::vector<real> sums(nsum, 0);
        std::vector<real> maxima(nmax, std::numeric_limits<real>::lowest());
        for (size_t i = 0; i < rows.size(); ++i)
        {
            auto &row = rows[i];
            if (!row.member)
                continue;
            row.residualAvailable = shape[i * width + 4] == 0;
            if (positivity)
            {
                counts[i] = row.positivity.first;
                maxima[alpha + i] = -row.positivity.second;
            }
            auto a = sumOffset[i], b = maxOffset[i];
            if (accepted)
            {
                const auto &v = row.diagnostics;
                for (int k : {0, 1, 4, 5, 6, 7, 10, 11})
                    sums[a++] = v[k];
                sums[a++] = row.volume;
                for (int k : {2, 3, 13})
                    maxima[b++] = -v[k];
                maxima[b++] = v[12];
            }
            if (!row.fluxes.empty())
                std::copy(flux[i].begin(), flux[i].end(), sums.begin() + a);
            if (!row.bounds.empty())
                std::copy(row.bounds.begin(), row.bounds.end(), maxima.begin() + b);
        }
        if (nsum)
            control.Reduce<R::Reduction::Sum>(SpanView<real>{sums.data(), index(nsum)});
        if (nmax)
            control.Reduce<R::Reduction::Max>(SpanView<real>{maxima.data(), index(nmax)});
        if (positivity)
            control.Reduce<R::Reduction::Sum>(SpanView<index>{counts.data(), index(counts.size())});
        for (size_t i = 0; i < rows.size(); ++i)
        {
            auto &row = rows[i];
            if (!row.member)
                continue;
            if (positivity)
                row.positivity = {counts[i], -maxima[alpha + i]};
            auto a = sumOffset[i], b = maxOffset[i];
            if (accepted)
            {
                auto &v = row.diagnostics;
                for (int k : {0, 1, 4, 5, 6, 7, 10, 11})
                    v[k] = sums[a++];
                if (!row.residualAvailable)
                    v[4] = std::numeric_limits<real>::quiet_NaN();
                row.volume = sums[a++];
                for (int k : {2, 3, 13})
                    v[k] = -maxima[b++];
                v[12] = maxima[b++];
            }
            if (!row.fluxes.empty())
                UnpackBoundaryIntegrals(row.fluxes, sums.data() + a);
            for (size_t k = 0; k < row.bounds.size(); k += 2)
            {
                row.bounds[k] = -maxima[b + k];
                row.bounds[k + 1] = maxima[b + k + 1];
            }
        }
    }
}
