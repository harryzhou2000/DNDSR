#pragma once

#include "Cauchy/Boundary/WallModelExchange.hpp"
#include "Cauchy/Boundary/ShiftedWall.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include "DNDS/Runtime/Storage/Metadata.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;

    /// Static donor slots refer to the packed mean buffer. A column is
    /// attached to a physical sample, even when its origin is in a hole.
    struct ImmersedColumn
    {
        WallModel::WallReference wall{};
        index first = 0, end = 0, site = -1, molecular = -1;
        real height = 0;
    };
    /// Each active subface quadrature point owns one row. Coefficients
    /// already include the conversion from physical to Cartesian area.
    struct ImmersedFluxRow
    {
        index first, end, point;
    };
    struct ImmersedFluxWeight
    {
        index slot;
        real coefficient;
    };

    struct ImmersedFluxProjection
    {
        Runtime::Array<ImmersedFluxRow> rows;
        Runtime::Array<ImmersedFluxWeight> weights;
        Runtime::MetadataBuffer<index> observers;
        std::optional<Runtime::RowTransferPlan> route;
        index ghosts = 0, repairedSites = 0, repairedRows = 0;
        real maxSourceDefect = 0, maxRowDefect = 0;
        ImmersedFluxProjection Placed(Runtime::ExecutionContext context) const;
    };

    /// The cell owner packs one state per query. Zero modes denotes the
    /// unmodified center used only for a molecular fallback.
    struct ImmersedPolynomialPoint
    {
        int cell, modes;
        real shape[9]{};
    };

    /// Slots in the center pull. A negative endpoint denotes the wall
    /// trace. A zero third weight selects linear interpolation.
    struct ImmersedRayBracket
    {
        int lower, upper, third, anchor;
        real fraction, rightCorrection, thirdWeight;
    };

    struct ImmersedSampling
    {
        bool fixed = false, polynomial = false;
        Runtime::MetadataBuffer<ImmersedPolynomialPoint> queries;
        Runtime::MetadataBuffer<ImmersedRayBracket> brackets;
        index clipped = 0, unsupported = 0;
    };

    struct ImmersedColumnPlan
    {
        Runtime::Array<ImmersedColumn> columns;
        Runtime::Array<WallModel::PointRow> stations;
        ImmersedFluxProjection projection;
        Runtime::RowTransferPlan route;
        index samples = 0, remote = 0;
        WallModel::MixedControls controls{1, 1e-5, 0, 0};
        ImmersedSampling sampling;
        static ImmersedColumnPlan Prepare(const FiniteVolume &volume);
        ImmersedColumnPlan Placed(Runtime::ExecutionContext context) const;
    };

    class ImmersedColumnWorkspace
    {
        std::shared_ptr<const ImmersedColumnPlan> _plan;
        Runtime::Array<real> _means, _gradients, _traces, _packed;
        std::optional<Runtime::TransferBinding> _binding, _gradientBinding, _fluxBinding;
        PerfectGas _gas;
        void MatchReady(Runtime::EagerEngine &, const Runtime::ExecutionStream &, bool mixed);
        void ProjectReady(Runtime::EagerEngine &, const Runtime::ExecutionStream &);
        const Runtime::Array<real> &Evaluate(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                             const Runtime::TransferBinding &, bool mixed);

    public:
        /// Packed physical traction, heating, selection kind and height per site.
        Runtime::Array<real> values, ghostValues;
        SpanView<const index> ObservationSlots(Runtime::Device device) const
        {
            return _plan->projection.observers.View(device);
        }
        ImmersedColumnWorkspace(std::shared_ptr<const ImmersedColumnPlan>, const PerfectGas &,
                                const Runtime::Array<real> &state, const Runtime::Array<real> &traces,
                                Runtime::TransferOptions options = {}, const Runtime::Array<real> *gradient = nullptr);
        bool Polynomial() const { return _plan->sampling.polynomial; }
        const Runtime::Array<real> &Submit(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                           const Runtime::Array<real> &state, const Runtime::Array<real> *finalized);
        /// Refresh the same station buffers from accepted means only when
        /// no corresponding spatial evaluation is available. This fallback
        /// has no current gradients, so it uses equilibrium stations only.
        void Refresh(Runtime::EagerEngine &, const Runtime::ExecutionStream &, const Runtime::Array<real> &,
                     Runtime::TransferOptions);
        const Runtime::Array<real> &Traces() const { return _traces; }
    };
}
