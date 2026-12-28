#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/State/CPU/FieldKernels.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/State/CUDA/FieldKernels.hpp"
#    include "Cauchy/Discretization/CUDA/FiniteVolumeReconstructionKernels.hpp"
#endif
#include <cmath>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        /// Retain the execution runtime before acquiring immediate reservations.
        /// It outlives all reserved scopes, including an abandoned restore.
        /// No hidden device/default-stream engine is constructed. Standalone
        /// synchronous CPU callers may omit a lane; production supplies one.
        struct RestoreExecution
        {
            std::optional<R::ExecutionStream> stream;
            std::shared_ptr<R::EagerEngine> engine;
            R::ExecutionContext context;
            bool laneOnly;
            void Join() const
            {
                if (laneOnly)
                    stream->Record().WaitHost();
                else
                    engine->Synchronize();
            }
            RestoreExecution(std::optional<R::ExecutionStream> lane, R::Device device, bool ordered = false)
                : stream(std::move(lane)), context(stream ? stream->Context() : R::ExecutionContext::Host()), laneOnly(ordered)
            {
                DNDS_check_throw_info(context.device == device, "reconstruction restoration requires an explicit matching device stream");
                if (stream)
                {
                    // LockEngine returns a retaining runtime handle. C++17
                    // guaranteed elision constructs it without copying engine.
                    engine.reset(new R::EagerEngine(stream->LockEngine()));
                    Join();
                }
            }
            void Run(R::StreamLauncher::Work work) const
            {
                if (engine)
                {
                    engine->Submit(*stream, std::move(work));
                    Join();
                }
                else
                    work(context);
            }
            R::Completion Completed() const { return R::Completion::FromExternalCompletion(context); }
        };
        /// Validation scratch is temporary, bounded by 256 partial rows and
        /// reused across all restored blocks. Only a scalar status crosses D2H.
        struct RestoreValidation
        {
            const RestoreExecution &execution;
            std::shared_ptr<CFV::FiniteVolumeRead> geometry;
            R::Array<NumericalStatus> partial, result;
            RestoreValidation(const RestoreExecution &run, index rows, std::shared_ptr<CFV::FiniteVolumeRead> read)
                : execution(run), geometry(std::move(read))
            {
                if (run.context.device == R::Device::Host())
                    return;
#ifdef DNDS_USE_CUDA
                partial = R::Array<NumericalStatus>(R::RowLayout::Dense(CUDA::FieldCheckScratchRows(rows), 1), run.context.device);
                result = R::Array<NumericalStatus>(R::RowLayout::Dense(1, 1), run.context.device);
#else
                DNDS_check_throw_info(false, "CUDA reconstruction restore is not compiled");
#endif
            }
            void CheckHistory(const R::Array<real>::ReadLease &history, const CFV::LimitedVRSettings &settings)
            {
                const auto values = history.View<R::UniformTableRows>();
                DNDS_check_throw_info(values.Width() == settings.HistoryWidth(), "LVR history width differs");
                Check({values, 0, 2}, true, {settings.alphaMax, settings.contactAlphaMax});
                if (values.Width() == 3)
                    Check({values, 2, 1}, true, {settings.weakAlphaMax, 0});
            }
            void CheckPacked(R::ArrayView<const real> input) const
            {
#ifdef DNDS_USE_CUDA
                R::Array<int> invalid(R::RowLayout::Dense(1, 1), execution.context.device);
                {
                    auto write = invalid.Write(execution.context);
                    execution.Run([input, status = write.DynamicView()](auto ctx)
                                  { CUDA::CheckModalRange(ctx, input, status); });
                    write.Complete(execution.Completed());
                }
                const auto host = invalid.To(R::Device::Host(), execution.context);
                DNDS_check_throw_info(!host.Read().View()(0, 0), "restored coefficient exceeds FP32 range");
#else
                DNDS_check_throw_info(false, "FP32 modal storage requires CUDA");
#endif
            }
            void Check(EquationBlockArrayView<const real> values, bool capped = false, std::array<real, 2> caps = {})
            {
                values.ValidateDevice(execution.context.device);
                if (capped)
                {
                    DNDS_check_throw_info(values.ComponentNumber() > 0 && values.ComponentNumber() <= index(caps.size()),
                                          "reconstruction restore cap count differs from its field slice");
                    for (index column = 0; column < values.ComponentNumber(); ++column)
                        DNDS_check_throw_info(std::isfinite(caps[column]) && caps[column] >= 0,
                                              "reconstruction restore cap must be finite and nonnegative");
                }
                if (execution.context.device == R::Device::Host())
                {
                    const auto status = std::make_shared<NumericalStatus>();
                    execution.Run([geometry = geometry, values, capped, caps, status](auto)
                                  { geometry->VisitCells([&](const auto &cells)
                                                         { *status = capped ? CPU::RequireCappedRows(cells, values, {caps.data(), values.ComponentNumber()})
                                                                            : CPU::RequireFiniteRows(cells, values, values.ComponentNumber()); }); });
                    RequireNumericalSuccess(*status, "reconstruction restore validation");
                }
                else
                {
#ifdef DNDS_USE_CUDA
                    {
                        auto scratch = partial.Write(execution.context), output = result.Write(execution.context);
                        const auto p = scratch.View<R::FixedRows<1>>(), r = output.View<R::FixedRows<1>>();
                        execution.Run([geometry = geometry, values, capped, caps, p, r](auto context)
                                      { geometry->VisitCells([&](const auto &cells)
                                                             { CUDA::CheckFieldRows(context, cells, values, capped, caps, p, r); }); });
                        scratch.Complete(execution.Completed());
                        output.Complete(execution.Completed());
                    }
                    const auto host = result.To(R::Device::Host(), execution.context);
                    const auto read = host.Read();
                    RequireNumericalSuccess(read.View<R::FixedRows<1>>()(0, 0), "reconstruction restore validation");
#else
                    DNDS_check_throw_info(false, "CUDA reconstruction restore is not compiled");
#endif
                }
            }
        };
    }
    void FiniteVolume::RestoreReconstructionGuess(ReconstructionState &state, const EquationDofs &guess,
                                                  OptionalRef<const Runtime::Array<real>> limitedVRHistory, std::optional<R::ExecutionStream> stream) const
    {
        auto restore = ReserveReconstructionRestoreImpl(state, guess, limitedVRHistory, {}, true, {}, stream);
        restore.Commit();
        MarkRestoredGuess(state);
    }
    void FiniteVolume::RestoreLocalReconstructionGuess(ReconstructionState &state, const EquationDofs &guess,
                                                       OptionalRef<const Runtime::Array<real>> limitedVRHistory,
                                                       const R::ExecutionStream &stream) const
    {
        auto restore = ReserveReconstructionRestoreImpl(state, guess, limitedVRHistory, {}, false, {}, stream);
        restore.Commit();
        MarkRestoredGuess(state);
    }
    void FiniteVolume::MarkRestoredGuess(ReconstructionState &state) const
    {
        if (_data->settings.numerics.limiter == "WBAP" || _data->limitedVRGeometry ||
            _data->settings.numerics.positivity)
        {
            state.warmVersion.reset();
            state.fluxVersion.reset();
            state.finalizedFrom.reset();
            state.finalizedPublication.reset();
        }
        else
            state.PublishFinalized();
    }
    void FiniteVolume::BeginLimitedVRStage(ReconstructionState &state) const
    {
        DNDS_check_throw_info(state.owner == _data, "foreign equation reconstruction state");
        state.newLimitedVRStage = true;
    }
    void FiniteVolume::CopyReconstructionState(ReconstructionState &destination,
                                               const ReconstructionState &source, std::optional<R::ExecutionStream> stream,
                                               bool collectiveChecks) const
    {
        DNDS_check_throw_info(&destination != &source && destination.owner == _data && source.owner == _data,
                              "reconstruction state copy requires distinct states from this finite-volume plan");
        DNDS_check_throw_info(source.FinalizedCurrent(),
                              "source reconstruction has no current finalized polynomial");
        if (source.packedWarm)
        {
            const auto copy = [&]
            {
                RestoreExecution execution(stream, Device(), !collectiveChecks);
                const auto lease = destination.session.Acquire();
                destination.packedWarm->Owned().CopyFrom(source.packedWarm->Owned(), execution.context).Wait();
                if (source.packedFlux)
                    destination.packedFlux->Owned().CopyFrom(source.packedFlux->Owned(), execution.context).Wait();
                if (source.limitedVRHistory)
                    destination.limitedVRHistory->CopyFrom(*source.limitedVRHistory, execution.context).Wait();
                destination.PublishFinalized();
            };
            if (collectiveChecks)
                Metrics().Communication()->LocalStage(copy);
            else
                copy();
            return;
        }
        const auto history = source.limitedVRHistory
                                 ? OptionalRef<const R::Array<real>>(*source.limitedVRHistory)
                                 : OptionalRef<const R::Array<real>>{};
        auto restore = ReserveReconstructionRestoreImpl(destination, source.WarmValues(), history, {}, collectiveChecks,
                                                        OptionalRef<const EquationDofs>(source.FinalizedValues()), stream);
        restore.Commit();
        destination.PublishFinalized();
    }
    void FiniteVolume::ValidateLocalReconstructionState(const ReconstructionState &state, const EquationDofs &warm,
                                                        const EquationDofs &finalized, OptionalRef<const Runtime::Array<real>> history,
                                                        const R::ExecutionStream &stream) const
    {
        DNDS_check_throw_info(state.owner == _data && (state.coefficients || state.packedWarm) && bool(history) == bool(state.limitedVRHistory),
                              "exact reconstruction storage differs from the active plan");
        RestoreExecution run(stream, Device(), true);
        RestoreValidation validation(run, Metrics().NumCell(), std::make_shared<CFV::FiniteVolumeRead>(Metrics().AcquireRead(run.context)));
        const auto check = [&](const EquationDofs &values)
        {
            if (state.packedWarm)
            {
                DNDS_check_throw_info(values.Space().Same(state.packedWarm->Space()) && values.CoupledField().Width() == state.packedWarm->Width(),
                                      "packed restoration shape differs");
                validation.CheckPacked(values.CoupledField().Owned().Read(run.context).DynamicView());
                return;
            }
            state.WarmValues().RequireCompatible(values);
            const auto read = values.ReadOwned(run.context);
            for (index i = 0; i < values.BlockNumber(); ++i)
                validation.Check(read.Block(i).owned);
        };
        check(warm);
        if (state.distinctFinalized)
            check(finalized);
        if (history)
        {
            DNDS_check_throw_info(!history->Layout().IsVariable() && history->RowCount() == Metrics().NumCell(),
                                  "exact LVR history shape differs");
            validation.CheckHistory(history->Read(run.context), _data->settings.numerics.limitedVR);
        }
    }
    void FiniteVolume::RestoreReconstructionState(ReconstructionState &state,
                                                  const EquationDofs &warm, const EquationDofs &finalized,
                                                  OptionalRef<const Runtime::Array<real>> limitedVRHistory, std::optional<R::ExecutionStream> stream,
                                                  bool collectiveChecks) const
    {
        auto restore = ReserveReconstructionRestoreImpl(state, warm, limitedVRHistory, {}, collectiveChecks,
                                                        OptionalRef<const EquationDofs>(finalized), stream);
        restore.Commit();
        state.newLimitedVRStage = !limitedVRHistory;
        state.PublishFinalized();
    }
    std::optional<Runtime::Array<real>> FiniteVolume::LimitedVRHistory(const ReconstructionState &state) const
    {
        DNDS_check_throw_info(state.owner == _data, "foreign equation reconstruction state");
        return state.limitedVRHistory;
    }
    std::optional<Runtime::Array<real>> FiniteVolume::LimitedVRAlpha(const Workspace &work) const
    {
        DNDS_check_throw_info(work.owner == _data, "foreign equation workspace");
        return work.limitedVR ? std::optional<R::Array<real>>(work.limitedVR->alpha) : std::nullopt;
    }
    FiniteVolume::ReconstructionRestore FiniteVolume::ReserveReconstructionRestore(std::shared_ptr<ReconstructionState> state, const EquationDofs &guess,
                                                                                   OptionalRef<const Runtime::Array<real>> limitedVRHistory,
                                                                                   bool collectiveChecks, std::optional<R::ExecutionStream> stream) const
    {
        const auto validate = [&]
        { DNDS_check_throw_info(bool(state), "null equation reconstruction state"); };
        // External admission must let the caller collect local exceptions.
        // Unchecked standalone communication would abort on local rejection.
        if (collectiveChecks)
            R::CommunicationDetail::LocalStage(Metrics().Communicator(), _data->settings.implicit.collectiveChecks,
                                               validate, "reconstruction workspace validation failed");
        else
            validate();
        auto &reference = *state;
        return ReserveReconstructionRestoreImpl(reference, guess, limitedVRHistory, std::move(state), collectiveChecks, {}, stream);
    }
    FiniteVolume::ReconstructionRestore FiniteVolume::ReserveReconstructionRestoreImpl(ReconstructionState &state, const EquationDofs &guess,
                                                                                       OptionalRef<const Runtime::Array<real>> limitedVRHistory,
                                                                                       std::shared_ptr<ReconstructionState> retained, bool collectiveChecks,
                                                                                       OptionalRef<const EquationDofs> finalized, std::optional<R::ExecutionStream> stream) const
    {
        const auto *historyInput = limitedVRHistory.Get();
        const auto stage = [&](const auto &run)
        {
            if (collectiveChecks)
                R::CommunicationDetail::LocalStage(Metrics().Communicator(), _data->settings.implicit.collectiveChecks,
                                                   run, "reconstruction restore preparation failed");
            else
                run();
        };
        struct Reservation
        {
            // Declared first: scopes retire before their runtime/stream owner.
            std::shared_ptr<RestoreExecution> execution;
            std::shared_ptr<ReconstructionState> owner;
            // Keep the checked activity publication through transactional copy.
            std::shared_ptr<CFV::FiniteVolumeRead> geometry;
            R::SessionAccess::Lease session;
            std::optional<EquationDofs::ReadScope> source, fluxSource;
            std::optional<EquationDofs::WriteScope> destination, fluxDestination;
            std::optional<R::Array<float>::WriteLease> packed, packedFlux;
            std::optional<R::Array<real>::ReadLease> historySource;
            std::optional<R::Array<real>::WriteLease> historyDestination;
            R::MetadataBuffer<EquationBlockArrayView<const real>> input, fluxInput;
            R::MetadataBuffer<EquationBlockArrayView<real>> output, fluxOutput;
            bool started = false;
            ~Reservation()
            {
                if (!started && packed)
                    packed->CancelUnmodified();
                if (!started && packedFlux)
                    packedFlux->CancelUnmodified();
                if (!started && destination)
                    destination->CancelUnmodified();
                if (!started && fluxDestination)
                    fluxDestination->CancelUnmodified();
                if (!started && historyDestination)
                    historyDestination->CancelUnmodified();
            }
        };
        std::shared_ptr<Reservation> reservation;
        stage([&]
              {
                reservation = std::make_shared<Reservation>();
                // An externally admitted reservation follows its controller's
                // producer lane. Validate and copy on that prefix without
                // draining unrelated communication or compute streams.
                reservation->execution = std::make_shared<RestoreExecution>(stream, Device(), !collectiveChecks);
                const auto context = reservation->execution->context;
                reservation->geometry = std::make_shared<CFV::FiniteVolumeRead>(Metrics().AcquireRead(context));
                RestoreValidation validation(*reservation->execution, Metrics().NumCell(), reservation->geometry);
                reservation->owner = std::move(retained);
                reservation->session = state.session.Acquire();
                DNDS_check_throw_info(state.owner == _data, "foreign equation reconstruction state");
                // Direct P0/P1 has no modal storage. Reject before reserving
                // write access; means and physical gradients are separate data.
                DNDS_check_throw_info(_data->reconstruction,
                                      "direct P0/P1 has no modal reconstruction to restore");
                const auto &finalInput = state.distinctFinalized && finalized ? *finalized : guess;
                if (state.packedWarm)
                {
                    const auto &warm = *state.packedWarm;
                    const auto &mean = state.binding.snapshot;
                    DNDS_check_throw_info(guess.Space().Same(warm.Space()) && guess.Device() == warm.Device() &&
                                              guess.CoupledField().Width() == warm.Width() && guess.BlockNumber() == mean.BlockNumber(),
                                          "packed restore shape or placement differs");
                    for (index b = 0; b < mean.BlockNumber(); ++b)
                    {
                        const auto src = guess.LocateBlock(b), base = mean.LocateBlock(b);
                        DNDS_check_throw_info(src.firstComponent == base.firstComponent * _data->reconstruction->NRecDOF() &&
                                                  src.componentNumber == base.componentNumber * _data->reconstruction->NRecDOF() &&
                                                  guess.Schema().blocks[b].name == mean.Schema().blocks[b].name,
                                              "packed restore component mapping differs");
                    }
                    guess.RequireCompatible(finalInput);
                    for (const auto *input : {&guess, &finalInput})
                    {
                        const auto storage = input->CoupledField().Owned().Storage();
                        DNDS_check_throw_info(!storage.Overlaps(warm.Owned().Storage()) &&
                                                  !storage.Overlaps(state.PackedFinal().Owned().Storage()),
                                              "packed restoration aliases an input");
                    }
                }
                else
                {
                    state.WarmValues().RequireCompatible(guess);
                    if (context.device != R::Device::Host())
                    {
                        (void)state.WarmValues().CoupledField();
                        (void)guess.CoupledField();
                        if (finalized) (void)finalized->CoupledField();
                    }
                    EquationDofOperations::RequireDistinct(state.WarmValues(), guess);
                    if (state.distinctFinalized)
                    {
                        state.MutableFinalized().RequireCompatible(guess);
                        EquationDofOperations::RequireDistinct(state.MutableFinalized(), guess);
                        state.MutableFinalized().RequireCompatible(finalInput);
                        EquationDofOperations::RequireDistinct(state.WarmValues(), finalInput);
                        EquationDofOperations::RequireDistinct(state.MutableFinalized(), finalInput);
                    }
                }
                DNDS_check_throw_info(state.limitedVRHistory || !historyInput,
                                      "LVR history requires an active matching reconstruction state");
                if (historyInput)
                {
                    DNDS_check_throw_info(historyInput->GetDevice() == context.device &&
                                              !historyInput->Layout().IsVariable() &&
                                              historyInput->RowCount() == Metrics().NumCell() &&
                                              historyInput->Layout().Width() == state.limitedVRHistory->Layout().Width(),
                                          "LVR history shape or placement differs");
                    if (state.packedWarm)
                        DNDS_check_throw_info(!historyInput->Storage().Overlaps(state.packedWarm->Owned().Storage()) &&
                                                  !historyInput->Storage().Overlaps(state.PackedFinal().Owned().Storage()),
                                              "LVR history aliases packed polynomial output");
                    for (index iField = 0; state.coefficients && iField < guess.PhysicalFieldNumber(); ++iField)
                    {
                        DNDS_check_throw_info(!Algebra::Detail::Overlaps(historyInput->Storage(),
                                                                         state.WarmValues().PhysicalField(iField).Owned().Storage()),
                                              "LVR history aliases reconstruction output");
                        if (state.distinctFinalized)
                            DNDS_check_throw_info(!Algebra::Detail::Overlaps(historyInput->Storage(),
                                                                             state.MutableFinalized().PhysicalField(iField).Owned().Storage()),
                                                  "LVR history aliases finalized reconstruction output");
                    }
                    DNDS_check_throw_info(!Algebra::Detail::Overlaps(historyInput->Storage(), state.limitedVRHistory->Storage()),
                                          "LVR history aliases its destination");
                    reservation->historySource.emplace(historyInput->Read(context));
                    validation.CheckHistory(*reservation->historySource, _data->settings.numerics.limitedVR);
                }
                std::vector<EquationBlockArrayView<const real>> inputRows, fluxInputRows;
                std::vector<EquationBlockArrayView<real>> outputRows, fluxOutputRows;
                reservation->source.emplace(guess.ReadOwned(context));
                if (state.distinctFinalized && finalized)
                    reservation->fluxSource.emplace(finalInput.ReadOwned(context));
                for (index iBlock = 0; iBlock < guess.BlockNumber(); ++iBlock)
                {
                    const auto input = reservation->source->Block(iBlock);
                    validation.Check(input.owned);
                    inputRows.push_back(input.owned);
                    if (state.distinctFinalized)
                    {
                        const auto fluxInput = finalized ? reservation->fluxSource->Block(iBlock) : input;
                        validation.Check(fluxInput.owned);
                        fluxInputRows.push_back(fluxInput.owned);
                    }
                }
                if (state.packedWarm)
                {
                    validation.CheckPacked(inputRows.front().parent.DynamicView());
                    if (state.packedFlux && finalized)
                        validation.CheckPacked(fluxInputRows.front().parent.DynamicView());
                    reservation->packed.emplace(state.packedWarm->Owned().Write(context));
                    if (state.packedFlux)
                        reservation->packedFlux.emplace(state.packedFlux->Owned().Write(context));
                }
                else
                {
                    reservation->destination.emplace(state.WarmValues().WriteOwned(context));
                    if (state.distinctFinalized)
                        reservation->fluxDestination.emplace(state.MutableFinalized().WriteOwned(context));
                    for (index iBlock = 0; iBlock < guess.BlockNumber(); ++iBlock)
                    {
                        outputRows.push_back(reservation->destination->Block(iBlock));
                        if (state.distinctFinalized)
                            fluxOutputRows.push_back(reservation->fluxDestination->Block(iBlock));
                    }
                }
                reservation->input = R::MetadataBuffer<EquationBlockArrayView<const real>>(inputRows);
                reservation->fluxInput = R::MetadataBuffer<EquationBlockArrayView<const real>>(fluxInputRows);
                reservation->output = R::MetadataBuffer<EquationBlockArrayView<real>>(outputRows);
                reservation->fluxOutput = R::MetadataBuffer<EquationBlockArrayView<real>>(fluxOutputRows);
                if (state.limitedVRHistory)
                    reservation->historyDestination.emplace(state.limitedVRHistory->Write(context)); });
        std::optional<ReconstructionRestore> restore;
        stage([&]
              { restore.emplace(ReconstructionRestore([reservation]()
                                                      {
                  reservation->started = true;
                  reservation->execution->Run([reservation](R::ExecutionContext context)
                  {
                      if (context.device == R::Device::Host())
                      {
                          for (index iBlock = 0; iBlock < index(reservation->input.size()); ++iBlock)
                          {
                              const auto input = reservation->input[iBlock];
                              const auto output = reservation->output[iBlock];
                              CPU::CopyRows(input, output, output.ComponentNumber());
                              if (!reservation->fluxOutput.empty())
                                  CPU::CopyRows(reservation->fluxInput[iBlock], reservation->fluxOutput[iBlock],
                                                reservation->fluxOutput[iBlock].ComponentNumber());
                          }
                      }
#ifdef DNDS_USE_CUDA
                      else if (reservation->packed)
                      {
                          CUDA::ConvertModal(context, reservation->input[0].parent.DynamicView(), reservation->packed->DynamicView());
                          if (reservation->packedFlux)
                              CUDA::ConvertModal(context, reservation->fluxInput[0].parent.DynamicView(), reservation->packedFlux->DynamicView());
                      }
#endif
                      else
                      {
                          // Combined device fields preserve all modal/variable
                          // columns; logical blocks share this one parent.
                          Algebra::ApplyRowViews(context, Algebra::PointwiseOperation::Copy,
                              reservation->output[0].parent.DynamicView(), reservation->input[0].parent.DynamicView());
                          if (!reservation->fluxOutput.empty())
                              Algebra::ApplyRowViews(context, Algebra::PointwiseOperation::Copy,
                                  reservation->fluxOutput[0].parent.DynamicView(), reservation->fluxInput[0].parent.DynamicView());
                      }
                      if (reservation->historyDestination)
                      {
                          const auto output = reservation->historyDestination->DynamicView();
                          if (reservation->historySource)
                              Algebra::ApplyRowViews(context, Algebra::PointwiseOperation::Copy, output, reservation->historySource->DynamicView());
                          else
                              Algebra::ApplyRowViews(context, Algebra::PointwiseOperation::Fill, output, {}, {}, 0);
                      }
                  });
                  const auto complete = reservation->execution->Completed();
                  reservation->source->Complete(complete);
                  if (reservation->destination) reservation->destination->Complete(complete);
                  if (reservation->packed) reservation->packed->Complete(complete);
                  if (reservation->packedFlux) reservation->packedFlux->Complete(complete);
                  if (reservation->fluxSource) reservation->fluxSource->Complete(complete);
                  if (reservation->fluxDestination) reservation->fluxDestination->Complete(complete);
                  if (reservation->historySource) reservation->historySource->Complete(complete);
                  if (reservation->historyDestination) reservation->historyDestination->Complete(complete); })); });
        return std::move(*restore);
    }
    void FiniteVolume::ResetReconstruction(ReconstructionState &state, Workspace &work, std::optional<R::ExecutionStream> stream) const
    {
        RestoreExecution execution(stream, Device());
        const auto context = execution.context;
        auto stateSession = state.session.Acquire();
        auto session = work.session.Acquire();
        DNDS_check_throw_info(state.owner == _data && work.owner == _data, "foreign equation reconstruction state or workspace");
        if (context.device != R::Device::Host() && state.coefficients)
            (void)state.WarmValues().CoupledField();
        // Reserve every destination before changing any value. In particular,
        // a retained LVR history reader must not allow coefficients to be
        // cleared first and only then report the conflict.
        std::optional<EquationDofs::WriteScope> coefficients, fluxCoefficients;
        std::vector<R::Array<real>::WriteLease> temporary;
        std::vector<R::Array<float>::WriteLease> packed;
        std::optional<R::Array<real>::WriteLease> previous, alpha;
        try
        {
            if (state.packedWarm)
            {
                packed.reserve(3);
                packed.emplace_back(state.packedWarm->Owned().Write(context));
                if (state.packedFlux)
                    packed.emplace_back(state.packedFlux->Owned().Write(context));
                packed.emplace_back(work.fields.front().packedVR->next.Write(context));
            }
            if (state.coefficients)
                coefficients.emplace(state.WarmValues().WriteOwned(context));
            if (state.fluxCoefficients)
                fluxCoefficients.emplace(state.MutableFinalized().WriteOwned(context));
            temporary.reserve(work.fields.size());
            for (auto &field : work.fields)
                if (field.reconstruction)
                    temporary.emplace_back(field.reconstruction->temporary.Owned().Write(context));
            if (work.limitedVR)
            {
                previous.emplace(state.limitedVRHistory->Write(context));
                alpha.emplace(work.limitedVR->alpha.Write(context));
            }
        }
        catch (...)
        {
            if (coefficients)
                coefficients->CancelUnmodified();
            if (fluxCoefficients)
                fluxCoefficients->CancelUnmodified();
            for (auto &write : packed)
                write.CancelUnmodified();
            for (auto &write : temporary)
                write.CancelUnmodified();
            if (previous)
                previous->CancelUnmodified();
            if (alpha)
                alpha->CancelUnmodified();
            throw;
        }
        execution.Run([&](R::ExecutionContext where)
                      {
            const auto fillState = [&](auto &scope)
            {
                if (!scope) return;
                if (where.device == R::Device::Host())
                {
                    const auto layout = scope->ComponentLayout();
                    const auto values = layout.View();
                    CPU::FillRows(values, values.ComponentNumber(), 0);
                }
                else
                    Algebra::ApplyRowViews(where, Algebra::PointwiseOperation::Fill, scope->Block(0).parent.DynamicView(), {}, {}, 0);
            };
            fillState(coefficients); fillState(fluxCoefficients);
            for (auto &write : packed)
                Algebra::ApplyRowViews(where, Algebra::PointwiseOperation::Fill, write.DynamicView(), {}, {}, 0);
            for (auto &write : temporary)
                Algebra::ApplyRowViews(where, Algebra::PointwiseOperation::Fill, write.DynamicView(), {}, {}, 0);
            if (previous) Algebra::ApplyRowViews(where, Algebra::PointwiseOperation::Fill, previous->DynamicView(), {}, {}, 0);
            if (alpha) Algebra::ApplyRowViews(where, Algebra::PointwiseOperation::Fill, alpha->DynamicView(), {}, {}, 0); });
        const auto completed = execution.Completed();
        if (coefficients)
            coefficients->Complete(completed);
        if (fluxCoefficients)
            fluxCoefficients->Complete(completed);
        for (auto &write : packed)
            write.Complete(completed);
        for (auto &write : temporary)
            write.Complete(completed);
        if (previous)
            previous->Complete(completed);
        if (alpha)
            alpha->Complete(completed);
        work.rhsState.reset();
        work.boundaryMomentumCurrent = work.boundaryFacialFluxCurrent = false;
        work.lastSpatialResidual.reset();
        work.rhsPacked.reset();
        work.rhsCoefficients.reset();
        work.rhsUnlimitedViscousCoefficients.reset();
        state.warmVersion.reset();
        state.fluxVersion.reset();
        state.finalizedFrom.reset();
        state.finalizedPublication.reset();
    }
}
