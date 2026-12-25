#pragma once

#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include <memory>

namespace DNDS::Cauchy
{
    struct ExecutionSettings;
    class SimulationConfig;
    class DomainPlacement;

    /// Controller resources for one Simulation on one rank. The Simulation
    /// creates this object once, before constructing its domains. A replacement
    /// mesh, packet plan or linear system retains the same owner by shared_ptr.
    ///
    /// Only the controller may drive providers or release the last owner.
    /// The compute and communication streams are weak handles to this engine.
    /// LockEngine() pins its runtime temporarily without owning shutdown.
    /// Keep domain fields, packet epochs and transport namespaces separate.
    class RankExecution final
    {
        Runtime::EagerEngine _engine;
        Runtime::ExecutionStream _compute, _communication;

    public:
        RankExecution(Runtime::Device device, size_t workers, bool checked);
        explicit RankExecution(const ExecutionSettings &settings);
        RankExecution(const RankExecution &) = delete;
        RankExecution &operator=(const RankExecution &) = delete;
        RankExecution(RankExecution &&) = delete;
        RankExecution &operator=(RankExecution &&) = delete;

        /// Resolve one backend and the largest requested local worker count.
        /// A rank with no numerical domains needs only an inline CPU context.
        static std::shared_ptr<RankExecution> Create(const SimulationConfig &config, const DomainPlacement &placement);

        Runtime::EagerEngine &Engine() { return _engine; }
        const Runtime::ExecutionStream &Compute() const { return _compute; }
        const Runtime::ExecutionStream &Communication() const { return _communication; }
        Runtime::Device Device() const { return _compute.Context().device; }
    };
}
