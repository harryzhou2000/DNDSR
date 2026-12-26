#pragma once

#include "DNDS/Runtime/Execution/EagerArray.hpp"

namespace DNDS::Runtime
{
    /// Borrow one compute lane for the lifetime of the enclosing phase.
    /// Operators may declare local Array work and acquire views in this
    /// execution context. Only the coordinator can record dependencies,
    /// invoke a transfer provider or retire the enclosing engine.
    class LocalCompute
    {
        EagerEngine &_engine;
        ExecutionStream _stream;

    public:
        LocalCompute(EagerEngine &engine, const ExecutionStream &stream)
            : _engine(engine), _stream(stream)
        {
            DNDS_check_throw_info(engine.Owns(stream), "compute lane belongs to another engine");
        }
        ExecutionContext Context() const { return _stream.Context(); }

        /// The ordinary queued Array contract applies to every operand.
        /// Retain any additional numerical views through the submitted body.
        template <class Kernel, class... Operands>
        void SubmitArrays(Kernel kernel, Operands... operands) const
        {
            Runtime::SubmitArrays(_engine, _stream, std::move(kernel), std::move(operands)...);
        }
    };
}
