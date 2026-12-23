#pragma once

#include "Cauchy/Boundary/WallModelExchange.hpp"
#include "Cauchy/Boundary/ShiftedWall.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;

    /// Static donor slots refer to the packed mean buffer. A column is
    /// attached to a physical sample, even when its origin is in a hole.
    struct ImmersedColumn
    {
        WallModel::WallReference wall{};
        index first = 0, end = 0, site = -1, molecular = -1;
        real area = 0, height = 0;
    };
    struct ImmersedFaceColumns
    {
        index first = 0, end = 0, point = 0, count = 0;
        real area = 0;
    };

    struct ImmersedColumnPlan
    {
        Runtime::Array<ImmersedColumn> columns;
        Runtime::Array<WallModel::PointRow> stations;
        Runtime::Array<ImmersedFaceColumns> faces;
        Runtime::RowTransferPlan route;
        index samples = 0, remote = 0;
        static ImmersedColumnPlan Prepare(const FiniteVolume &volume);
        ImmersedColumnPlan Placed(Runtime::ExecutionContext context) const;
    };

    class ImmersedColumnWorkspace
    {
        std::shared_ptr<const ImmersedColumnPlan> _plan;
        Runtime::Array<real> _means, _traces;
        std::optional<Runtime::TransferBinding> _binding;
        PerfectGas _gas;
        const Runtime::Array<real> &Evaluate(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                             const Runtime::TransferBinding &);

    public:
        /// Packed physical traction, heating, selection kind and height per site.
        Runtime::Array<real> values;
        ImmersedColumnWorkspace(std::shared_ptr<const ImmersedColumnPlan>, const PerfectGas &,
                                const Runtime::Array<real> &state, const Runtime::Array<real> &traces,
                                Runtime::TransferOptions options = {});
        const Runtime::Array<real> &Submit(Runtime::EagerEngine &, const Runtime::ExecutionStream &);
        /// Refresh the same station buffers from accepted means only when
        /// no corresponding spatial evaluation is available.
        void Refresh(Runtime::EagerEngine &, const Runtime::ExecutionStream &, const Runtime::Array<real> &,
                     Runtime::TransferOptions);
        const Runtime::Array<real> &Traces() const { return _traces; }
    };
}
