#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <climits>

namespace DNDS::CFV::Detail
{
    // Only owned-cell scalars cross the controller. Pack the four
    // counters and rank histogram into the same integer sum. The winning
    // original cell ID depends on the maximum condition number.
    class InverseSummaries
    {
        using Summary = ReconstructionInverseDiagnostics;
        static constexpr size_t width = 4 + std::tuple_size_v<decltype(Summary::rankCounts)>;
        std::vector<Summary *> _local;
        std::vector<index> _counts, _winners;
        std::vector<real> _conditions;

    public:
        void Prepare(size_t size)
        {
            DNDS_check_throw_info(size <= size_t(INT_MAX) / width, "too many VR inverse diagnostic slots");
            _local.resize(size);
            _counts.resize(size * width);
            _winners.resize(size, INT64_MAX);
            _conditions.resize(size);
        }
        void Add(size_t slot, Summary &summary)
        {
            _local[slot] = &summary;
            auto *counts = _counts.data() + slot * width;
            counts[0] = summary.cells;
            counts[1] = summary.filteredCells;
            counts[2] = summary.discardedModes;
            counts[3] = summary.rankZeroCells;
            std::copy(summary.rankCounts.begin(), summary.rankCounts.end(), counts + 4);
            _conditions[slot] = summary.maxCondition;
        }
        void Reduce(MPI_Comm comm)
        {
            if (_local.empty())
                return;
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{_counts.data(), _counts.size()}, comm);
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{_conditions.data(), _conditions.size()}, comm);
            for (size_t i = 0; i < _local.size(); ++i)
                if (const auto *s = _local[i]; s && s->maxCondition == _conditions[i] && s->maxConditionCell != UnInitIndex)
                    _winners[i] = s->maxConditionCell;
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<index>{_winners.data(), _winners.size()}, comm);
            for (size_t i = 0; i < _local.size(); ++i)
                if (auto *s = _local[i])
                {
                    const auto *counts = _counts.data() + i * width;
                    *s = {counts[0], counts[1], counts[2], counts[3], _conditions[i], _winners[i] == INT64_MAX ? UnInitIndex : _winners[i], {}};
                    std::copy_n(counts + 4, s->rankCounts.size(), s->rankCounts.begin());
                }
        }
    };
}
