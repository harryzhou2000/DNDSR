#pragma once
#include "DNDS/Core/OptionalRef.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <cmath>
#include <cstring>
#include <optional>

namespace DNDS::Geom::DyadicTree
{
    enum class ConstructionMode : uint8_t
    {
        Adaptive,
        Always,
        Never
    };
    struct ConstructionPolicy
    {
        ConstructionMode mode = ConstructionMode::Adaptive;
        double imbalanceTolerance = .40;
        int eligibleRanks = 0;           ///< Zero selects the whole communicator. Otherwise a BG-first prefix.
        uint64_t maximumLocalLeaves = 0; ///< Per-publication bound, zero for unrestricted.
        bool NeedsCut(uint64_t peak, uint64_t ceiling) const
        {
            if (mode != ConstructionMode::Adaptive)
                return mode == ConstructionMode::Always;
            if (peak <= ceiling)
                return false;
            const auto excess = peak - ceiling;
            if (imbalanceTolerance == .4)
                return excess > 2 * (ceiling / 5) + (2 * (ceiling % 5)) / 5;
            return double(excess) / double(ceiling) > imbalanceTolerance;
        }
        template <class Tree>
        int Validate(const Tree &tree) const
        {
            uint64_t bits;
            static_assert(sizeof(bits) == sizeof(imbalanceTolerance));
            std::memcpy(&bits, &imbalanceTolerance, sizeof(bits));
            Setup::AgreeControl(tree.Context(), std::array<uint64_t, 4>{uint64_t(mode), bits, uint64_t(eligibleRanks), maximumLocalLeaves});
            const int owners = eligibleRanks ? eligibleRanks : tree.Size();
            tree.Context()->Preflight(owners > 0 && owners <= tree.Size() && (tree.Rank() < owners || !tree.OwnedCount()) &&
                                          mode <= ConstructionMode::Never && imbalanceTolerance >= 0 && std::isfinite(imbalanceTolerance) &&
                                          (!maximumLocalLeaves || uint64_t(tree.OwnedCount()) <= maximumLocalLeaves),
                                      "invalid construction policy, ineligible BG owner or initial storage limit exceeded");
            return owners;
        }
    };

    struct ConstructionRound
    {
        uint64_t input = 0, splits = 0, total = 0, peak = 0, ceiling = 0, postPeak = 0;
        int owners = 0;
        bool cut = false, precut = false;
        double migrationSeconds = 0;
        double PeakOverMean() const { return total ? double(peak) * owners / double(total) : 0; }
        double PeakOverCeiling() const { return ceiling ? double(peak) / double(ceiling) : 0; }
    };

    namespace ConstructionDetail
    {
        /// SFC edge at an integer global leaf ordinal. Repeated end cuts
        /// reserve no interval for ranks outside the BG communicator.
        template <class Tree>
        std::vector<uint64_t> Cuts(const Tree &tree, int owners, uint64_t total, OptionalRef<const std::vector<uint8_t>> marks = {})
        {
            const uint64_t extra = tree.Topology().ChildCount - 1;
            const uint64_t n = uint64_t(tree.OwnedCount()) + (marks ? extra * std::count(marks->begin(), marks->end(), uint8_t(1)) : 0);
            const auto counts = Setup::GatherRankMetadata(tree.Context(), std::array<uint64_t, 1>{n});
            std::vector<uint64_t> cuts;
            tree.Context()->LocalStage([&]
                                       {
                uint64_t first=0;
                for(int r=0;r<tree.Rank();++r)first+=counts[r][0];
                cuts.assign(size_t(tree.Size())+1,tree.Topology().RootEnd());
                cuts.front()=0;
                index row=0;
                uint64_t ordinal=first;
                for(int rank=1;rank<owners;++rank)
                {
                    const uint64_t target=(total/owners)*rank+std::min<uint64_t>(total%owners,rank);
                    if(target<first || target>=first+n) continue;
                    if(marks)
                    {
                        while(ordinal<target)
                        {
                            ordinal+=1+extra*(*marks)[row];
                            ++row;
                        }
                    }
                    else row=index(target-first);
                    cuts[rank]=row==tree.OwnedCount() ? tree.Directory().RankInterval(tree.Rank()).end :
                        tree.Codec().Interval(tree.OwnedNode(row)).begin;
                } });
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<uint64_t>{cuts.data(), cuts.size()}, tree.Context()->Communicator());
            return cuts;
        }
    }

    /// Shared by ordinary refinement, support-driven refinement and all
    /// balance repairs. Rebalance the children only after a successful split.
    template <class Tree>
    Tree ConstructionSplit(const Tree &input, const std::vector<uint8_t> &marks, const ConstructionPolicy &policy,
                           Setup::ExchangeCounters &migration, std::vector<ConstructionRound> &history)
    {
        const auto context = input.Context();
        const auto comm = context->Communicator();
        const int owners = policy.Validate(input);
        ConstructionRound report;
        report.owners = owners;
        const uint64_t extra = input.Topology().ChildCount - 1;
        const uint64_t local = uint64_t(input.OwnedCount());
        const uint64_t changed = std::count(marks.begin(), marks.end(), uint8_t(1));
        context->Preflight(marks.size() == local && std::all_of(marks.begin(), marks.end(), [](auto m)
                                                                { return m <= 1; }) &&
                               changed <= (UINT64_MAX - local) / extra,
                           "invalid construction refinement marks or overflow");
        const uint64_t predicted = local + extra * changed;
        if (input.Size() == 1)
        {
            if (!changed)
                return input;
            DNDS_check_throw_info(!policy.maximumLocalLeaves || predicted <= policy.maximumLocalLeaves,
                                  "construction memory budget cannot admit local split");
            report.input = local;
            report.splits = changed;
            report.total = report.ceiling = report.peak = report.postPeak = predicted;
            auto result = input.RefineOwned(marks);
            history.push_back(report);
            return result;
        }
        const auto counts = Setup::GatherRankMetadata(context, std::array<uint64_t, 2>{local, changed});
        for (const auto &part : counts)
        {
            DNDS_check_throw_info(part[0] <= UINT64_MAX - report.input && part[1] <= UINT64_MAX - report.splits,
                                  "construction split count overflow");
            report.input += part[0];
            report.splits += part[1];
            report.peak = std::max(report.peak, part[0] + extra * part[1]);
        }
        if (!report.splits)
            return input;
        DNDS_check_throw_info(report.splits <= (UINT64_MAX - report.input) / extra, "global construction count overflow");
        report.total = report.input + extra * report.splits;
        report.ceiling = report.total / owners + uint64_t(report.total % owners != 0);
        const auto limit = policy.maximumLocalLeaves;
        const bool pre = limit && report.peak > limit;
        context->Preflight(!pre || (policy.mode != ConstructionMode::Never && report.ceiling <= limit),
                           "construction memory budget cannot admit split");
        Tree source = input;
        std::vector<uint8_t> moved;
        if (pre)
        {
            const auto start = MPI_Wtime();
            auto cuts = ConstructionDetail::Cuts(input, owners, report.total, std::cref(marks));
            std::optional<Runtime::RowTransferPlan> route;
            source = input.Repartition(cuts, &route, &migration);
            report.precut = bool(route);
            if (route)
            {
                Runtime::Array<uint8_t> rows;
                context->LocalStage([&]
                                    { rows = Runtime::BuildArrayRows<uint8_t>(marks.size(), [](size_t)
                                                                              { return 1; }, [&](size_t i, auto dst)
                                                                              { dst[0] = marks[i]; }, 1); });
                const auto aligned = Setup::Transfer(*route, rows);
                context->LocalStage([&]
                                    {
                    auto read=aligned.Read();
                    moved.resize(aligned.RowCount());
                    for(size_t i=0;i<moved.size();++i)moved[i]=read.View()(i,0); });
            }
            const auto after = route ? moved.size() + extra * std::count(moved.begin(), moved.end(), uint8_t(1)) : predicted;
            context->Preflight(after <= limit, "indivisible parent families exceed construction memory limit");
            report.migrationSeconds += MPI_Wtime() - start;
        }
        auto result = source.RefineOwned(report.precut ? moved : marks);
        if (owners > 1 && (pre || policy.NeedsCut(report.peak, report.ceiling)))
        {
            const auto start = MPI_Wtime();
            auto cuts = ConstructionDetail::Cuts(result, owners, report.total);
            report.cut = cuts != result.Directory().Cuts();
            if (report.cut)
                result = result.Repartition(cuts, nullptr, &migration);
            report.migrationSeconds += MPI_Wtime() - start;
        }
        report.postPeak = MPI::AllreduceValue<MPI::Reduction::Max>(uint64_t(result.OwnedCount()), comm);
        context->Preflight((result.Rank() < owners || !result.OwnedCount()) && (!report.cut || report.postPeak <= report.ceiling) &&
                               (!limit || report.postPeak <= limit),
                           "invalid construction cut or BG ownership");
        context->LocalStage([&]
                            { history.push_back(report); });
        return result;
    }
}
