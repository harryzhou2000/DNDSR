#pragma once

#include "DNDS/MPI/ControlRanks.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include <climits>
#include <array>

namespace DNDS::Runtime
{
    /// Prepare policy aliases of existing contexts in one agreed slot order.
    /// Earlier work must be drained. A null slot excludes this rank. A member
    /// with zero owned rows still participates. No message namespace is
    /// created and every alias retains the original tag reservations.
    struct CommunicationPolicies
    {
        struct Setting
        {
            std::shared_ptr<CommunicationContext> context;
            bool collectivePreflight = true;
        };

        static std::vector<std::shared_ptr<CommunicationContext>> Prepare(
            const MPIInfo &control, const std::vector<Setting> &settings)
        {
            const int count = settings.size() <= size_t(INT_MAX) ? int(settings.size()) : -1;
            std::array<int, 2> extent{count, -count};
            MPI::AllreduceInPlace<MPI::Reduction::Min>(extent, control.comm);
            DNDS_check_throw_info(extent[0] >= 0 && extent[0] == -extent[1], "communication policy slot counts differ");
            std::vector<MPI::GroupDescription> descriptions;
            MPI::LocalStage(control, [&]
                            {
                descriptions.resize(settings.size());
                for (size_t i=0; i<settings.size(); ++i)
                {
                    const auto &entry=settings[i];
                    if (!entry.context) continue;
                    MPIInfo mpi(entry.context->Communicator());
                    auto &desc=descriptions[i];
                    desc.members=mpi.size;
                    desc.leader=mpi.rank==0;
                    desc.bytes=entry.collectivePreflight ? "checked/" : "local/";
                    for (auto rank:MPI::ControlRanks(mpi.comm,mpi.size,control.comm))
                        desc.bytes+=std::to_string(rank)+",";
                } });
            MPI::AgreeGroupDescriptions(control, descriptions);
            std::vector<std::shared_ptr<CommunicationContext>> result;
            MPI::LocalStage(control, [&]
                            {
                result.resize(settings.size());
                for(size_t i=0; i<settings.size(); ++i)
                    if (const auto &entry=settings[i]; entry.context)
                    {
                        auto alias=std::make_shared<CommunicationContext>(*entry.context);
                        alias->_collectivePreflight=entry.collectivePreflight;
                        result[i]=std::move(alias);
                    } });
            return result;
        }
    };
}
