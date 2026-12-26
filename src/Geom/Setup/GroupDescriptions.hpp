#pragma once

#include "DNDS/MPI/MPI.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace DNDS::Geom::Setup
{
    struct GroupDescription
    {
        // An absent rank leaves the slot empty. The membership map and order
        // must have been established before calling AgreeGroupDescriptions.
        int members = 0;
        bool leader = false;
        std::string bytes;
    };

    /// Check one exact, variable-length description per ordered group. Each
    /// group leader supplies its bytes. Nonmembers contribute identities and
    /// compare no payload. This is only for bounded preparation metadata.
    /// Every control rank must have the same previously agreed slot count.
    inline void AgreeGroupDescriptions(const MPIInfo &control, const std::vector<GroupDescription> &groups)
    {
        if (groups.empty())
            return;
        std::vector<index> header;
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(groups.size()<=size_t(std::numeric_limits<int>::max()/4),"too many mesh groups");
            header.resize(4*groups.size());
            for(size_t i=0;i<groups.size();++i)
            {
                const auto &g=groups[i];
                DNDS_check_throw_info(g.members>=0 && g.members<=control.size && (!g.leader || g.members) &&
                    g.bytes.size()<=size_t(std::numeric_limits<int>::max()),"invalid mesh group description");
                header[4*i]=g.members!=0;
                header[4*i+1]=g.leader;
                header[4*i+2]=g.leader?g.members:0;
                header[4*i+3]=g.leader?index(g.bytes.size()):0;
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{header.data(), header.size()}, control.comm);
        std::vector<unsigned char> canonical;
        MPI::LocalStage(control, [&]
                        {
            size_t total=0;
            for(size_t i=0;i<groups.size();++i)
            {
                const auto *row=header.data()+4*i;
                DNDS_check_throw_info(row[0]==row[2] && row[1]==int(row[0]!=0) &&
                    (!groups[i].members || (groups[i].members==row[2] && index(groups[i].bytes.size())==row[3])),
                    "incomplete group membership or description length mismatch");
                DNDS_check_throw_info(row[3]<=std::numeric_limits<int>::max()-index(total),"mesh group descriptions exceed MPI count");
                total+=size_t(row[3]);
            }
            canonical.resize(total);
            size_t offset=0;
            for(size_t i=0;i<groups.size();++i)
            {
                const auto &g=groups[i];
                if(g.leader) std::copy(g.bytes.begin(),g.bytes.end(),canonical.begin()+offset);
                offset+=size_t(header[4*i+3]);
            } });
        if (canonical.empty())
            return;
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<unsigned char>{canonical.data(), canonical.size()}, control.comm);
        MPI::LocalStage(control, [&]
                        {
            size_t offset=0;
            for(size_t i=0;i<groups.size();++i)
            {
                const auto &g=groups[i];
                if(g.members)
                    DNDS_check_throw_info(std::equal(g.bytes.begin(),g.bytes.end(),canonical.begin()+offset,
                        [](unsigned char a,unsigned char b){return a==b;}),"mesh group descriptions differ");
                offset+=size_t(header[4*i+3]);
            } });
    }
}
