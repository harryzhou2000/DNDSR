#pragma once

#include "DNDS/Core/Defines.hpp"
#include <set>

namespace DNDS::Cauchy::WallModel
{
    // Match the historical sparse mixed closure: keep the near-wall
    // stations, then prefer real adjacent pairs in uncovered log-height
    // intervals. A singleton remains usable by the equilibrium closure.
    template <class Station>
    inline void SelectStations(std::vector<Station> &stations, int budget)
    {
        DNDS_check_throw_info(stations.size() <= size_t(INT32_MAX), "station range exceeds int32");
        const int n = int(stations.size());
        if (budget == 0 || n <= budget)
            return;
        std::vector<real> logHeight(n);
        for (int i = 0; i < n; ++i)
            logHeight[i] = std::log(stations[i].height);
        std::set<int> chosen;
        for (int i = 0; i < std::min(3, budget); ++i)
            chosen.insert(i);
        const auto distance = [&](real h)
        {
            real gap = std::numeric_limits<real>::infinity();
            for (int i : chosen)
                gap = std::min(gap, std::abs(h - logHeight[i]));
            return gap;
        };
        const auto pair = [&](int i)
        { return i + 1 < n && stations[i + 1].depth - stations[i].depth == 1; };
        while (int(chosen.size()) < budget)
        {
            int best = -1;
            real gap = -1;
            for (int i = 0; i + 1 < n; ++i)
            {
                const int needed = 2 - int(chosen.count(i) + chosen.count(i + 1));
                if (!pair(i) || !needed || int(chosen.size()) + needed > budget)
                    continue;
                const real d = distance(.5 * (logHeight[i] + logHeight[i + 1]));
                if (d > gap)
                {
                    gap = d;
                    best = i;
                }
            }
            if (best >= 0)
            {
                chosen.insert(best);
                chosen.insert(best + 1);
                continue;
            }
            for (int i = 0; i < n; ++i)
                if (!chosen.count(i) && distance(logHeight[i]) > gap)
                {
                    gap = distance(logHeight[i]);
                    best = i;
                }
            chosen.insert(best);
        }
        if (budget >= 2 && std::none_of(chosen.begin(), chosen.end(), [&](int i)
                                        { return pair(i) && chosen.count(i + 1); }))
            for (int i = 0; i + 1 < n; ++i)
                if (pair(i))
                {
                    chosen.erase(i);
                    chosen.erase(i + 1);
                    while (int(chosen.size()) > budget - 2)
                        chosen.erase(std::prev(chosen.end()));
                    chosen.insert(i);
                    chosen.insert(i + 1);
                    break;
                }
        int write = 0;
        for (int i : chosen)
            stations[write++] = stations[i];
        stations.resize(write);
    }

}
