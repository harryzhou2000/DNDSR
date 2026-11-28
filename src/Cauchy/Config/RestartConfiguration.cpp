#include "Cauchy/Config/SimulationConfig.hpp"
#include <functional>
#include <set>

namespace DNDS::Cauchy
{
    namespace
    {
        void Defaults(Json &value, const Json &defaults)
        {
            if (!value.is_object() || !defaults.is_object())
                return;
            for (const auto &[key, child] : defaults.items())
                if (!value.contains(key))
                    value[key] = child;
                else
                    Defaults(value[key], child);
        }
        bool Under(const std::string &path, const std::string &parent)
        {
            return path == parent || path.compare(0, parent.size() + 1, parent + "/") == 0;
        }
        std::string Escape(const std::string &key)
        {
            std::string out;
            for (const auto c : key)
                out += c == '~' ? "~0" : c == '/' ? "~1"
                                                  : std::string(1, c);
            return out;
        }
    }
    Json NormalizeRestartConfiguration(Json root)
    {
        if (!root.is_object() || !root.contains("domains"))
            return root;
        if (root.contains("output") && !root.at("output").contains("hdfChunkSize") &&
            root.at("output").value("hdfDeflateLevel", 0) > 0)
            root["output"]["hdfChunkSize"] = OutputSettings::compressedVisualizationChunkRows;
        Defaults(root, Json{{"time", TimeSettings{}}, {"output", OutputSettings{}}, {"restart", RestartSettings{}}});
        for (auto &domain : root["domains"])
        {
            auto &s = domain.at("settings");
            if (s.contains("numerics") && s["numerics"].contains("riemann"))
                for (const auto &[oldKey, key] : RiemannSettings::pressureRatioAliases)
                    if (s["numerics"]["riemann"].contains(oldKey))
                    {
                        auto &r = s["numerics"]["riemann"];
                        DNDS_check_throw_info(!r.contains(key) || r.at(key) == r.at(oldKey), "checkpoint pressure-ratio aliases conflict");
                        auto savedValue = r.at(oldKey);
                        r.erase(oldKey);
                        r[key] = std::move(savedValue);
                    }
            Defaults(s, Json(DomainSettings{}));
            for (auto &bc : s["boundaries"])
                Defaults(bc, Json(BoundarySettings{}));
            // Historical numbered selectors and current named enums agree.
            s["equation"]["rans"]["desMode"] = s["equation"]["rans"]["desMode"].get<Physics::RANS::SAHybridMode>();
            s["numerics"]["riemann"]["dissipationMode"] = s["numerics"]["riemann"]["dissipationMode"].get<Riemann::DissipationMode>();
        }
        return root;
    }
    Json SelectRestartConfiguration(const Json &current, const Json &saved)
    {
        auto result = NormalizeRestartConfiguration(current);
        const auto old = NormalizeRestartConfiguration(saved);
        DNDS_check_throw_info(result.contains("domains") && old.contains("domains") && result["domains"].size() == old["domains"].size(),
                              "restart domain count differs");
        const auto selection = result.at("restart").get<RestartSettings>();
        DNDS_check_throw_info(selection.defaultPolicy != RestartConfigPolicy::Unknown, "unknown restart default policy");
        for (const auto &[path, policy] : selection.policies)
            DNDS_check_throw_info(!path.empty() && path[0] == '/' && policy != RestartConfigPolicy::Unknown,
                                  "invalid restart policy pointer or value: " + path);
        std::set<std::string> used;
        std::function<void(Json &, const Json &, const std::string &)> apply;
        apply = [&](Json &now, const Json &previous, const std::string &path)
        {
            if (Under(path, "/output/prefix") || Under(path, "/output/control"))
                return;
            auto policy = selection.defaultPolicy;
            size_t longest = 0;
            for (const auto &[parent, choice] : selection.policies)
                if (Under(path, parent))
                {
                    used.insert(parent);
                    if (parent.size() > longest)
                    {
                        longest = parent.size();
                        policy = choice;
                    }
                }
            if (now.is_object() && previous.is_object())
            {
                std::set<std::string> keys;
                for (const auto &[key, value] : now.items())
                    keys.insert(key);
                for (const auto &[key, value] : previous.items())
                    keys.insert(key);
                for (const auto &key : keys)
                {
                    // Dynamic maps (e.g. boundary IDs) may have different keys.
                    // A missing entry is distinct from an explicitly null value.
                    const Json absent(Json::value_t::discarded);
                    Json child = now.contains(key) ? now.at(key) : absent;
                    apply(child, previous.contains(key) ? previous.at(key) : absent, path + "/" + Escape(key));
                    if (child.is_discarded())
                        now.erase(key);
                    else
                        now[key] = std::move(child);
                }
            }
            else if (policy == RestartConfigPolicy::FromCheckpoint)
                now = previous;
            else if (policy == RestartConfigPolicy::CheckConsistency)
                DNDS_check_throw_info(nlohmann::json(now) == nlohmann::json(previous), "restart config mismatch at " + path);
        };
        for (const auto *section : {"time", "output"})
            apply(result[section], old.at(section), std::string("/") + section);
        for (size_t d = 0; d < result["domains"].size(); ++d)
        {
            auto &domain = result["domains"][d];
            const auto &before = old["domains"][d];
            DNDS_check_throw_info(domain.at("name") == before.at("name"), "restart domain names/order differ");
            auto &settings = domain["settings"];
            for (auto &[key, value] : settings.items())
                if (key != "mesh" && key != "execution")
                    apply(value, before.at("settings").at(key), "/domains/" + std::to_string(d) + "/settings/" + Escape(key));
        }
        for (const auto &[path, policy] : selection.policies)
            DNDS_check_throw_info(used.count(path), "restart policy does not select a configurable field: " + path);
        return result;
    }
    SimulationConfig SimulationConfig::WithCheckpointConfiguration(const Json &saved, int simulationSize) const
    {
        const auto selected = SelectRestartConfiguration(Root(), saved);
        if (nlohmann::json(selected) == nlohmann::json(Root()))
            return *this;
        Json input{{"time", selected.at("time")}, {"output", selected.at("output")}, {"restart", selected.at("restart")}, {"domains", Json::array()}};
        if (selected.contains("interfaces"))
            input["interfaces"] = selected.at("interfaces");
        for (const auto &domain : selected.at("domains"))
            input["domains"].push_back({{"name", domain.at("name")}, {"ranks", domain.at("ranks")}, {"overrides", domain.at("settings")}});
        return Resolve(input, simulationSize);
    }
}
