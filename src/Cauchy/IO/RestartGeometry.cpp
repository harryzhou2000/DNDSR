#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "DomainGeometryArchive.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <filesystem>

namespace DNDS::Cauchy
{
    Simulation::GeometryFactory Simulation::RestartGeometryFactory(
        const SimulationConfig &config, const std::string &path, MPI_Comm comm)
    {
        if (path.empty() || std::none_of(config.Domains().begin(), config.Domains().end(),
                                         [](const auto &domain)
                                         { return domain.settings.mesh.kind == "cartesian"; }))
            return {};
        const auto control = std::make_shared<Runtime::CommunicationContext>(comm);
        Geom::Setup::AgreeControl(control, path);
        control->LocalStage([&]
                            { DNDS_check_throw_info(std::filesystem::is_regular_file(path), "checkpoint geometry source does not exist: " + path); });
        auto serializer = std::make_shared<Serializer::SerializerH5>(MPIInfo(comm));
        serializer->OpenFile(path, true);
        const auto entries = serializer->ListCurrentPath();
        std::vector<std::string> paths(config.Domains().size());
        if (entries.count("cauchy_format"))
        {
            control->LocalStage([&]
                                {
                DNDS_check_throw_info(paths.size() == 1, "single-domain checkpoint cannot supply multi-domain geometry");
                paths[0] = path; });
        }
        else
        {
            control->LocalStage([&]
                                { DNDS_check_throw_info(entries.count("cauchy_simulation_format") && entries.count("domains_json"),
                                                        "checkpoint lacks a domain geometry manifest"); });
            std::string encoded;
            serializer->ReadString("domains_json", encoded);
            control->LocalStage([&]
                                {
                const auto domains = Json::parse(encoded);
                DNDS_check_throw_info(domains.is_array() && domains.size() == paths.size(), "checkpoint geometry domain count differs");
                for (size_t domain = 0; domain < paths.size(); ++domain)
                {
                    DNDS_check_throw_info(domains.at(domain).at("name") == config.Domains()[domain].placement.name,
                                          "checkpoint geometry domain name/order differs");
                    paths[domain] = (std::filesystem::path(path).parent_path() /
                                     domains.at(domain).at("file").get<std::string>()).string();
                } });
        }
        serializer->CloseFile();
        return [paths = std::move(paths)](index id, const DomainConfig &domain, const MPIInfo &mpi)
        {
            const auto context = std::make_shared<Runtime::CommunicationContext>(mpi.comm);
            if (domain.settings.mesh.kind == "cartesian")
            {
                context->LocalStage([&]
                                    { DNDS_check_throw_info(id >= 0 && size_t(id) < paths.size() &&
                                                                std::filesystem::is_regular_file(paths[size_t(id)]),
                                                            "missing domain checkpoint geometry source"); });
                auto input = std::make_shared<Serializer::SerializerH5>(mpi);
                input->OpenFile(paths[size_t(id)], true);
                const auto sections = input->ListCurrentPath();
                context->LocalStage([&]
                                    { DNDS_check_throw_info(bool(sections.count("cartesian_tree")) == bool(sections.count("cartesian_solid")),
                                                            "incomplete Cartesian checkpoint geometry"); });
                if (sections.count("cartesian_tree"))
                {
                    auto geometry = DomainGeometryArchive::ReadCartesian(domain.settings.mesh.dimension,
                                                                         context->WithPreflight(domain.settings.implicit.collectiveChecks), input);
                    input->CloseFile();
                    return geometry;
                }
                input->CloseFile();
            }
            DomainSetupTimings timings;
            return ReadDomainGeometry(domain, mpi, context, timings, {});
        };
    }
}
