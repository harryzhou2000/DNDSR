#pragma once

#include "Cauchy/IO/PreparedCheckpoint.hpp"
#include <optional>
#include <vector>

namespace DNDS::Cauchy
{
    class Simulation;

    /// Foreground controller for accepted checkpoints. The returned slots
    /// follow simulation order on every rank. Nonmembers have no image.
    /// Supplying I/O contexts preserves the asynchronous writer's namespaces.
    class CheckpointBatch final
    {
        friend class Domain;
        struct Preparation;

    public:
        using Images = std::vector<std::optional<PreparedCheckpoint>>;
        using Contexts = std::vector<std::shared_ptr<Runtime::CommunicationContext>>;

        static Images Capture(const Simulation &, CheckpointPreparation, OutputStaging &,
                              const Contexts &io = {});
    };
}
