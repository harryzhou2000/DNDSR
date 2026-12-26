#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::CFV::Detail
{
    /// Local marking only. The caller publishes the ghost flags on its
    /// cell route before wall-distance interpolation can read this pair.
    Runtime::ArrayPair<uint8_t> MarkFirstLayer(Geom::UnstructuredMesh &mesh, const std::function<bool(int)> &isWallZone);

    /// Unpublished unstructured metrics owned exclusively by setup.
    /// Keep the mutable data private until halos, factors and wall samples are ready.
    /// Reused or migrated plans already contain their factors.
    class CellSmoothScalePreparation final
    {
        ssp<Geom::UnstructuredMesh> _mesh;
        FiniteVolumeMetricOptions _options;
        OptionalRef<DerivedDataTransfer> _transition;
        OptionalRef<const FiniteVolumePlan> _import;
        OptionalRef<real> _seconds = nullptr;
        std::shared_ptr<FiniteVolumeData> _data;
        bool _ready = false;

    public:
        /// Describe the local input only. No communicator action or metric
        /// evaluation occurs until Finalize admits all participating groups.
        CellSmoothScalePreparation(ssp<Geom::UnstructuredMesh> mesh, FiniteVolumeMetricOptions options,
                                   OptionalRef<real> seconds = nullptr);
        /// Rebuild locally or register the accepted source rows for import.
        /// Members agree before entering the destination provider. The transfer
        /// and optional timing accumulator must live through Finalize.
        CellSmoothScalePreparation(const FiniteVolumePlan &source, DerivedDataTransfer &transfer,
                                   OptionalRef<real> seconds = nullptr, bool importOwned = false);
        CellSmoothScalePreparation(CellSmoothScalePreparation &&) = default;
        CellSmoothScalePreparation &operator=(CellSmoothScalePreparation &&) = default;

        /// All control ranks enter with the same ordered slots. Nonmembers
        /// leave a slot empty. Members with zero cells still supply a plan.
        /// Returns false on every rank if there were no candidates anywhere.
        static bool Finalize(const Runtime::CommunicationContext &control, Runtime::EagerEngine &engine,
                             const Runtime::ExecutionStream &communication,
                             std::vector<std::optional<CellSmoothScalePreparation>> &slots);
        FiniteVolumePlan Release() &&;
    };
}
