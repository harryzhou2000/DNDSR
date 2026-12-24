#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"

namespace DNDS::CFV
{
    FiniteVolumePlan FiniteVolumePlan::Redistribute(DerivedDataTransfer &transfer, DerivedDataPolicy policy) const
    {
        Validate();
        DNDS_check_throw_info(policy != DerivedDataPolicy::Unknown && IsCartesian() == transfer.IsCartesian(),
                              "FV redistribution geometry kind or policy differs");
        if (IsCartesian())
            return transfer.VisitCartesian([&](const auto &geometry) -> FiniteVolumePlan
                                           {
                constexpr int dim = std::decay_t<decltype(geometry)>::dimension;
                const auto *source = std::get_if<Detail::CartesianFiniteVolumeData<dim>>(&_data->payload);
                transfer.Cells().Context()->LocalStage([&]
                {
                    DNDS_check_throw_info(source, "Cartesian FV redistribution source dimension differs");
                    const auto &leaves = source->projected.LeafSpace();
                    DNDS_check_throw_info(leaves.Cells().SameOrder(geometry.sourceSpace.Cells()) &&
                        leaves.Mesh().Publication() == geometry.sourceSpace.Mesh().Publication() &&
                        source->solid.Publication() == geometry.sourceSolid.Publication() &&
                        geometry.sourceNumbering && Cells().NumOwned() == geometry.sourceNumbering->Cells().NumOwned(),
                        "Cartesian FV redistribution source geometry or activity differs");
                    DNDS_check_throw_info(_data->options.cartesianNumbering &&
                        _data->options.cartesianNumbering->Leaves().SameOrder(geometry.sourceNumbering->Leaves()),
                        "Cartesian FV redistribution source numbering differs");
                    for (index leaf = 0; leaf < geometry.sourceNumbering->Leaves().NumOwned() + geometry.sourceNumbering->Leaves().NumGhost(); ++leaf)
                        DNDS_check_throw_info(_data->options.cartesianNumbering->LeafToCell(leaf) == geometry.sourceNumbering->LeafToCell(leaf),
                                              "Cartesian FV redistribution source support differs");
                });
                transfer.Record("CFV/Cartesian/metrics", 0, false, "arithmetic geometry with destination topology and shared rules");
                auto options = _data->options;
                options.cartesianNumbering = geometry.destinationNumbering;
                return ConstructMetrics(geometry.destinationSpace, geometry.destinationSolid, options); });
        DNDS_check_throw_info(transfer.Mesh().SourceMesh() == _data->Unstructured().mesh,
                              "FV migration source differs");
        return ConstructMetricsImpl(transfer.Mesh().DestinationMesh(), _data->options,
                                    policy == DerivedDataPolicy::Rebuild ? nullptr : this, &transfer);
    }
}
