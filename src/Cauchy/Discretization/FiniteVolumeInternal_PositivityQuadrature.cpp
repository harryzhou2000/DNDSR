#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"

namespace DNDS::Cauchy
{
    void FiniteVolume::Data::BuildPositivityQuadrature(bool limitedVR)
    {
        (void)limitedVR;
        if (!reconstruction || !settings.numerics.positivity)
            return;
        const auto meshRead = metrics.AcquireTopologyRead();
        const auto topology = meshRead.View();
        const auto metricRead = metrics.AcquireRead();
        const auto metric = metricRead.HostView();
        const int order = settings.numerics.RHSIntegrationOrder();
        const auto offsetRead = metrics.VolumeQuadrature(order).Offsets().Read();
        const auto offsets = offsetRead.View<Runtime::FixedRows<1>>();
        Detail::ModalPositivityQuadrature prepared;
        for (index cell = 0; cell < metrics.NumCell(); ++cell)
        {
            index points = offsets(cell + 1, 0) - offsets(cell, 0);
            for (const auto face : topology.CellFaces(cell))
                points = IndexBounds::Add<index>(points, metric.FaceQuadratureEnd(face) - metric.FaceQuadratureBegin(face), "Cauchy positivity queries per cell");
            prepared.rows = IndexBounds::Add<index>(prepared.rows, points, "Cauchy logical positivity queries");
            prepared.maximumCellPoints = std::max(prepared.maximumCellPoints, points);
        }
        maximumPositivityPoints = prepared.maximumCellPoints;
        if (!quadrature.volumeSampling)
            quadrature.volumeSampling.emplace(metrics, *reconstruction, order, 0);
        quadrature.positivity = prepared;
    }
}
