#include "CFV/Plans/CellPolynomialSampling.hpp"
#include "DNDS/Core/OMP.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "Geom/Quadratures/Quadrature.hpp"

namespace DNDS::CFV
{
    CellPolynomialSampling::CellPolynomialSampling(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction, int order, int derivativeOrder,
                                                   const CellPolynomialSampling *source, DerivedDataTransfer *transfer)
        : _metrics(std::move(metrics)), _reconstruction(std::move(reconstruction)), _order(order), _cachedDerivatives(0)
    {
        namespace R = Runtime;
        const auto &settings = _reconstruction.Settings();
        // A partial cache would require direct geometry as well. Volume source
        // and PP consume a fixed derivative order: either retain that complete
        // cache or evaluate all requested derivatives directly.
        if (!settings.cacheDiffBase || settings.cacheDiffBaseOrder < derivativeOrder)
            return;
        const Math::TaylorBasis polynomial(_metrics.Dimension(), settings.maxOrder);
        _cachedDerivatives = polynomial.DerivativeNumber(derivativeOrder);
        const auto &rule = _metrics.VolumeQuadrature(order);
        const auto offsetRead = rule.Offsets().Read();
        const auto pointRead = rule.Points().Read();
        const auto offsets = offsetRead.View<R::FixedRows<1>>();
        const auto points = pointRead.View<R::FixedRows<3>>();
        const auto geometry = _metrics.AcquireRead();
        const auto metric = geometry.HostView();
        const auto momentRead = _reconstruction.SamplingMoments().Read();
        const auto moments = momentRead.View<R::TableRows>();
        _basis = R::Array<real>(R::RowLayout::Dense(offsets(_metrics.NumCell(), 0),
                                                    index(_reconstruction.NRecDOF()) * _cachedDerivatives));
        _basis.SetName("CFV/sampling/volumeQ" + std::to_string(order) + "/basis", DNDS_ALLOCATION_SITE());
        if (source)
        {
            DNDS_check_throw_info(transfer && source->_order == order && source->_cachedDerivatives == _cachedDerivatives &&
                                      source->_reconstruction.NRecDOF() == _reconstruction.NRecDOF(),
                                  "volume basis migration changed its polynomial or quadrature rule");
            const auto old = source->_metrics.VolumeQuadrature(order).Offsets().To(R::Device::Host());
            const auto read = old.Read();
            std::vector<index> prefix(size_t(source->_metrics.NumCell()) + 1);
            for (index i = 0; i < index(prefix.size()); ++i)
                prefix[i] = read.View()(i, 0);
            const auto &route = transfer->CellChildren("FV/volumeQ" + std::to_string(order), std::move(prefix));
            route.Copy(source->_basis, _basis, _basis.Layout().Width());
            transfer->Record("CFV/sampling/volumeBasis", IndexBounds::Multiply<uint64_t>(_basis.RowCount(), IndexBounds::Multiply<uint64_t>(_basis.Layout().Width(), sizeof(real), "volume basis row bytes"), "volume basis bytes"), true);
            return;
        }
        const auto meshRead = _metrics.AcquireMeshRead();
        const auto mesh = meshRead.HostView();
        auto write = _basis.Write();
        const auto values = write.View<R::TableRows>();
        OMP::ForSetupRows(0, _metrics.NumCell(), [&](index cell)
                          {
            Math::SmallMatrix basis;
            Geom::tSmallCoords coordinates;
            if (!points.RowCount()) mesh.GetCoordsOnCell(cell, coordinates);
            const auto element = mesh.GetCellElement(cell);
            for (index q = offsets(cell, 0); q < offsets(cell + 1, 0); ++q)
            {
                const Geom::tPoint point = points.RowCount() ? Geom::tPoint{points(q, 0), points(q, 1), points(q, 2)} :
                    Geom::Elem::PPhysicsCoordD01Nj(coordinates, Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, int(q - offsets(cell, 0))));
                polynomial.Reconstruction(basis, point,
                                          metric.GetCellCent(cell), metric.GetCellScale(cell), moments[cell], derivativeOrder);
                for (int mode = 0; mode < _reconstruction.NRecDOF(); ++mode)
                    for (int d = 0; d < _cachedDerivatives; ++d)
                        values(q, mode * _cachedDerivatives + d) = basis(d, mode);
            } });
        _basis.SetName("CFV/sampling/volumeQ" + std::to_string(order) + "/basis", DNDS_ALLOCATION_SITE());
    }
    CellPolynomialSampling CellPolynomialSampling::Placed(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction, Runtime::ExecutionContext context) const
    {
        auto result = *this;
        result._metrics = std::move(metrics);
        result._reconstruction = std::move(reconstruction);
        result._basis = _basis.To(context.device, context);
        result._empty = _empty.To(context.device, context);
        result._basis.SetName("CFV/sampling/volumeQ" + std::to_string(_order) + "/basis", DNDS_ALLOCATION_SITE());
        return result;
    }
}
