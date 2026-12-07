#include "CFV/Detail/ReconstructionData.hpp"
#include "Geom/Quadratures/Quadrature.hpp"

namespace DNDS::CFV
{
    void FiniteVolumePlan::PrepareCellQuadratures(Detail::FiniteVolumeData &data, const std::vector<CellQuadratureRequest> &requests, index firstCell)
    {
        namespace R = Runtime;
        std::map<int, CellQuadratureRequest> merged;
        for (const auto &request : requests)
        {
            DNDS_check_throw_info(request.order >= 1 && request.order <= Geom::Elem::INT_ORDER_MAX, "invalid FV volume quadrature order");
            auto [it, inserted] = merged.emplace(request.order, request);
            if (!inserted)
            {
                it->second.fullLocal |= request.fullLocal;
                it->second.coordinates |= request.coordinates;
                it->second.weights |= request.weights;
            }
        }
        if (merged.empty())
            return;
        const auto read = data.Unstructured().mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
        const auto mesh = read.HostView();
        const auto hostVolumes = data.Unstructured().cellVolume.GetDevice() == R::Device::Host() ? data.Unstructured().cellVolume : data.Unstructured().cellVolume.To(R::Device::Host());
        const auto volumeRead = hostVolumes.Read();
        const auto volumes = volumeRead.View<R::FixedRows<1>>();
        for (const auto &[order, wanted] : merged)
        {
            auto request = wanted;
            const auto previous = data.Unstructured().cellQuadratures.find(order);
            if (previous != data.Unstructured().cellQuadratures.end())
            {
                request.fullLocal |= previous->second._request.fullLocal;
                request.coordinates |= previous->second._request.coordinates;
                request.weights |= previous->second._request.weights;
                if (request.fullLocal == previous->second._request.fullLocal &&
                    request.coordinates == previous->second._request.coordinates && request.weights == previous->second._request.weights)
                    continue;
            }
            const bool sameRows = previous != data.Unstructured().cellQuadratures.end() && previous->second.FullLocal() == request.fullLocal;
            const bool fillPoints = request.coordinates && !(sameRows && previous->second._request.coordinates);
            const bool fillWeights = request.weights && !(sameRows && previous->second._request.weights);
            CellQuadrature result;
            result._request = request;
            const index rows = request.fullLocal ? data.cells.NumOwned() + data.cells.NumGhost() : data.cells.NumOwned();
            std::vector<LocalIndex> offsets(size_t(rows) + 1, 0);
            std::vector<int> preparedTypes;
            for (index cell = 0; cell < rows; ++cell)
            {
                const auto element = mesh.GetCellElement(cell);
                const Geom::Elem::Quadrature rule(element, order);
                offsets[cell + 1] = IndexBounds::Add<LocalIndex>(offsets[cell], rule.GetNumPoints(), "FV cell quadrature prefix");
                if (std::find(preparedTypes.begin(), preparedTypes.end(), int(element.type)) == preparedTypes.end())
                {
                    for (int q = 0; q < rule.GetNumPoints(); ++q)
                        (void)Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, q);
                    preparedTypes.push_back(int(element.type));
                }
            }
            result._offsets = R::Array<LocalIndex>(R::RowLayout::Dense(rows + 1, 1));
            if (fillPoints)
                result._points = R::Array<real>(R::RowLayout::Dense(offsets.back(), 3));
            if (fillWeights)
                result._weights = R::Array<real>(R::RowLayout::Dense(offsets.back(), 1));
            {
                auto offsetWrite = result._offsets.Write();
                std::copy(offsets.begin(), offsets.end(), offsetWrite.View().data);
                auto pointWrite = result._points.Write(), weightWrite = result._weights.Write();
                const auto points = pointWrite.View<R::FixedRows<3>>();
                const auto weights = weightWrite.View<R::FixedRows<1>>();
                OMP::ForSetupRows(firstCell, rows, [&](index cell)
                                  {
                    Geom::tSmallCoords coordinates;
                    mesh.GetCoordsOnCell(cell, coordinates);
                    const auto element = mesh.GetCellElement(cell);
                    const Geom::Elem::Quadrature rule(element, order);
                    for (int q = 0; q < rule.GetNumPoints(); ++q)
                    {
                        const index row = offsets[cell] + q;
                        const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, q);
                        if (fillPoints)
                        {
                            const auto point = Geom::Elem::PPhysicsCoordD01Nj(coordinates, shape);
                            for (int d = 0; d < 3; ++d)
                                points(row, d) = point[d];
                        }
                        if (fillWeights)
                            weights(row, 0) = order == 1 ? volumes(cell, 0) :
                                Geom::Elem::CellJacobianDet(mesh.Dimension(), coordinates, shape) * rule.GetWeight(q);
                    } });
            }
            const auto prefix = "CFV/metrics/volumeQ" + std::to_string(order);
            result._offsets.SetName(prefix + "/offsets", DNDS_ALLOCATION_SITE());
            result._points.SetName(prefix + "/points", DNDS_ALLOCATION_SITE());
            result._weights.SetName(prefix + "/weights", DNDS_ALLOCATION_SITE());
            if (sameRows)
            {
                result._offsets = previous->second._offsets;
                if (!fillPoints)
                    result._points = previous->second._points;
                if (!fillWeights)
                    result._weights = previous->second._weights;
            }
            data.Unstructured().cellQuadratures.insert_or_assign(order, std::move(result));
        }
    }
    CellQuadrature CellQuadrature::Placed(Runtime::Device device, Runtime::ExecutionContext context) const
    {
        auto result = *this;
        result._offsets = _offsets.To(device, context);
        result._points = _points.To(device, context);
        result._weights = _weights.To(device, context);
        const auto prefix = "CFV/metrics/volumeQ" + std::to_string(Order());
        result._offsets.SetName(prefix + "/offsets", DNDS_ALLOCATION_SITE());
        result._points.SetName(prefix + "/points", DNDS_ALLOCATION_SITE());
        result._weights.SetName(prefix + "/weights", DNDS_ALLOCATION_SITE());
        return result;
    }
    const CellQuadrature &FiniteVolumePlan::VolumeQuadrature(int order) const
    {
        return _data->Unstructured().cellQuadratures.at(order);
    }
    FiniteVolumePlan FiniteVolumePlan::WithCellQuadratures(const std::vector<CellQuadratureRequest> &requests,
                                                           Runtime::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(context.device == Device(), "optional FV geometry context differs");
        auto data = std::make_shared<Detail::FiniteVolumeData>(*_data);
        PrepareCellQuadratures(*data, requests);
        for (auto &[order, rule] : data->Unstructured().cellQuadratures)
        {
            if (rule._offsets.Offsets().GetDevice() != Device())
                rule._offsets = rule._offsets.To(Device(), context);
            if (rule._points.GetDevice() != Device())
                rule._points = rule._points.To(Device(), context);
            if (rule._weights.GetDevice() != Device())
                rule._weights = rule._weights.To(Device(), context);
        }
        data->options.cellQuadratures.insert(data->options.cellQuadratures.end(), requests.begin(), requests.end());
        return FiniteVolumePlan(std::move(data));
    }
}
