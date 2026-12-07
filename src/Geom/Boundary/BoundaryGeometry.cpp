#include "BoundaryGeometryData.hpp"
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include <cmath>
#include <set>

namespace DNDS::Geom
{
    BoundaryGeometry Detail::BoundaryGeometryBuilder::Publish(std::shared_ptr<BoundaryGeometryData> data)
    {
        DNDS_check_throw_info(data && (data->dimension == 2 || data->dimension == 3), "invalid boundary physical dimension");
        const index rows = data->records.RowCount();
        DNDS_check_throw_info(data->globalPrimitives >= rows && data->globalSourceElements >= 0 &&
                                  data->records.GetDevice() == Runtime::Device::Host() &&
                                  data->coordinates.GetDevice() == Runtime::Device::Host() && data->errors.GetDevice() == Runtime::Device::Host() &&
                                  data->records.Layout().Kind() == Runtime::RowLayoutKind::Table && data->records.Layout().Width() == 7 &&
                                  data->coordinates.Layout().Kind() == Runtime::RowLayoutKind::Table && data->coordinates.Layout().Width() == 3 * data->dimension &&
                                  data->errors.Layout().Kind() == Runtime::RowLayoutKind::Table && data->errors.Layout().Width() == 1 &&
                                  data->coordinates.RowCount() == rows && data->errors.RowCount() == rows,
                              "invalid boundary Runtime record shapes");
        data->recordRead.emplace(data->records.Read());
        data->coordinateRead.emplace(data->coordinates.Read());
        data->errorRead.emplace(data->errors.Read());
        const auto records = data->recordRead->View();
        const auto errors = data->errorRead->View();
        std::set<index> ids;
        for (index row = 0; row < rows; ++row)
        {
            DNDS_check_throw_info(records(row, 0) >= 0 && records(row, 0) < data->globalPrimitives && ids.insert(records(row, 0)).second,
                                  "duplicate or out-of-range boundary primitive ID");
            DNDS_check_throw_info(std::isfinite(errors(row, 0)) && errors(row, 0) >= 0, "invalid boundary representation error");
            const auto measure = ElementsGeometry::SurfaceSimplexMeasure(
                ElementsGeometry::P1GeometryView(data->dimension == 2 ? Elem::Line2 : Elem::Tri3,
                                                 data->coordinateRead->View()[row].data(), data->dimension));
            DNDS_check_throw_info(std::isfinite(measure.upper) && measure.upper > 0,
                                  "degenerate or unrepresentable boundary primitive measure");
        }
        return BoundaryGeometry(std::move(data));
    }

    int BoundaryGeometry::PhysicalDimension() const { return _data->dimension; }
    index BoundaryGeometry::Size() const { return _data->records.RowCount(); }
    index BoundaryGeometry::GlobalPrimitiveCount() const { return _data->globalPrimitives; }
    index BoundaryGeometry::GlobalSourceElementCount() const { return _data->globalSourceElements; }
    const std::vector<BoundaryLabel> &BoundaryGeometry::Labels() const { return _data->labels; }
    const std::vector<BoundaryBody> &BoundaryGeometry::Bodies() const { return _data->bodies; }
    BoundaryPrimitive BoundaryGeometry::Primitive(index row) const
    {
        DNDS_check_throw_info(row >= 0 && row < Size(), "boundary row outside snapshot");
        const auto values = _data->recordRead->View()[row];
        return {values[0], values[1], values[2], values[3], values[4], Elem::ElemType(values[5]), values[6]};
    }
    ElementGeometryView BoundaryGeometry::Geometry(index row) const
    {
        DNDS_check_throw_info(row >= 0 && row < Size(), "boundary row outside snapshot");
        return {_data->dimension == 2 ? Elem::Line2 : Elem::Tri3, _data->coordinateRead->View()[row].data(), _data->dimension};
    }
    real BoundaryGeometry::RepresentationError(index row) const
    {
        DNDS_check_throw_info(row >= 0 && row < Size(), "boundary row outside snapshot");
        return _data->errorRead->View()(row, 0);
    }
    const Runtime::Array<index> &BoundaryGeometry::Records() const { return _data->records; }
    const Runtime::Array<real> &BoundaryGeometry::Coordinates() const { return _data->coordinates; }
    const Runtime::Array<real> &BoundaryGeometry::RepresentationErrors() const { return _data->errors; }
    bool BoundaryGeometry::IsDistributed() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return bool(_data->distribution);
    }
    std::shared_ptr<const void> BoundaryGeometry::Publication() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return _data;
    }
    std::shared_ptr<Runtime::CommunicationContext> BoundaryGeometry::DistributionContext() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return _data->distribution;
    }
    void BoundaryGeometry::ValidateDistributedFor(const Runtime::CommunicationContext &context) const
    {
        DNDS_check_throw_info(_data && _data->distribution, "distributed boundary queries require collectively assigned owned rows, not serial or replicated input");
        int relation = MPI_UNEQUAL;
        DNDS_check_throw_info(MPI_Comm_compare(_data->distribution->Communicator(), context.Communicator(), &relation) == MPI_SUCCESS &&
                                  (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                              "boundary ownership context has different ranks or ordering");
    }
}
