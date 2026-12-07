#pragma once

#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Config/IndexWidths.hpp"
#include "CFV/Plans/QuadratureLayout.hpp"

namespace DNDS::CFV
{
    /// Optional volume-rule payload requested during FV setup. Prefixes are
    /// cell-major, in element quadrature order. A full-local rule includes the
    /// owned prefix unchanged; consumers need not create another prefix.
    struct CellQuadratureRequest
    {
        int order = 1;
        bool fullLocal = false;
        bool coordinates = true;
        bool weights = true;
    };

    class CellQuadrature
    {
        QuadratureLayout _offsets;
        Runtime::Array<real> _points{Runtime::RowLayout::Dense(0, 3)};
        Runtime::Array<real> _weights{Runtime::RowLayout::Dense(0, 1)};
        CellQuadratureRequest _request;
        friend class FiniteVolumePlan;

    public:
        int Order() const { return _request.order; }
        bool FullLocal() const { return _request.fullLocal; }
        const Runtime::Array<LocalIndex> &Offsets() const { return _offsets; }
        const QuadratureLayout &PointLayout() const { return _offsets; }
        const Runtime::Array<real> &Points() const { return _points; }
        const Runtime::Array<real> &Weights() const { return _weights; }
        CellQuadrature Placed(Runtime::Device device, Runtime::ExecutionContext context) const;
    };
}
