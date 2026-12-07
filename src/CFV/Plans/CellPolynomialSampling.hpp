#pragma once
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Math/TaylorBasis.hpp"

namespace DNDS::CFV
{
    /// Cell-major volume sampling. Geometry stays in FV and normalization in
    /// VR; only the optional polynomial cache belongs to this owner. No repeated
    /// cell IDs, output scatter, or second named geometry handles are stored.
    class CellPolynomialSampling
    {
        FiniteVolumePlan _metrics;
        VariationalReconstructionPlan _reconstruction;
        int _order, _cachedDerivatives;
        Runtime::Array<real> _basis{Runtime::RowLayout::Dense(0, 0)};
        Runtime::Array<real> _empty{Runtime::RowLayout::Dense(0, 3)};

    public:
        CellPolynomialSampling(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction, int order, int derivativeOrder,
                               const CellPolynomialSampling *source = nullptr, DerivedDataTransfer *transfer = nullptr);
        CellPolynomialSampling Placed(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction,
                                      Runtime::ExecutionContext context) const;
        void Validate() const
        {
            _metrics.Validate();
            _reconstruction.Validate();
        }
        int CachedDerivativeNumber() const { return _cachedDerivatives; }
        Math::TaylorBasisParameters BasisParameters() const
        {
            return Math::TaylorBasis(_metrics.Dimension(), _reconstruction.Settings().maxOrder).KernelParameters();
        }
        const Runtime::Array<real> &PointStorage() const { return _cachedDerivatives ? _empty : _metrics.VolumeQuadrature(_order).Points(); }
        const Runtime::Array<real> &BasisStorage() const { return _basis; }
        const Runtime::Array<real> &MomentStorage() const { return _cachedDerivatives ? _empty : _reconstruction.SamplingMoments(); }
        const Runtime::Array<real> &CellCenterStorage() const { return _cachedDerivatives ? _empty : _metrics.CellCenters(); }
        const Runtime::Array<real> &CellScaleStorage() const { return _cachedDerivatives ? _empty : _metrics.CellScales(); }
    };
}
