#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"

namespace DNDS::Cauchy
{
    void FiniteVolume::Data::BuildSourceQuadrature()
    {
        quadrature.source = equation.HasRANS() ||
                            (settings.equation.source == "chemical" && equation.Mixture().SpeciesNumber() > 1);
        if (quadrature.source && reconstruction && !quadrature.volumeSampling)
            quadrature.volumeSampling.emplace(metrics, *reconstruction, settings.numerics.RHSIntegrationOrder(), equation.HasRANS() ? 1 : 0);
    }
}
