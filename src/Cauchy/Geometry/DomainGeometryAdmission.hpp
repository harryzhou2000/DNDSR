#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "DNDS/MPI/MPI.hpp"
#include <vector>

namespace DNDS::Cauchy
{
    class FiniteVolume;
    class EquationSystem;

    class PreparedDomainGeometry;

    /// The controller supplies one slot per domain in previously agreed
    /// placement order. A nonmember supplies an empty source.
    /// A masked domain may have empty owners, but must have positive global
    /// active volume. A fitted RANS domain needs nodal samples on every member.
    struct DomainActivityInput
    {
        OptionalRef<const PreparedDomainGeometry> source;
        bool rans = false;
        bool collectiveChecks = true;
    };
    /// The common return value requests the independent unstructured wall
    /// preparation phase. Fitted fields were already checked in this vote.
    bool AdmitDomainActivity(const MPIInfo &control, const std::vector<DomainActivityInput> &inputs);

    /// For a tree outside overset, validate the physical mask and ACM
    /// connected components. The overset controller checks its own graph.
    void ValidateIndependentGeometry(const FiniteVolume &, const EquationSystem &);

    /// Domain-level admission, before numerical state allocation. Standalone
    /// CFV plans may represent an empty active set; an evolving domain may not.
    /// Cartesian ACM components must either all have pressure anchors or form
    /// one closed component served by the existing scalar pressure gauge.
    void ValidateDomainGeometry(const FiniteVolume &finiteVolume, const EquationSystem &equation);
}
