#include "CartesianReconstructionBank.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include <map>
#include <set>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        template <int dim>
        uint32_t EncodeFace(const Math::CartesianStencilFace &face)
        {
            uint32_t mask = 0;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != face.axis)
                {
                    const bool positive = face.neighborLevel == 1 ? face.patchCenter[axis] > 0 : face.neighborLevel == -1 && face.neighborCenter[axis] > 0;
                    if (positive)
                        mask |= 1u << tangent;
                    ++tangent;
                }
            const uint32_t relation = face.role == Math::CartesianFaceRole::DomainBoundary ? 3u : uint32_t(face.neighborLevel + 1);
            return uint32_t(face.axis) | (uint32_t(face.side > 0) << 2) | (relation << 3) | (mask << 5) |
                   (uint32_t(face.role) << 7) | (uint32_t(face.boundaryClass) << 9);
        }

        template <int dim>
        Math::CartesianStencilFace TransformFace(Math::CartesianStencilFace face, const Math::CartesianAxisSymmetry<dim> &map)
        {
            const auto source = face;
            face.patchCenter = map.Apply(source.patchCenter);
            face.neighborCenter = map.Apply(source.neighborCenter);
            for (int axis = 0; axis < dim; ++axis)
                if (map.source[axis] == source.axis)
                {
                    face.axis = uint8_t(axis);
                    face.side = int8_t(map.sign[axis] * source.side);
                }
            return face;
        }

        template <int dim, class Rule, class Coupling>
        Math::SmallMatrix AssembleFace(const Math::CartesianStencilFace &face,
                                       const ReconstructionSettings &settings, Rule rule, Coupling coupling, index target,
                                       bool retainCoupling, const std::vector<std::array<real, 4>> &boundaryWeights)
        {
            const Math::TaylorBasis basis(dim, settings.maxOrder);
            const int modes = basis.Size() - 1;
            std::array<real, 20> moments{};
            for (int mode = 0; mode <= modes; ++mode)
                moments[mode] = Math::CartesianTaylorBasisParameters::MonomialMean(basis.MultiIndex(mode));
            Math::SmallMatrix A(modes, modes), left, right, weighted;
            A.setZero();
            {
                const bool boundary = face.role != Math::CartesianFaceRole::Interior;
                const real patchSide = std::ldexp(1., -int(face.patchLevel));
                const real area = dim == 2 ? patchSide : patchSide * patchSide;
                const real jacobian = std::ldexp(area, 1 - dim);
                Geom::tPoint neighborCenter = Geom::tPoint::Zero();
                for (int axis = 0; axis < dim; ++axis)
                    neighborCenter[axis] = .25 * face.neighborCenter[axis];
                const real neighborHalf = std::ldexp(.5, -int(face.neighborLevel));
                const real distance = boundary ? 1. : neighborCenter.norm();
                auto weights = Math::ReconstructionOrderWeights(settings.functional, dim, settings.maxOrder, area, distance, Geom::tPoint::Zero());
                if (boundary)
                    for (int order = 0; order <= settings.maxOrder; ++order)
                        weights[order] *= settings.bcWeight * boundaryWeights.at(face.boundaryClass - 1)[order];
                std::array<real, 20> diagonal{};
                Math::FunctionalWeights(diagonal.data(), dim, settings.maxOrder, distance * settings.functional.scaleMultiplier,
                                        weights.data(), settings.functional.dirWeightCombPowV);
                Math::SmallMatrix B(modes, modes);
                B.setZero();
                Eigen::VectorXd b = Eigen::VectorXd::Zero(modes);
                for (index q = 0; q < rule.RowCount(); ++q)
                {
                    Geom::tPoint point = Geom::tPoint::Zero();
                    int tangent = 0;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        point[axis] = .25 * face.patchCenter[axis];
                        if (axis != face.axis)
                            point[axis] += .5 * patchSide * rule(q, tangent++);
                    }
                    basis.Reconstruction(left, point, Geom::tPoint::Zero(), .5, moments, settings.maxOrder);
                    if (!boundary && retainCoupling)
                        basis.Reconstruction(right, point, neighborCenter, neighborHalf, moments, settings.maxOrder);
                    const real quadratureWeight = jacobian * rule(q, 3);
                    weighted = left;
                    for (int derivative = 0; derivative <= modes; ++derivative)
                        weighted.row(derivative) *= diagonal[derivative] * quadratureWeight;
                    A.noalias() += left.transpose() * weighted;
                    if (!boundary && retainCoupling)
                    {
                        b.noalias() += left.row(0).transpose() * (diagonal[0] * quadratureWeight);
                        B.noalias() += weighted.transpose() * right;
                    }
                }
                DNDS_check_throw_info(A.allFinite() && B.allFinite() && b.allFinite() && std::isfinite(diagonal[0] * jacobian),
                                      "Cartesian normalized reconstruction system is not finite");
                if (retainCoupling)
                {
                    for (int j = 0; j < modes; ++j)
                        for (int i = 0; i < modes; ++i)
                            coupling(target, i + modes * j) = B(i, j);
                    for (int i = 0; i < modes; ++i)
                        coupling(target, modes * modes + i) = b[i];
                    coupling(target, modes * modes + modes) = boundary ? diagonal[0] * jacobian : 0;
                }
            }
            return A;
        }

        template <int dim, class Secondary>
        void AssembleSecondary(const Math::CartesianStencilFace &face, const Math::TaylorBasisParameters &basis,
                               Secondary secondary, index target)
        {
            // Donor normalized coordinates are t + diag(scale) * xi_receiver.
            // Derivative/factorial scaling is the baseline secondary convention:
            // c_alpha = (s_receiver^|alpha| / alpha!) D^alpha p(c_receiver).
            // Subtracted cell means affect only the constant term, not this map.
            std::array<real, 3> translation{}, scale{1, 1, 1};
            const bool boundary = face.role != Math::CartesianFaceRole::Interior;
            if (boundary)
            {
                translation[face.axis] = 2 * face.side;
                scale[face.axis] = -1;
            }
            else
                for (int axis = 0; axis < dim; ++axis)
                {
                    scale[axis] = std::ldexp(1., face.neighborLevel);
                    translation[axis] = -.5 * scale[axis] * face.neighborCenter[axis];
                }
            const auto point = Math::TaylorPointEvaluation::FromNormalized(translation, 1.);
            const int modes = basis.size - 1;
            for (int row = 0; row < modes; ++row)
            {
                real factor = 1;
                for (int axis = 0; axis < dim; ++axis)
                    for (int exponent = 1; exponent <= basis.orders[row + 1][axis]; ++exponent)
                        factor *= scale[axis] / exponent;
                for (int column = 0; column < modes; ++column)
                {
                    const real value = factor * basis.Derivative(row + 1, column + 1, point);
                    DNDS_check_throw_info(std::isfinite(value), "Cartesian secondary transform is not finite");
                    secondary(target, row + modes * column) = value;
                }
            }
        }
    }

    template <int dim>
    struct CartesianReconstructionBank<dim>::State
    {
        R::Array<uint32_t> lookup;
        R::Array<int32_t> boundaryZones;
        R::Array<real> matrix, inverse, coupling, rule, secondary;
        Math::TaylorBasisParameters basis;
        std::array<real, 20> moments{};
        int modes = 0, degree = 0;
        bool hasMatrix = false, hasInverse = false, hasCoupling = false, hasSecondary = false, hasDiagnostics = false;
        index canonicalCount = 0, interactionCount = 0, spectrumCount = 0;
        unsigned height = 0;
        real rootSide = 0;
        const void *publicationIdentity = nullptr;
        const void *activityIdentity = nullptr;
    };

    template <int dim>
    CartesianReconstructionBank<dim> CartesianReconstructionBank<dim>::Build(
        const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
        const ReconstructionSettings &settings, const R::Array<real> &faceRule, bool secondary)
    {
        ReconstructionCapabilities capabilities;
        capabilities.wbap = secondary;
        return Build(mesh, settings, faceRule, capabilities);
    }

    template <int dim>
    CartesianReconstructionBank<dim> CartesianReconstructionBank<dim>::Build(
        const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh,
        const ReconstructionSettings &settings, const R::Array<real> &faceRule, const ReconstructionCapabilities &capabilities)
    {
        return Build(CartesianNumericalTopologyView<dim>::AllActiveGeometry(mesh), settings, faceRule, capabilities);
    }

    template <int dim>
    CartesianReconstructionBank<dim> CartesianReconstructionBank<dim>::Build(
        const CartesianNumericalTopologyView<dim> &topology,
        const ReconstructionSettings &settings, const R::Array<real> &faceRule, const ReconstructionCapabilities &capabilities,
        const std::vector<int> &mirrorZones)
    {
        const auto &mesh = topology.mesh;
        using View = CartesianReconstructionBankView<dim>;
        using Signature = typename View::Signature;
        using Key = std::array<uint32_t, View::KeyWidth>;
        using Functional = ReconstructionFunctionalSettings;
        const bool needInverse = capabilities.sweeps || capabilities.localPreconditioner;
        const bool needSpectrum = needInverse || capabilities.inverseDiagnostics;
        const bool needCoupling = capabilities.sweeps || capabilities.linearSystem;
        const bool needSystem = capabilities.linearSystem || needSpectrum;
        const bool needGeometry = needSystem || capabilities.wbap;
        topology.ValidateDevice(R::Device::Host());
        settings.Validate();
        DNDS_check_throw_info(settings.maxOrder >= 1 && settings.maxOrder <= 3 && !settings.HQMWeights &&
                                  settings.functional.geomWeightScheme == Functional::GeometricWeight::GWNone &&
                                  settings.functional.dirWeightScheme == Functional::DirectionalWeight::ManualDirWeight &&
                                  settings.functional.scaleType == Functional::LengthScale::BaryDiff,
                              "Cartesian reconstruction bank requires degree1..3/GWNone/manual weights/BaryDiff");
        DNDS_check_throw_info(faceRule.GetDevice() == R::Device::Host() && faceRule.Layout().Kind() == R::RowLayoutKind::Table &&
                                  faceRule.Layout().Width() == 4,
                              "Cartesian bank requires the shared host face rule");
        const Geom::Elem::Quadrature reference(Geom::Elem::Element{dim == 2 ? Geom::Elem::Line2 : Geom::Elem::Quad4}, settings.intOrder);
        DNDS_check_throw_info(faceRule.RowCount() == reference.GetNumPoints(), "Cartesian bank rule differs from configured quadrature");
        const auto ruleRead = faceRule.Read();
        const auto inputRule = ruleRead.View();
        for (index q = 0; q < inputRule.RowCount(); ++q)
        {
            const auto [point, weight] = reference.GetQuadraturePointInfo(int(q));
            for (int axis = 0; axis < 3; ++axis)
                DNDS_check_throw_info(inputRule(q, axis) == point[axis], "Cartesian bank requires the configured tensor-product reference rule");
            DNDS_check_throw_info(inputRule(q, 3) == weight && std::isfinite(weight), "Cartesian bank quadrature weight differs");
        }

        std::set<int32_t> zones;
        for (index cell = 0; needGeometry && cell < mesh.ownedCells; ++cell)
            if (topology.IsActive(cell))
            {
                const auto faces = topology.Faces(cell);
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                    if (topology.Other(cell, faces[slot], slot) == UnInitIndex)
                    {
                        const int32_t zone = topology.Zone(cell, faces[slot], slot);
                        const auto role = topology.Role(cell, faces[slot], slot);
                        using Kind = Geom::TreeOverset::ActiveFaceKind;
                        // Root label zero is a valid CFV packet label. Solver
                        // BC assignment is independent of this numerical plan.
                        DNDS_check_throw_info(((role == Kind::PhysicalBoundary && zone >= 0) ||
                                               (role == Kind::PhysicalSolid && zone > 0)) &&
                                                  !Geom::FaceIDIsPeriodic(zone),
                                              "Cartesian reconstruction requires nonnegative root labels and positive solid-wall labels");
                        zones.insert(zone);
                    }
            }
        std::map<std::pair<std::array<real, 4>, bool>, uint32_t> classes;
        std::vector<std::array<real, 4>> boundaryWeights;
        const bool defaultCompatibility = topology.implicitAllActive && settings.boundaryZoneWeights.empty() && mirrorZones.empty();
        R::Array<int32_t> zoneTable(R::RowLayout::Dense(defaultCompatibility ? 0 : zones.size(), 3));
        if (defaultCompatibility)
            boundaryWeights.push_back(settings.boundaryDerivativeWeights);
        else
        {
            auto write = zoneTable.Write();
            index row = 0;
            for (const auto zone : zones)
            {
                const auto override = settings.boundaryZoneWeights.find(zone);
                const auto weights = override == settings.boundaryZoneWeights.end() ? settings.boundaryDerivativeWeights : override->second;
                const bool mirror = std::find(mirrorZones.begin(), mirrorZones.end(), zone) != mirrorZones.end();
                const auto inserted = classes.emplace(std::make_pair(weights, mirror), uint32_t(boundaryWeights.size() + 1));
                if (inserted.second)
                    boundaryWeights.push_back(weights);
                DNDS_check_throw_info(boundaryWeights.size() <= Signature::MaxBoundaryClasses, "Cartesian reconstruction exceeds the finite BC palette");
                write.View()(row, 0) = zone;
                write.View()(row, 1) = int32_t(inserted.first->second);
                write.View()(row, 2) = mirror;
                ++row;
            }
        }
        const auto zoneRead = zoneTable.Read();
        View encoder;
        encoder.boundaryZones = zoneRead.View();
        encoder.activityIdentity = topology.implicitAllActive ? nullptr : topology.activeFaces.publicationIdentity;

        struct Requested
        {
            Signature signature;
            std::set<unsigned> levels;
            Math::CartesianAxisSymmetry<dim> symmetry;
            index canonical = -1;
        };
        std::map<Key, Requested> requested;
        for (index cell = 0; needGeometry && cell < mesh.ownedCells; ++cell)
        {
            if (!topology.IsActive(cell))
                continue;
            const auto key = mesh.CellKey(cell);
            const auto incidence = topology.Faces(cell);
            DNDS_check_throw_info(incidence.size() <= Signature::Capacity, "Cartesian cell exceeds bounded face count");
            std::array<Math::CartesianStencilFace, Signature::Capacity> faces;
            Key encoded{};
            encoded[0] = uint32_t(incidence.size());
            for (index slot = 0; slot < incidence.size(); ++slot)
            {
                const auto face = incidence[slot], other = topology.RawOther(cell, face, rowsize(slot));
                DNDS_check_throw_info(other == UnInitIndex || (other >= 0 && other < mesh.localCells), "Cartesian reconstruction lacks actual face closure");
                const bool rootBoundary = other == UnInitIndex;
                const bool boundary = topology.Other(cell, face, rowsize(slot)) == UnInitIndex;
                const auto role = rootBoundary ? Math::CartesianFaceRole::DomainBoundary : boundary ? Math::CartesianFaceRole::PhysicalSolid
                                                                                                    : Math::CartesianFaceRole::Interior;
                const std::optional<Geom::DyadicTree::DyadicNodeKey<dim>> neighbor = rootBoundary ? std::nullopt : std::make_optional(mesh.CellKey(other));
                faces[size_t(slot)] = Signature::FaceFromKeys(key, mesh.IntegrationFaceKey(face), neighbor,
                                                              role, boundary ? uint8_t(encoder.BoundaryClass(topology.Zone(cell, face, rowsize(slot)))) : 0, mesh.height);
                encoded[size_t(slot + 1)] = EncodeFace<dim>(faces[size_t(slot)]);
                DNDS_check_throw_info(encoded[size_t(slot + 1)] == encoder.FaceToken(topology, cell, face, rowsize(slot)), "Cartesian runtime/setup key derivation differs");
            }
            const auto signature = Signature::FromFaces(faces.data(), size_t(incidence.size()), unsigned(boundaryWeights.size()));
            std::sort(encoded.begin() + 1, encoded.begin() + 1 + incidence.size());
            auto inserted = requested.emplace(encoded, Requested{signature, {}, {}, -1});
            DNDS_check_throw_info(inserted.first->second.signature == signature, "Cartesian face-token encoding is not injective");
            inserted.first->second.levels.insert(key.level);
        }

        std::vector<Signature> canonical;
        std::map<Signature, index> canonicalIds;
        std::set<std::pair<index, unsigned>> systemLevels;
        std::map<std::pair<index, unsigned>, index> inverseIds;
        std::map<Math::CartesianStencilFace, index> interactionIds;
        for (auto &[key, entry] : requested)
        {
            const auto mapped = Math::CanonicalizeCartesianStencil(entry.signature, unsigned(boundaryWeights.size()));
            auto inserted = canonicalIds.emplace(mapped.signature, index(canonical.size()));
            if (inserted.second)
                canonical.push_back(mapped.signature);
            entry.canonical = inserted.first->second;
            entry.symmetry = mapped.toCanonical;
            if (needSystem)
                for (auto level : entry.levels)
                    systemLevels.emplace(entry.canonical, level);
            if (needSpectrum)
                for (auto level : entry.levels)
                    inverseIds.emplace(std::make_pair(entry.canonical, level), -1);
        }
        for (const auto &signature : canonical)
            for (unsigned face = 0; face < signature.size; ++face)
                interactionIds.emplace(signature.faces[face], -1);
        index interactionIndex = 0;
        for (auto &entry : interactionIds)
            entry.second = interactionIndex++;
        index inverseIndex = 0;
        for (auto &entry : inverseIds)
            entry.second = inverseIndex++;
        DNDS_check_throw_info(requested.size() < UINT32_MAX && canonical.size() < UINT32_MAX && inverseIds.size() < UINT32_MAX &&
                                  interactionIds.size() < UINT32_MAX,
                              "Cartesian shared bank index exceeds uint32");
        auto state = std::make_shared<State>();
        state->height = mesh.height;
        state->rootSide = mesh.root.side;
        state->publicationIdentity = mesh.publicationIdentity;
        state->activityIdentity = encoder.activityIdentity;
        state->boundaryZones = std::move(zoneTable);
        const Math::TaylorBasis basis(dim, settings.maxOrder);
        state->basis = basis.KernelParameters();
        state->modes = basis.Size() - 1;
        state->degree = settings.maxOrder;
        state->hasMatrix = capabilities.linearSystem;
        state->hasInverse = needInverse;
        state->hasCoupling = needCoupling;
        state->hasSecondary = capabilities.wbap;
        state->hasDiagnostics = capabilities.inverseDiagnostics;
        state->canonicalCount = index(canonical.size());
        state->interactionCount = index(interactionIds.size());
        state->spectrumCount = index(inverseIds.size());
        const int modes = state->modes;
        for (int mode = 0; mode <= modes; ++mode)
            state->moments[mode] = Math::CartesianTaylorBasisParameters::MonomialMean(basis.MultiIndex(mode));
        View layout;
        layout.modes = modes;
        layout.hasInverse = needInverse;
        layout.hasDiagnostics = capabilities.inverseDiagnostics;
        state->lookup = R::Array<uint32_t>(R::RowLayout::Dense(requested.size(), layout.InverseColumn() + (needSpectrum ? mesh.height + 1 : 0)));
        state->matrix = R::Array<real>(R::RowLayout::Dense(state->hasMatrix ? canonical.size() : 0, modes * modes));
        state->inverse = R::Array<real>(R::RowLayout::Dense(inverseIds.size(), layout.InverseWidth()));
        state->coupling = R::Array<real>(R::RowLayout::Dense(needCoupling ? interactionIds.size() : 0, layout.CouplingWidth()));
        state->secondary = R::Array<real>(R::RowLayout::Dense(capabilities.wbap ? interactionIds.size() : 0, modes * modes));
        state->rule = R::Array<real>(R::RowLayout::Dense(needCoupling ? faceRule.RowCount() : 0, 4));
        {
            auto write = state->rule.Write();
            const auto values = write.View();
            for (index q = 0; q < values.RowCount(); ++q)
                for (int column = 0; column < 4; ++column)
                    values(q, column) = inputRule(q, column);
        }
        {
            auto write = state->lookup.Write();
            const auto values = write.View();
            index row = 0;
            for (const auto &[key, entry] : requested)
            {
                std::fill(values[row].begin(), values[row].end(), 0);
                for (int column = 0; column < View::KeyWidth; ++column)
                    values(row, column) = key[column];
                values(row, View::CanonicalColumn) = uint32_t(entry.canonical);
                const auto modeMap = Math::MakeCartesianTaylorModeMap(entry.symmetry, settings.maxOrder);
                for (int mode = 0; mode < modes; ++mode)
                {
                    values(row, View::ModeColumn + mode) = uint32_t(modeMap.target[mode + 1] - 1);
                    values(row, layout.SignColumn() + mode) = modeMap.sign[mode + 1] > 0;
                }
                const auto &target = canonical[size_t(entry.canonical)];
                for (unsigned face = 0; face < entry.signature.size; ++face)
                {
                    const auto &source = entry.signature.faces[face];
                    const auto token = EncodeFace<dim>(source);
                    const auto ordinal = std::lower_bound(key.begin() + 1, key.begin() + 1 + key[0], token) - key.begin() - 1;
                    const auto transformed = TransformFace(source, entry.symmetry);
                    const auto canonicalFace = std::find(target.faces.begin(), target.faces.begin() + target.size, transformed) - target.faces.begin();
                    DNDS_check_throw_info(canonicalFace < target.size, "Cartesian canonical face map is incomplete");
                    values(row, layout.FaceColumn() + ordinal) = uint32_t(interactionIds.at(transformed));
                }
                if (needSpectrum)
                    for (auto level : entry.levels)
                        values(row, layout.InverseColumn() + level) = uint32_t(inverseIds.at({entry.canonical, level}) + 1);
                ++row;
            }
        }
        // Only finite-class setup scratch contains A when the published
        // capability does not use it. WBAP/sampling do not assemble systems.
        std::vector<Math::SmallMatrix> canonicalMatrices(needSystem ? canonical.size() : 0);
        {
            auto matrixWrite = state->matrix.Write(), couplingWrite = state->coupling.Write(), secondaryWrite = state->secondary.Write();
            const auto matrices = matrixWrite.View(), couplings = couplingWrite.View(), secondaries = secondaryWrite.View();
            // Setup scratch scales with the finite oriented interaction catalog,
            // not local cell count. Assemble each interaction only once.
            std::vector<Math::SmallMatrix> faceMatrices(needSystem ? interactionIds.size() : 0);
            for (const auto &[face, row] : interactionIds)
            {
                if (needSystem)
                    faceMatrices[size_t(row)] = AssembleFace<dim>(face, settings, inputRule, couplings, row, needCoupling, boundaryWeights);
                if (capabilities.wbap)
                    AssembleSecondary<dim>(face, state->basis, secondaries, row);
            }
            for (index row = 0; needSystem && row < index(canonical.size()); ++row)
            {
                Math::SmallMatrix A = Math::SmallMatrix::Zero(modes, modes);
                const auto &signature = canonical[size_t(row)];
                for (unsigned face = 0; face < signature.size; ++face)
                    A += faceMatrices[size_t(interactionIds.at(signature.faces[face]))];
                canonicalMatrices[size_t(row)] = A;
                if (state->hasMatrix)
                    for (int j = 0; j < modes; ++j)
                        for (int i = 0; i < modes; ++i)
                            matrices(row, i + modes * j) = A(i, j);
            }
        }
        if (needSystem)
        {
            // This validation is independent of inverse preparation. Raw-only
            // plans must also reject unrepresentable physical operators. Visit
            // each requested class/level, not one numerical record per cell.
            const auto couplingRead = state->coupling.Read();
            const auto couplings = couplingRead.View();
            for (const auto &[canonicalRow, level] : systemLevels)
            {
                const real side = std::ldexp(mesh.root.side, -int(level));
                const real measure = dim == 2 ? side : side * side;
                DNDS_check_throw_info(std::isfinite(measure) && measure > 0,
                                      "Cartesian reconstruction face scale is not representable");
                DNDS_check_throw_info((measure * canonicalMatrices[size_t(canonicalRow)]).allFinite(),
                                      "Cartesian physical reconstruction system is not finite");
                if (!needCoupling)
                    continue;
                const auto &signature = canonical[size_t(canonicalRow)];
                for (unsigned faceOrdinal = 0; faceOrdinal < signature.size; ++faceOrdinal)
                {
                    const auto &face = signature.faces[faceOrdinal];
                    const index row = interactionIds.at(face);
                    for (int column = 0; column < layout.CouplingWidth(); ++column)
                        DNDS_check_throw_info(std::isfinite(measure * couplings(row, column)),
                                              "Cartesian physical face coupling is not finite");
                    if (face.role == Math::CartesianFaceRole::Interior)
                        continue;
                    const real factor = measure * couplings(row, modes * modes + modes);
                    for (index q = 0; q < inputRule.RowCount(); ++q)
                    {
                        std::array<real, 3> coordinate{};
                        int tangent = 0;
                        for (int axis = 0; axis < dim; ++axis)
                        {
                            coordinate[axis] = .5 * face.patchCenter[axis];
                            if (axis != face.axis)
                                coordinate[axis] += std::ldexp(1., -int(face.patchLevel)) * inputRule(q, tangent++);
                        }
                        const auto point = Math::TaylorPointEvaluation::FromNormalized(coordinate, 1.);
                        for (int mode = 1; mode <= modes; ++mode)
                        {
                            const real value = state->basis.Derivative(0, mode, point) - state->moments[mode];
                            DNDS_check_throw_info(std::isfinite(factor * inputRule(q, 3) * value),
                                                  "Cartesian physical boundary injection is not finite");
                        }
                    }
                }
            }
        }
        {
            auto inverseWrite = state->inverse.Write();
            const auto inverses = inverseWrite.View();
            for (const auto &[key, row] : inverseIds)
            {
                const real side = std::ldexp(mesh.root.side, -int(key.second));
                const real measure = dim == 2 ? side : side * side;
                DNDS_check_throw_info(std::isfinite(measure) && measure > 0, "Cartesian reconstruction face scale is not representable");
                const Math::SmallMatrix A = measure * canonicalMatrices[size_t(key.first)];
                Math::SmallMatrix inverse;
                DNDS_check_throw_info(A.allFinite(), "Cartesian physical reconstruction system is not finite");
                const auto diagnostics = HardEigen::EigenSVDInverse(A, inverse, settings.svdTolerance, settings.svdAbsoluteTolerance);
                if (needInverse)
                    for (int j = 0; j < modes; ++j)
                        for (int i = 0; i < modes; ++i)
                            inverses(row, i + modes * j) = inverse(i, j);
                if (capabilities.inverseDiagnostics)
                {
                    const int column = layout.DiagnosticsColumn();
                    inverses(row, column) = real(diagnostics.rank);
                    inverses(row, column + 1) = diagnostics.rawCondition;
                    inverses(row, column + 2) = diagnostics.retainedCondition;
                    inverses(row, column + 3) = diagnostics.relativeCutoff;
                }
            }
        }
        if (needGeometry)
        {
            state->lookup.SetName("CFV/CartesianVR/rawLookup", DNDS_ALLOCATION_SITE());
            state->boundaryZones.SetName("CFV/CartesianVR/boundaryPalette", DNDS_ALLOCATION_SITE());
        }
        if (state->hasMatrix)
            state->matrix.SetName("CFV/CartesianVR/canonicalA", DNDS_ALLOCATION_SITE());
        if (needSpectrum)
            state->inverse.SetName(needInverse ? "CFV/CartesianVR/levelInverse" : "CFV/CartesianVR/levelSpectrum", DNDS_ALLOCATION_SITE());
        if (needCoupling)
        {
            state->coupling.SetName("CFV/CartesianVR/faceCoupling", DNDS_ALLOCATION_SITE());
            state->rule.SetName("CFV/CartesianVR/referenceRule", DNDS_ALLOCATION_SITE());
        }
        if (capabilities.wbap)
            state->secondary.SetName("CFV/CartesianVR/faceSecondary", DNDS_ALLOCATION_SITE());
        return CartesianReconstructionBank(std::move(state));
    }

    template <int dim>
    CartesianReconstructionBank<dim>::Read::Read(std::shared_ptr<const State> state, R::ExecutionContext context)
        : _state(std::move(state)), _lookup(_state->lookup.Read(context)), _boundaryZones(_state->boundaryZones.Read(context)), _matrix(_state->matrix.Read(context)),
          _inverse(_state->inverse.Read(context)), _coupling(_state->coupling.Read(context)), _rule(_state->rule.Read(context)),
          _secondary(_state->secondary.Read(context))
    {
        _view.lookup = _lookup.View();
        _view.boundaryZones = _boundaryZones.View();
        _view.matrix = _matrix.View();
        _view.inverse = _inverse.View();
        _view.coupling = _coupling.View();
        _view.rule = _rule.View();
        _view.secondary = _secondary.View();
        _view.basis = _state->basis;
        _view.moments = _state->moments;
        _view.modes = _state->modes;
        _view.degree = _state->degree;
        _view.hasMatrix = _state->hasMatrix;
        _view.hasInverse = _state->hasInverse;
        _view.hasCoupling = _state->hasCoupling;
        _view.hasSecondary = _state->hasSecondary;
        _view.hasDiagnostics = _state->hasDiagnostics;
        _view.canonicalCount = _state->canonicalCount;
        _view.interactionCount = _state->interactionCount;
        _view.spectrumCount = _state->spectrumCount;
        _view.height = _state->height;
        _view.rootSide = _state->rootSide;
        _view.publicationIdentity = _state->publicationIdentity;
        _view.activityIdentity = _state->activityIdentity;
        _view.ValidateDevice(context.device);
    }
    template <int dim>
    typename CartesianReconstructionBank<dim>::Read CartesianReconstructionBank<dim>::AcquireRead(R::ExecutionContext context) const
    {
        DNDS_check_throw_info(_state, "Cartesian reconstruction bank was moved");
        return Read(_state, context);
    }
    template <int dim>
    CartesianReconstructionBank<dim> CartesianReconstructionBank<dim>::Placed(R::Device device, R::ExecutionContext context) const
    {
        DNDS_check_throw_info(_state && context.device == device, "Cartesian bank placement context differs");
        if (Device() == device)
            return *this;
        auto target = std::make_shared<State>();
        target->lookup = _state->lookup.To(device, context);
        target->boundaryZones = _state->boundaryZones.To(device, context);
        target->matrix = _state->matrix.To(device, context);
        target->inverse = _state->inverse.To(device, context);
        target->coupling = _state->coupling.To(device, context);
        target->rule = _state->rule.To(device, context);
        target->secondary = _state->secondary.To(device, context);
        target->basis = _state->basis;
        target->moments = _state->moments;
        target->modes = _state->modes;
        target->degree = _state->degree;
        target->hasMatrix = _state->hasMatrix;
        target->hasInverse = _state->hasInverse;
        target->hasCoupling = _state->hasCoupling;
        target->hasSecondary = _state->hasSecondary;
        target->hasDiagnostics = _state->hasDiagnostics;
        target->canonicalCount = _state->canonicalCount;
        target->interactionCount = _state->interactionCount;
        target->spectrumCount = _state->spectrumCount;
        target->height = _state->height;
        target->rootSide = _state->rootSide;
        target->publicationIdentity = _state->publicationIdentity;
        target->activityIdentity = _state->activityIdentity;
        return CartesianReconstructionBank(std::move(target));
    }
    template <int dim>
    void CartesianReconstructionBank<dim>::ValidateFor(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh) const
    {
        DNDS_check_throw_info(_state && mesh.publicationIdentity == _state->publicationIdentity && mesh.height == _state->height &&
                                  mesh.root.side == _state->rootSide,
                              "Cartesian reconstruction bank belongs to another mesh publication/root scale");
    }
    template <int dim>
    void CartesianReconstructionBank<dim>::ValidateFor(const CartesianNumericalTopologyView<dim> &topology) const
    {
        ValidateFor(topology.mesh);
        DNDS_check_throw_info((topology.implicitAllActive ? nullptr : topology.activeFaces.publicationIdentity) == _state->activityIdentity,
                              "Cartesian reconstruction bank belongs to another active-domain publication");
    }
    template <int dim>
    R::Device CartesianReconstructionBank<dim>::Device() const { return _state->lookup.GetDevice(); }
    template <int dim>
    index CartesianReconstructionBank<dim>::RawCount() const { return _state->lookup.RowCount(); }
    template <int dim>
    index CartesianReconstructionBank<dim>::CanonicalCount() const { return _state->canonicalCount; }
    template <int dim>
    index CartesianReconstructionBank<dim>::InverseCount() const { return _state->hasInverse ? _state->spectrumCount : 0; }
    template <int dim>
    index CartesianReconstructionBank<dim>::SpectrumCount() const { return _state->spectrumCount; }
    template <int dim>
    index CartesianReconstructionBank<dim>::InteractionCount() const { return _state->interactionCount; }
    template <int dim>
    ReconstructionStorageReport CartesianReconstructionBank<dim>::StorageReport() const
    {
        ReconstructionStorageReport result;
        std::set<uint64_t> identities;
        const auto add = [&](const char *name, const auto &array)
        {
            using Value = typename std::decay_t<decltype(array)>::value_type;
            const uint64_t payload = uint64_t(array.RowCount()) * array.Layout().Width() * sizeof(Value);
            uint64_t allocation = 0;
            std::set<uint64_t> tableIds;
            array.SharedStorage()->VisitAllocations([&](uint64_t identity, size_t bytes, auto)
                                                    {
                if (tableIds.insert(identity).second) allocation += bytes;
                if (identities.insert(identity).second) result.retainedAllocationBytes += bytes; });
            result.tables.push_back({name, true, payload, allocation});
            result.retainedPayloadBytes += payload;
        };
        if (_state->hasMatrix || _state->hasInverse || _state->hasCoupling || _state->hasSecondary || _state->hasDiagnostics)
        {
            add("Cartesian/rawLookup", _state->lookup);
            if (_state->boundaryZones.RowCount())
                add("Cartesian/boundaryPalette", _state->boundaryZones);
        }
        if (_state->hasMatrix)
            add("Cartesian/canonicalA", _state->matrix);
        if (_state->hasInverse || _state->hasDiagnostics)
            add(_state->hasInverse ? "Cartesian/levelInverse" : "Cartesian/levelSpectrum", _state->inverse);
        if (_state->hasCoupling)
        {
            add("Cartesian/faceCoupling", _state->coupling);
            add("Cartesian/referenceRule", _state->rule);
        }
        if (_state->hasSecondary)
            add("Cartesian/faceSecondary", _state->secondary);
        // Standard-library unique-class scratch is not a Runtime allocation.
        result.preparationRuntimePeakBytes = result.retainedAllocationBytes;
        return result;
    }
    template class CartesianReconstructionBank<2>;
    template class CartesianReconstructionBank<3>;
}
