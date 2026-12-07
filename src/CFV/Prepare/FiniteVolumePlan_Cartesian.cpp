#include "CFV/Detail/ReconstructionData.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <limits>

namespace DNDS::CFV
{
    namespace R = Runtime;
    namespace
    {
        R::Array<real> ReferenceRule(Geom::Elem::ElemType type, int order, const char *name)
        {
            const Geom::Elem::Quadrature quadrature(Geom::Elem::Element{type}, order);
            R::Array<real> result(R::RowLayout::Dense(quadrature.GetNumPoints(), 4));
            result.SetName(name, DNDS_ALLOCATION_SITE());
            auto write = result.Write();
            const auto values = write.View<R::FixedRows<4>>();
            for (index q = 0; q < quadrature.GetNumPoints(); ++q)
            {
                const auto [point, weight] = quadrature.GetQuadraturePointInfo(int(q));
                for (int axis = 0; axis < 3; ++axis)
                    values(q, axis) = point[axis];
                values(q, 3) = weight;
            }
            return result;
        }
        std::array<real, 2> RuleWeightRange(const R::Array<real> &rule)
        {
            const auto read = rule.Read();
            const auto values = read.View<R::FixedRows<4>>();
            std::array<real, 2> range{std::numeric_limits<real>::infinity(), 0};
            for (index q = 0; q < values.RowCount(); ++q)
            {
                const real weight = values(q, 3);
                DNDS_check_throw_info(std::isfinite(weight) && weight > 0, "Cartesian reference rule needs positive finite weights");
                range[0] = std::min(range[0], weight);
                range[1] = std::max(range[1], weight);
            }
            return range;
        }
        bool RepresentableWeights(real jacobian, const std::array<real, 2> &range)
        {
            return std::isfinite(jacobian) && jacobian > 0 && jacobian * range[0] > 0 &&
                   std::isfinite(jacobian * range[1]);
        }
        template <int dim>
        std::shared_ptr<Detail::FiniteVolumeData> CartesianMetrics(const Geom::Cartesian::CartesianCellSpace<dim> &space,
                                                                   const FiniteVolumeMetricOptions &options)
        {
            auto stage = options.progress.Stage("FV/CartesianMetrics");
            const auto communication = space.Mesh().Topology().Context()->WithPreflight(options.collectivePreflight);
            std::shared_ptr<Detail::FiniteVolumeData> data;
            communication->LocalStage([&]
                                      {
                using namespace Geom::Elem;
                const int order = options.integrationOrder;
                const int faceOrder = options.faceIntegrationOrder ? options.faceIntegrationOrder : order;
                DNDS_check_throw_info(order >= 1 && order <= INT_ORDER_MAX &&
                                          (faceOrder == 1 || faceOrder == order) && options.geometryOrder >= 0 &&
                                          options.geometryOrder <= INT_ORDER_MAX,
                                      "invalid Cartesian FV quadrature order");
                DNDS_check_throw_info(!options.axisymmetric && options.nIterCellSmoothScale == 0 &&
                                          !options.wallDistance &&
                                          !options.facePenaltyDistances && options.cellQuadratures.empty(),
                                      "Cartesian FV foundation supports Cartesian measures and shared integration rules; "
                                      "axisymmetry, scale smoothing, wall/penalty samples and optional volume-rule publications are not implemented");
                DNDS_check_throw_info(space.Mesh().GetDevice() == R::Device::Host(), "construct Cartesian FV metrics on the host, then place the plan");
                space.ValidateFor(space.Mesh());
                const auto read = space.Mesh().AcquireRead();
                const auto mesh = read.View();
                IndexBounds::Cast<LocalIndex>(mesh.localCells, "CFV Cartesian cell slots");
                IndexBounds::Cast<LocalIndex>(mesh.localFaces, "CFV Cartesian face slots");
                auto faceRule = ReferenceRule(dim == 2 ? Line2 : Quad4, faceOrder, "CFV/Cartesian/referenceFaceRule");
                auto cellRule = ReferenceRule(dim == 2 ? Quad4 : Hex8, order, "CFV/Cartesian/referenceCellRule");
                const auto faceWeights = RuleWeightRange(faceRule), cellWeights = RuleWeightRange(cellRule);
                for (index face = 0; face < mesh.localFaces; ++face)
                {
                    // Geom INTERNAL_ZONE (-1) is not a periodic-BC declaration.
                    // Only a one-parent boundary face carries a BC code here.
                    DNDS_check_throw_info(mesh.FaceCells(face)[1] != UnInitIndex ||
                                              !Geom::FaceIDIsPeriodic(mesh.Incidence().GetFaceZone(face)),
                                          "Cartesian FV requires canonical periodic topology before periodic faces can be admitted");
                    DNDS_check_throw_info(RepresentableWeights(mesh.FaceJacobian(face), faceWeights),
                                          "Cartesian FV face has unrepresentable mapped quadrature weights");
                }
                for (index cell = 0; cell < mesh.localCells; ++cell)
                    DNDS_check_throw_info(std::isfinite(mesh.CellVolume(cell)) && mesh.CellVolume(cell) > 0 &&
                                              std::isfinite(mesh.CellSide(cell)) && mesh.CellSide(cell) > 0 &&
                                              RepresentableWeights(mesh.CellJacobian(cell), cellWeights),
                                          "Cartesian FV cell has nonpositive or unrepresentable measure/quadrature weights");
                data = std::make_shared<Detail::FiniteVolumeData>(space, options, std::move(faceRule), std::move(cellRule), mesh.localFaces, communication);
                DNDS::SortUnique(data->options.wbapMirrorZones); });
            // Neighbor ranks must integrate a shared face using the same rule.
            // This is a numerical protocol requirement, not optional preflight.
            // geometryOrder does not affect arithmetic affine Cartesian metrics.
            Geom::Setup::AgreeControl(communication, std::array<uint64_t, 3>{uint64_t(dim), uint64_t(data->intOrder), uint64_t(data->faceIntOrder)});
            Geom::Setup::AgreeControl(communication, nlohmann::ordered_json(data->options.wbapMirrorZones).dump());
            data->halo.emplace(data->cells.BuildRowTransferPlan(communication));
            return data;
        }
        template <int dim>
        Geom::EntityWorkPartition CartesianFaceWorkPartition(const Detail::CartesianFiniteVolumeData<dim> &data)
        {
            // Placement prepares and shares this host partition. Never copy
            // topology back from the GPU as an implicit query side effect.
            const auto space = data.space;
            DNDS_check_throw_info(space.Mesh().GetDevice() == R::Device::Host(),
                                  "prepare Cartesian face dependencies before device placement");
            const auto read = space.Mesh().AcquireRead();
            const auto view = read.View();
            Geom::EntityWorkPartition::DependencyRows dependencies{
                space.Cells(), std::vector<std::vector<index>>(size_t(view.ownedCells))};
            for (index cell = 0; cell < view.ownedCells; ++cell)
                for (const auto face : view.CellFaces(cell))
                {
                    const auto other = view.OtherCell(cell, face);
                    if (other != UnInitIndex)
                    {
                        DNDS_check_throw_info(other >= 0 && other < view.localCells, "Cartesian FV face dependency lacks ghost closure");
                        dependencies.rows[size_t(cell)].push_back(other);
                    }
                }
            return Geom::EntityWorkPartition::Build(space.Cells(), {dependencies}, space.Publication(),
                                                    [space]
                                                    { space.ValidateFor(space.Mesh()); });
        }
    }
    FiniteVolumePlan FiniteVolumePlan::ConstructMetrics(const Geom::MeshFacade &mesh, FiniteVolumeMetricOptions options)
    {
        return mesh.VisitSource([&](const auto &source) -> FiniteVolumePlan
                                {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                return ConstructMetrics(source, options);
            else
                return FiniteVolumePlan(CartesianMetrics(source, options)); });
    }
    Geom::MeshFacade FiniteVolumePlan::MeshOwnerFacade() const
    {
        Validate();
        return std::visit([](const auto &payload) -> Geom::MeshFacade
                          {
            if constexpr (std::is_same_v<std::decay_t<decltype(payload)>, Detail::UnstructuredFiniteVolumeData>)
                return Geom::MeshFacade(payload.mesh);
            else
                return Geom::MeshFacade(payload.space); }, _data->payload);
    }
    bool FiniteVolumePlan::IsCartesian() const { return !_data->IsUnstructured(); }
    Geom::EntityWorkPartition FiniteVolumePlan::CellWorkPartition() const
    {
        Validate();
        std::call_once(_data->partitionOnce, [&]
                       {
            if (_data->workPartition) return;
            _data->workPartition.emplace(std::visit([](const auto &payload) -> Geom::EntityWorkPartition
                                                  {
                if constexpr (std::is_same_v<std::decay_t<decltype(payload)>, Detail::UnstructuredFiniteVolumeData>)
                    return Geom::EntityWorkPartition::CellNodeCell(*payload.mesh);
                else
                    return CartesianFaceWorkPartition(payload); }, _data->payload)); });
        _data->workPartition->ValidateFor(_data->cells);
        return *_data->workPartition;
    }
}
