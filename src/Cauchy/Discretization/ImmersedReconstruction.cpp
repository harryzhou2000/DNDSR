#include "ImmersedWall.hpp"
#include "FiniteVolume.hpp"
#include "Cauchy/Boundary/ShiftedWall.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy
{
    std::shared_ptr<const CFV::ImmersedConstraints> ImmersedWall::Constraints(const PreparedDomainGeometry &geometry,
                                                                              const DomainSettings &settings)
    {
        const auto wall = geometry.Immersed();
        DNDS_check_throw_info(wall && settings.immersedWall.Reconstructed() && settings.immersedWall.Stationary(),
                              "stationary wall projection needs matching stationary geometry");
        auto result = std::make_shared<CFV::ImmersedConstraints>();
        result->multiplier = settings.immersedWall.wallPenalty;
        result->absoluteCutoff = settings.immersedWall.absoluteCutoff;
        const bool gas = settings.equation.system == "compressible";
        result->gamma = gas ? settings.equation.gamma : 0;
        std::map<int, std::pair<Geom::tPoint, real>> balls;
        for (const auto &body : wall->bodies)
        {
            const int zone = body.surface.Zone();
            const auto &bc = settings.boundaries.at(std::to_string(zone));
            auto &physical = result->zones[zone];
            if (bc.kind == "slipWall")
                physical.law = CFV::ImmersedLaw::Slip;
            else if (gas && bc.thermal == "isothermal")
            {
                physical.law = CFV::ImmersedLaw::Isothermal;
                physical.gasConstantTimesTemperature = settings.equation.gasConstant * bc.temperature;
                DNDS_check_throw_info(physical.gasConstantTimesTemperature > 0, "invalid isothermal immersed temperature");
            }
            if (!wall->stationary)
                balls.emplace(zone, body.surface.BoundingBall({}));
        }
        result->project = [wall, balls = std::move(balls)](int zone, const Geom::tPoint &x,
                                                           const Geom::tPoint &owner, real h) -> CFV::ImmersedSample
        {
            if (wall->stationary)
            {
                const auto b = wall->stationary->Project(x, 2 * h, owner);
                return {b.point, b.normal};
            }
            const auto &[center, radius] = balls.at(zone);
            const auto length = (x - center).norm();
            DNDS_check_throw_info(length > 0 && std::abs(length - radius) <= 2 * h, "unresolved analytical immersed sample");
            Geom::tPoint normal = (x - center) / length;
            // A nearly grazing owner can be outside the sphere but behind
            // the tangent at the radial foot of F. Its own radial foot is
            // visible by construction and is still within the local band.
            if (normal.dot(owner - center) <= radius)
                normal = (owner - center).normalized();
            const Geom::tPoint point = center + normal * radius;
            DNDS_check_throw_info(normal.dot(owner - point) > 0 && (x - point).norm() <= 2 * h,
                                  "unresolved analytical wall projection, refine the wall band");
            return {point, normal};
        };
        return result;
    }

    ImmersedWall::Array ImmersedWall::PrepareFaceSites(const FiniteVolume &volume, bool centers)
    {
        const auto &geometry = volume.PreparedGeometry();
        const auto &settings = volume.Settings();
        const bool modal = settings.numerics.reconstruction == "variational";
        const auto constraints = Constraints(geometry, settings);
        Array result;
        volume.Metrics().Communication()->LocalStage([&]
                                                     {
            const auto rows = modal && !centers ? volume.BoundaryPoints() : volume.BoundaryFaces();
            result = Array(Runtime::RowLayout::Dense(rows.size(),ShiftedWall::Width));
            result.SetName("Cauchy/IBM/shiftedFaceSites", DNDS_ALLOCATION_SITE());
            const int dim = geometry.Dimension();
            auto output = result.Write();
            geometry.VisitSource([&](const auto &source){
                if constexpr (!std::is_same_v<std::decay_t<decltype(source)>,ssp<Geom::UnstructuredMesh>>)
                {
                    const auto read = source.space.Mesh().AcquireRead();
                    const auto mesh = read.HostView();
                    Geom::tGPoint axes = Geom::tGPoint::Identity();
                    for (int i=0;i<dim;++i)
                        for (int j=0;j<dim;++j) axes(i,j)=mesh.root.axes[i][j];
                    const auto basis = CFV::Math::MakeCartesianTaylorBasis(dim,modal ? settings.numerics.cfv.maxOrder : 1,axes);
                    const auto view = output.View();
                    OMP::ForSetupRows(0, index(rows.size()), [&](index i)
                                      {
                        const auto &row = rows[size_t(i)];
                        auto out = view.Row(i);
                        std::fill_n(out,ShiftedWall::Width,0.);
                        out[ShiftedWall::Law] = -1;
                        const auto found = constraints->zones.find(row.zone);
                        if (found==constraints->zones.end()) return;
                        const auto &bc = found->second;
                        const auto leaf = source.numbering->CellToLeaf(row.cell);
                        const auto x = mesh.CellCenter(leaf);
                        const real h = mesh.CellSide(leaf);
                        Geom::tPoint center = Geom::tPoint::Zero();
                        std::copy_n(x.begin(),dim,center.data());
                        const auto sample = constraints->project(row.zone,Geom::tPointConstMap(row.point.data()),center,h);
                        out[ShiftedWall::Law] = int(bc.law);
                        out[ShiftedWall::Gamma] = constraints->gamma;
                        out[ShiftedWall::RT] = bc.gasConstantTimesTemperature;
                        std::copy_n(sample.normal.data(),3,out+ShiftedWall::Normal);
                        const auto &b = sample.point;
                        if (modal)
                        {
                            const auto p = basis.Point<false>({b.x(),b.y(),b.z()},{center.x(),center.y(),center.z()},.5*h);
                            for (int m=0;m<basis.basis.size-1;++m)
                                out[ShiftedWall::Basis+m] = basis.ReconstructionDerivative<false>(0,m,p);
                        }
                        else
                            for (int a=0;a<dim;++a) out[ShiftedWall::Basis+a] = b[a]-center[a];
                    });
                }
            }); });
        return result;
    }
}
