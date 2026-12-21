#include "FiniteVolumeInternal.hpp"
#include "ImmersedColumns.hpp"
#include "CFV/Plans/DistributedInterfaceSamplingPlan.hpp"
#include "Geom/Setup/RecordBatch.hpp"

namespace DNDS::Cauchy
{
    using Geom::tGPoint;
    using Geom::tPoint;

    const ImmersedObservations &ImmersedObservations::Of(const FiniteVolume &fv)
    {
        DNDS_check_throw_info(fv._data->immersedObservations, "no stationary wall observation plan");
        return *fv._data->immersedObservations;
    }

    ImmersedLoads ImmersedObservations::Measure(const FiniteVolume &fv, const CFV::DonorInputs &fields,
                                                std::optional<index> body, const ImmersedColumnWorkspace *columns) const
    {
        const auto &context = fv.Metrics().Communication();
        const auto comm = context->Communicator();
        Geom::Setup::AgreeControl(context, std::array<uint64_t, 2>{bool(body), uint64_t(body.value_or(0))});
        ImmersedLoads loads;
        loads.minimumPressure = std::numeric_limits<real>::infinity();
        loads.maximumPressure = -loads.minimumPressure;
        const auto &eq = fv.Equation();
        const int dim = _basis.basis.dimension;
        const bool direct = fields.kind == CFV::DonorReconstruction::Gradient;
        const int width = eq.IsACM() ? 4 : 5;
        const int modes = direct ? dim : _basis.basis.size - 1;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(fields.reconstructed && fields.mean.Owned().Layout().Width()==width &&
                                      fields.reconstructed->Owned().Layout().Width()==width*modes,
                                  "invalid immersed load publication");
            const auto means=fields.mean.Owned().Read();
            const auto owned=fields.reconstructed->Owned().Read();
            const auto ghost=fields.reconstructed->Ghost().Read();
            const auto count=index(fields.reconstructed->Owned().RowCount());
            const auto coefficient=[&](index cell,int c,int m){
                return cell<count ? owned.View()(cell,c*modes+m) : ghost.View()(cell-count,c*modes+m);
            };
            const auto gradient=[&](index cell,int c,const tPoint &x,const tPoint &center,real side){
                tPoint g=tPoint::Zero();
                if (direct)
                    for (int d=0;d<dim;++d) g[d]=coefficient(cell,c,d);
                else
                {
                    const auto p=_basis.Point<false>({x.x(),x.y(),x.z()},{center.x(),center.y(),center.z()},.5*side);
                    for (int d=0;d<dim;++d)
                        for (int m=0;m<modes;++m)
                            g[d]+=_basis.ReconstructionDerivative<false>(1+d,m,p)*coefficient(cell,c,m);
                }
                return g;
            };
            std::optional<Runtime::Array<real>::ReadLease> matches;
            if (columns)
            {
                matches.emplace(columns->values.Read());
                loads.remoteStations=fv._data->immersedColumns->remote;
            }
            for (size_t i=0;i<_sites.size();++i)
            {
                const auto &q=_sites[i];
                if (body && q.body!=*body) continue;
                const int selected=matches?int(matches->View()(i,4)):0;
                if (!selected) ++loads.resolvedSites;
                else if (selected==1) ++loads.equilibriumSites;
                else ++loads.molecularSites;
                const auto &bc=fv.Settings().boundaries.at(std::to_string(q.zone));
                const auto p=_basis.Point<false>({q.point.x(),q.point.y(),q.point.z()},
                                                 {q.center.x(),q.center.y(),q.center.z()},.5*q.side);
                FlowState state{};
                FlowGradient g{};
                for (int c=0;c<width;++c)
                {
                    state[c]=means.View()(q.cell,c);
                    for (int m=0;m<modes;++m)
                    {
                        const real shape=direct?q.point[m]-q.center[m]:_basis.ReconstructionDerivative<false>(0,m,p);
                        state[c]+=coefficient(q.cell,c,m)*shape;
                    }
                    Geom::tPointMap(g[c].data())=gradient(q.cell,c,q.point,q.center,q.side);
                }
                real pressure=state[3],mu=fv.Settings().equation.viscosity;
                tPoint u=Geom::tPointConstMap(state.data());
                tGPoint du;
                if (eq.IsACM())
                {
                    for (int c=0;c<3;++c) du.row(c)=Geom::tPointConstMap(g[c].data()).transpose();
                    tPoint lap=tPoint::Zero();
                    bool resolved=true;
                    if (_basis.basis.degree==1)
                    {
                        const auto &fit=_curvature.at(q.cell);
                        resolved=fit.complete;
                        for (const auto &entry:fit.entries)
                            for (int c=0;c<3;++c)
                            {
                                const auto neighbor=gradient(entry.neighbor,c,q.center,q.center,entry.side);
                                lap[c]+=entry.coefficient.dot(neighbor-du.row(c).transpose());
                            }
                    }
                    else
                        for (int derivative=dim+1;derivative<_basis.basis.size;++derivative)
                        {
                            const auto &a=_basis.basis.orders[derivative];
                            if (a[0]+a[1]+a[2]!=2 || std::max({a[0],a[1],a[2]})!=2) continue;
                            for (int m=0;m<modes;++m)
                                for (int c=0;c<3;++c)
                                    lap[c]+=_basis.ReconstructionDerivative<false>(derivative,m,p)*coefficient(q.cell,c,m);
                        }
                    if (resolved)
                        loads.pressureGradientDefect+=q.weight*std::abs(q.normal.dot(Geom::tPointConstMap(g[3].data())-mu*lap));
                    else ++loads.unresolvedCurvature;
                }
                else
                {
                    const auto &gas=eq.Gas();
                    if (!(state[0]>0 && gas.Pressure(state)>0))
                    {
                        ++loads.stateFallbacks;
                        for (int c=0;c<width;++c) state[c]=means.View()(q.cell,c);
                    }
                    DNDS_check_throw_info(state[0]>0 && gas.Pressure(state)>0,"inadmissible immersed load donor");
                    const auto primitive=gas.Primitive(state);
                    const auto slopes=gas.PrimitiveGradient(state,g);
                    u=Geom::tPointConstMap(primitive.velocity.data());
                    pressure=primitive.pressure;
                    const bool thermal=bc.thermal=="isothermal" && bc.kind!="slipWall";
                    const real temperature=thermal?bc.temperature:primitive.temperature;
                    mu=eq.Viscous() && bc.kind!="slipWall"?
                        gas.MolecularViscosity(pressure/(temperature*gas.gasConstant),temperature):0;
                    for (int c=0;c<3;++c) du.row(c)=Geom::tPointConstMap(slopes[c+1].data()).transpose();
                    if (thermal && !selected)
                        loads.heatIntoWall+=q.weight*mu*gas.gamma*gas.gasConstant/((gas.gamma-1)*gas.prandtl)*
                            q.normal.dot(Geom::tPointConstMap(slopes[4].data()));
                }
                const tPoint pressureForce=-q.weight*pressure*q.normal;
                tGPoint strain=du+du.transpose();
                if (!eq.IsACM()) strain.diagonal().array()-=2./3.*du.trace();
                tPoint shear=q.weight*mu*strain*q.normal;
                if (selected)
                {
                    shear=q.normal*shear.dot(q.normal);
                    for (int d=0;d<3;++d) shear[d]+=q.weight*matches->View()(i,d);
                    loads.heatIntoWall+=q.weight*matches->View()(i,3);
                    loads.maximumStationHeight=std::max(loads.maximumStationHeight,matches->View()(i,5));
                }
                DNDS_check_throw_info(pressureForce.allFinite() && shear.allFinite() && u.allFinite(),"nonfinite immersed force");
                Geom::tPointMap(loads.pressureForce.data())+=pressureForce;
                Geom::tPointMap(loads.viscousForce.data())+=shear;
                Geom::tPointMap(loads.moment.data())+=q.arm.cross(pressureForce+shear);
                loads.area+=q.weight;
                loads.maximumSpeed=std::max(loads.maximumSpeed,u.norm());
                loads.leakage+=q.weight*std::abs(u.dot(q.normal));
                loads.minimumPressure=std::min(loads.minimumPressure,pressure);
                loads.maximumPressure=std::max(loads.maximumPressure,pressure);
                ++loads.sites;
                loads.remoteDonors+=q.remote;
            } });
        for (auto *v : {&loads.pressureForce, &loads.viscousForce, &loads.moment})
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(*v, comm);
        for (auto *v : {&loads.area, &loads.leakage, &loads.heatIntoWall, &loads.pressureGradientDefect})
            *v = MPI::AllreduceValue<MPI::Reduction::Sum>(*v, comm);
        for (auto *v : {&loads.sites, &loads.unresolvedCurvature, &loads.stateFallbacks, &loads.remoteDonors,
                        &loads.equilibriumSites, &loads.molecularSites, &loads.resolvedSites, &loads.remoteStations})
            *v = MPI::AllreduceValue<MPI::Reduction::Sum>(*v, comm);
        loads.maximumSpeed = MPI::AllreduceValue<MPI::Reduction::Max>(loads.maximumSpeed, comm);
        loads.maximumStationHeight = MPI::AllreduceValue<MPI::Reduction::Max>(loads.maximumStationHeight, comm);
        loads.minimumPressure = MPI::AllreduceValue<MPI::Reduction::Min>(loads.minimumPressure, comm);
        loads.maximumPressure = MPI::AllreduceValue<MPI::Reduction::Max>(loads.maximumPressure, comm);
        DNDS_check_throw_info(loads.sites > 0 && loads.area > 0, "unknown or empty immersed load body");
        return loads;
    }
}
