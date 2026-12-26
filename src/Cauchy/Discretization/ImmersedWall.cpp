#include "ImmersedWall.hpp"
#include "ImmersedLeafSizes.hpp"
#include "FiniteVolume.hpp"
#include "Geom/Setup/RecordBatch.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        namespace C = Geom::Cartesian;
        using Geom::tPoint;
        using Geom::tPointConstMap;
        using Context = std::shared_ptr<Runtime::CommunicationContext>;

        template <class Result, class F>
        Result Cartesian(const PreparedDomainGeometry &geometry, F &&fn)
        {
            DNDS_check_throw_info(geometry.IsCartesian() && !geometry.Activity(), "immersed wall requires bare Cartesian geometry");
            return geometry.VisitSource([&](const auto &source) -> Result
                                        {
                if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                    throw std::logic_error("immersed wall on unstructured mesh");
                else
                    return fn(source); });
        }

    }

    CFV::ImmersedSite ImmersedWall::Stage::Site(const C::WallIntercept &wall, const tPoint &x, real h, real targetSide) const
    {
        DNDS_check_throw_info(sample.acceleration && sample.angularAcceleration, "incomplete immersed wall kinematics");
        const tPoint r = wall.point - tPointConstMap(sample.center.data());
        const tPoint omega = tPointConstMap(sample.angularVelocity.data());
        const tPoint velocity = tPointConstMap(sample.velocity.data()) + omega.cross(r);
        const tPoint acceleration = tPointConstMap(sample.acceleration->data()) +
                                    tPointConstMap(sample.angularAcceleration->data()).cross(r) + omega.cross(omega.cross(r));
        return {wall, x, h, targetSide, velocity, acceleration};
    }

    ImmersedWall::Stage ImmersedWall::Body::At(real time, const Context &context) const
    {
        Stage stage;
        std::array<uint64_t, 21> control{};
        context->LocalStage([&]
                            {
            auto &s = stage.sample;
            s = motion.Sample(time);
            DNDS_check_throw_info(s.acceleration && s.angularAcceleration, "immersed motion requires linear and angular accelerations");
            DNDS_check_throw_info(surface.Dimension() == 3 || ((*s.acceleration)[2] == 0 && (*s.angularAcceleration)[0] == 0 &&
                                      (*s.angularAcceleration)[1] == 0), "immersed accelerations must preserve the mesh plane");
            stage.pose = motion.At(time).pose;
            // The geometry of a centered analytical sphere is independent
            // of spin. Avoid reclassifying ties through a rotation roundtrip.
            if (centeredSphere)
            {
                stage.pose.rotation.setIdentity();
                stage.pose.translation = tPointConstMap(s.center.data()) - tPointConstMap(motion.Settings().center.data());
            }
            size_t i = 0;
            control[i++] = motion.Settings().trajectory ? motion.Settings().trajectory->revision : 0;
            control[i++] = C::SolidDetail::Bits(time);
            for (const auto &v : {s.center, s.velocity, s.angularVelocity, *s.acceleration, *s.angularAcceleration})
                for (real x : v) control[i++] = C::SolidDetail::Bits(x);
            for (real x : s.orientation) control[i++] = C::SolidDetail::Bits(x); });
        Geom::Setup::AgreeControl(context, control);
        return stage;
    }

    bool ImmersedWall::HasZone(int zone) const
    {
        return std::any_of(bodies.begin(), bodies.end(), [zone](const Body &b)
                           { return b.surface.Zone() == zone; });
    }

    std::vector<ImmersedWall::Stage> ImmersedWall::At(real time, const Context &context) const
    {
        std::vector<Stage> result;
        for (const auto &body : bodies)
            result.push_back(body.At(time, context));
        return result;
    }

    void ImmersedWall::CheckSupport(const std::vector<Stage> &poses, size_t body, const CFV::ImmersedSite &site) const
    {
        for (size_t i = 0; i < bodies.size(); ++i)
            if (i != body)
            {
                const auto [center, radius] = bodies[i].surface.BoundingBall(poses[i].pose);
                DNDS_check_throw_info((site.wall.point - center).norm() > radius + CFV::ImmersedExtension::SupportRadius * site.scale,
                                      "another body intersects the one-sided immersed donor neighborhood");
            }
    }

    Runtime::TransferBinding ImmersedTrace::Prepare(const FiniteVolume &volume, const Runtime::Array<real> &owned, real time,
                                                    Runtime::TransferOptions options)
    {
        const auto &geometry = volume.PreparedGeometry();
        const auto &wall = *geometry.Immersed();
        if (!_plan || (!wall.stationary && _time != time))
        {
            _plan = Cartesian<CFV::ImmersedExtension>(geometry, [&](const auto &source)
                                                      {
                const auto &context = source.space.Mesh().Topology().Context();
                const auto stage = wall.At(time, context);
                const auto faces = volume.BoundaryFaces();
                const auto read = source.space.Mesh().AcquireRead();
                const auto view = read.HostView();
                std::vector<CFV::ImmersedSite> sites;
                _faces.clear();
                for (size_t b = 0; b < wall.bodies.size(); ++b)
                {
                    const auto &surface = wall.bodies[b].surface;
                    std::vector<tPoint> points;
                    std::vector<real> sizes, ranges;
                    const size_t firstFace = _faces.size();
                    for (size_t i = 0; i < faces.size(); ++i)
                        if (faces[i].zone == surface.Zone())
                        {
                            _faces.push_back(index(i));
                            points.emplace_back(tPointConstMap(faces[i].point.data()));
                            sizes.push_back(view.CellSide(source.numbering->CellToLeaf(faces[i].cell)));
                            ranges.push_back(2 * sizes.back());
                        }
                    std::vector<C::WallIntercept> intercepts;
                    if (wall.stationary)
                        context->LocalStage([&] {
                            for (size_t i = 0; i < points.size(); ++i)
                            {
                                const auto center = view.CellCenter(source.numbering->CellToLeaf(faces[_faces[firstFace + i]].cell));
                                tPoint owner = tPoint::Zero();
                                std::copy(center.begin(), center.end(), owner.data());
                                intercepts.push_back(wall.stationary->Project(points[i], ranges[i], owner));
                            }
                        });
                    else
                        intercepts = surface.Project(stage[b].pose, points, ranges);
                    context->LocalStage([&]
                                        {
                        for (size_t i = 0; i < points.size(); ++i)
                        {
                            sites.push_back(stage[b].Site(intercepts[i], points[i], sizes[i], 0));
                            wall.CheckSupport(stage, b, sites.back());
                        } });
                }
                _rows = index(faces.size());
                _values.reset();
                return CFV::ImmersedExtension::Prepare(source.space, source.solid.Activity(), sites, source.numbering.get()); });
            _donors = Runtime::Array<real>(_plan->DonorPlan().DestinationLayout());
            _time = time;
        }
        return _plan->DonorPlan().Bind(owned, _donors, Runtime::TransferTransport::Direct, std::move(options));
    }

    const Runtime::Array<real> &ImmersedTrace::Evaluate(const FiniteVolume &volume, const Runtime::Array<real> &owned, real time)
    {
        auto binding = Prepare(volume, owned, time, {});
        binding.Begin().Wait();
        return ApplyReady(volume.PreparedGeometry().Immersed()->viscosity);
    }

    const Runtime::Array<real> &ImmersedTrace::ApplyReady(real viscosity)
    {
        return ApplyReady(viscosity, _values);
    }

    const Runtime::Array<real> &ImmersedTrace::ApplyReady(real viscosity, std::optional<Runtime::Array<real>> &output) const
    {
        const auto result = _plan->ApplyReady(_donors, viscosity);
        if (!output)
            output.emplace(Runtime::RowLayout::Dense(_rows, 4));
        DNDS_check_throw_info(output->RowCount() == _rows && output->Layout().Width() == 4, "immersed trace shape changed");
        auto write = output->Write();
        for (size_t i = 0; i < result.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
                write.View()(_faces[i], d) = result[i].velocity[d];
            write.View()(_faces[i], 3) = result[i].pressure;
        }
        return *output;
    }

    ImmersedLoads ImmersedWall::Measure(const PreparedDomainGeometry &geometry, const Runtime::Array<real> &state, real time, std::optional<index> body,
                                        std::vector<ImmersedSiteObservation> *rows) const
    {
        if (rows)
            rows->clear();
        return Cartesian<ImmersedLoads>(geometry, [&](const auto &source)
                                        {
            const auto &context = source.space.Mesh().Topology().Context();
            const auto comm = context->Communicator();
            Geom::Setup::AgreeControl(context, std::array<uint64_t, 3>{bool(body), uint64_t(body.value_or(0)), bool(rows)});
            const auto stage = At(time, context);
            std::vector<CFV::ImmersedSite> sites;
            std::vector<size_t> owners;
            bool found = false;
            for (size_t b = 0; b < bodies.size(); ++b)
            {
                const auto &surface = bodies[b].surface;
                if (body && *body != surface.Body()) continue;
                found = true;
                const auto rule = stationary ? stationary->Quadrature() : surface.Quadrature(stage[b].pose);
                const auto sizes = ImmersedDetail::LeafSizes(source.space, rule);
                context->LocalStage([&]
                                    {
                    for (size_t i = 0; i < rule.size(); ++i)
                    {
                        sites.push_back(stage[b].Site(rule[i], rule[i].point, sizes[i], 0));
                        CheckSupport(stage, b, sites.back());
                        owners.push_back(b);
                    } });
            }
            DNDS_check_throw_info(found, "unknown immersed load body ID");
            const auto plan = CFV::ImmersedExtension::Prepare(source.space, source.solid.Activity(), sites, source.numbering.get());
            const auto values = plan.Apply(state, viscosity);
            ImmersedLoads loads;
            loads.minimumPressure = std::numeric_limits<real>::infinity();
            loads.maximumPressure = -loads.minimumPressure;
            for (size_t i = 0; i < sites.size(); ++i)
            {
                const auto &b = sites[i].wall;
                const auto &v = values[i];
                const tPoint pressure = -v.wallPressure * b.weight * b.normal;
                const tPoint shear = viscosity * b.weight * (v.wallGradient + v.wallGradient.transpose()) * b.normal;
                const tPoint arm = b.point - tPointConstMap(stage[owners[i]].sample.center.data());
                if (rows)
                {
                    ImmersedSiteObservation row;
                    row.body = bodies[owners[i]].surface.Body(); row.zone = bodies[owners[i]].surface.Zone();
                    row.primitive = b.primitive; row.site = b.site; row.ownerRank = b.ownerRank; row.ownerRow = b.ownerRow;
                    std::copy(b.point.data(), b.point.data() + 3, row.point.begin());
                    std::copy(b.normal.data(), b.normal.data() + 3, row.normal.begin());
                    for (int d = 0; d < 3; ++d) row.pivot[d] = b.point[d] - arm[d];
                    const tPoint moment = arm.cross(pressure + shear);
                    std::copy(pressure.data(), pressure.data() + 3, row.loads.pressureForce.begin());
                    std::copy(shear.data(), shear.data() + 3, row.loads.viscousForce.begin());
                    std::copy(moment.data(), moment.data() + 3, row.loads.moment.begin());
                    row.loads.area = b.weight; row.loads.sites = 1;
                    row.loads.minimumPressure = row.loads.maximumPressure = v.wallPressure;
                    row.mechanicalPower = (pressure + shear).dot(sites[i].velocity);
                    row.powerAvailable = row.shearAvailable = true;
                    rows->push_back(row);
                }
                Geom::tPointMap(loads.pressureForce.data()) += pressure;
                Geom::tPointMap(loads.viscousForce.data()) += shear;
                Geom::tPointMap(loads.moment.data()) += arm.cross(pressure + shear);
                loads.area += b.weight;
                loads.maximumSpeed = std::max(loads.maximumSpeed, sites[i].velocity.norm());
                loads.minimumPressure = std::min(loads.minimumPressure, v.wallPressure);
                loads.maximumPressure = std::max(loads.maximumPressure, v.wallPressure);
            }
            for (auto *v : {&loads.pressureForce, &loads.viscousForce, &loads.moment})
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(*v, comm);
            loads.area = MPI::AllreduceValue<MPI::Reduction::Sum>(loads.area, comm);
            loads.maximumSpeed = MPI::AllreduceValue<MPI::Reduction::Max>(loads.maximumSpeed, comm);
            loads.minimumPressure = MPI::AllreduceValue<MPI::Reduction::Min>(loads.minimumPressure, comm);
            loads.maximumPressure = MPI::AllreduceValue<MPI::Reduction::Max>(loads.maximumPressure, comm);
            loads.worstCondition = MPI::AllreduceValue<MPI::Reduction::Max>(plan.Counters().worstCondition, comm);
            loads.maximumAmplification = MPI::AllreduceValue<MPI::Reduction::Max>(plan.Counters().maximumAmplification, comm);
            loads.remoteDonors = MPI::AllreduceValue<MPI::Reduction::Sum>(plan.Counters().remoteDonors, comm);
            return loads; });
    }
}
