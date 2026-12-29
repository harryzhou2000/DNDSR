#pragma once

#include "VolumeDonorPlan.hpp"

namespace DNDS::Geom::TreeOverset
{
    struct FacialSamplePoint
    {
        bool center = true;
        tPoint reference = tPoint::Zero();
        /// Consumer-defined positive quadrature coefficient. Center-only
        /// layouts use one. Geom does not infer a flux integration order.
        real weight = 1;
    };
    struct FacialSample
    {
        uint32_t domain;
        ActiveFaceReceiver receiver;
        index sample;
        ElementsGeometry::GeometryPoint referencePoint;
        real weight;
    };

    /// A complete face sampling layout on one fixed active assembly. Reference
    /// points are retained exactly in FG material coordinates or BG world
    /// coordinates. Every receiver has at least one sample. Original element
    /// face slots supply FG coordinates, including periodic cell images.
    template <int dim>
    class FaceSamplingLayout
    {
        struct State
        {
            ActiveAssembly<dim> active;
            uint64_t id;
            std::vector<FacialSample> samples;
            State(ActiveAssembly<dim> source, uint64_t version) : active(std::move(source)), id(version) {}
        };
        std::shared_ptr<const State> _state;
        explicit FaceSamplingLayout(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        using Rule = std::function<std::vector<FacialSamplePoint>(uint32_t, const ActiveFaceReceiver &, Elem::ElemType)>;
        /// A missing rule selects one exact center per receiver. A rule is
        /// local/read-only and may depend on the face. Its explicit layout ID
        /// belongs to the consumer; a changed rule requires a new layout.
        static FaceSamplingLayout Build(ActiveAssembly<dim> active, uint64_t layoutId, Rule rule = {}, bool meshFaceOrder = false)
        {
            return BuildImpl(std::move(active), layoutId, rule, {}, meshFaceOrder);
        }

        using ShapeRule = std::function<std::vector<FacialSamplePoint>(uint32_t, Elem::ElemType)>;
        /// One immutable rule per domain and face type. Only the controller
        /// calls the user factory. Workers share its frozen templates.
        static FaceSamplingLayout BuildByType(ActiveAssembly<dim> active, uint64_t layoutId, ShapeRule rule, bool meshFaceOrder = false)
        {
            return BuildImpl(std::move(active), layoutId, {}, rule, meshFaceOrder);
        }

    private:
        static FaceSamplingLayout BuildImpl(ActiveAssembly<dim> active, uint64_t layoutId, const Rule &rule,
                                            const ShapeRule &byType, bool meshFaceOrder)
        {
            const auto &epoch = active.AssemblyEpoch();
            const auto &overlay = epoch.Masks().Overlay();
            const auto context = overlay.Tree().Context();
            Setup::AgreeControl(context, std::array<uint64_t, 5>{epoch.Id(), layoutId, bool(rule), bool(byType), meshFaceOrder});
            std::shared_ptr<State> result;
            context->LocalStage([&]
                                {
                active.Validate();
                result=std::make_shared<State>(active,layoutId);
                const auto bodies=active.Foreground().size();
                const RootGeometry<dim> root(overlay.Root(),overlay.Tree().Topology().Height());
                for (size_t domain=0;domain<=bodies;++domain)
                {
                    if (domain<bodies && !active.Foreground()[domain]) continue;
                    const auto &cells=domain==bodies ? active.Background() : *active.Foreground()[domain];
                    std::optional<MeshReadAccess> meshRead;
                    if (meshFaceOrder && domain<bodies)
                        meshRead.emplace(epoch.Foreground()[domain].mesh->AcquireRead(MeshReadRequirements::CellFlux()));
                    const auto read=cells.AcquireRead();
                    const auto view=read.HostView();
                    const auto bgRead=epoch.Background().AcquireRead();
                    const auto bg=bgRead.HostView();
                    const auto fill=[&](index row, std::vector<FacialSample> &output,
                                        const std::map<Elem::ElemType,std::vector<FacialSamplePoint>> &rules)
                    {
                        const auto receiver=view.receivers(row,0);
                        tSmallCoords coordinates;
                        Elem::ElemType faceType;
                        if (meshRead)
                        {
                            // CFV orders quadrature in the stored face frame, even on parent one.
                            const auto view=meshRead->HostView();
                            faceType=view.GetFaceElement(receiver.incidence.face).type;
                            view.GetCoordsOnFace(receiver.incidence.face,coordinates);
                        }
                        else if (domain<bodies)
                        {
                            const auto &cell=epoch.Snapshots()[domain]->cells.at(size_t(receiver.cell));
                            Elem::Element element{cell.type};
                            faceType=element.ObtainFace(receiver.incidence.slot).type;
                            const auto count=Elem::Element{faceType}.GetNumNodes();
                            std::array<index,8> nodeIds{0,1,2,3,4,5,6,7},faceIds{};
                            element.ExtractFaceNodes(receiver.incidence.slot,nodeIds,faceIds);
                            coordinates.resize(3,count);
                            const auto original=cell.Geometry().Coordinates();
                            for (index node=0;node<count;++node) coordinates.col(node)=original.col(faceIds[size_t(node)]);
                        }
                        else faceType=dim==2 ? Elem::Line2 : Elem::Quad4;
                        const auto custom=rule ? rule(uint32_t(domain),receiver,faceType) : std::vector<FacialSamplePoint>{};
                        const auto &points=rule ? custom : rules.at(faceType);
                        DNDS_check_throw_info(!points.empty(),"facial layout omitted a required active receiver");
                        for (size_t sample=0;sample<points.size();++sample)
                        {
                            const auto &point=points[sample];
                            DNDS_check_throw_info(std::isfinite(point.weight) && point.weight>0 && point.reference.allFinite(),
                                                  "invalid facial quadrature coefficient or reference point");
                            const auto position=[&]
                            {
                                if (domain<bodies)
                                {
                                    const ElementsGeometry::P1GeometryView face(faceType,coordinates.data(),coordinates.cols());
                                    return point.center ? face.NodeAverage() : face.FacePoint(point.reference);
                                }
                                // Construct in the exact dyadic root frame;
                                // the physical affine transform is applied only
                                // after the sample has been formed exactly.
                                const auto face=bg.IntegrationFaceKeyInParent(receiver.incidence.face,receiver.incidence.back ? 0u : 1u);
                                tPoint reference=point.center ? tPoint::Zero().eval() : point.reference;
                                return root.ExactFacePoint(face,reference);
                            }();
                            output.push_back({uint32_t(domain),receiver,index(sample),position,point.weight});
                        }
                    };
                    const index count=cells.NumReceivers();
                    std::map<Elem::ElemType,std::vector<FacialSamplePoint>> rules;
                    if (rule)
                    {
                        for (index row=0;row<count;++row)
                            fill(row,result->samples,rules);
                        continue;
                    }
                    std::vector<size_t> offsets(size_t(count)+1);
                    for (index row=0;row<count;++row)
                    {
                        const auto receiver=view.receivers(row,0);
                        auto type=dim==2 ? Elem::Line2 : Elem::Quad4;
                        if (meshRead) type=meshRead->HostView().GetFaceElement(receiver.incidence.face).type;
                        else if (domain<bodies)
                            type=Elem::Element{epoch.Snapshots()[domain]->cells.at(size_t(receiver.cell)).type}.ObtainFace(receiver.incidence.slot).type;
                        auto [it,fresh]=rules.try_emplace(type);
                        if (fresh)
                            it->second=byType ? byType(uint32_t(domain),type) : std::vector<FacialSamplePoint>{{}};
                        offsets[row+1]=CheckedSize::Add(offsets[row],it->second.size());
                    }
                    result->samples.reserve(CheckedSize::Add(result->samples.size(),offsets.back()));
                    // Bound construction scratch independently of the mesh.
                    // Each worker fills one ordered piece. Only moves occur at
                    // the join, avoiding placeholder exact points per sample.
                    constexpr index chunk=16384;
                    for (index begin=0;begin<count;begin+=chunk)
                    {
                        const index n=std::min(chunk,count-begin);
                        const int parts=int(std::min<index>(OMP::DistributedThreads(),1+n/128));
                        std::vector<std::vector<FacialSample>> pieces(static_cast<size_t>(parts));
                        OMP::ForSetupRowsWithThreads(0,parts,parts,[&](index part)
                        {
                            const auto first=begin+n*part/parts, last=begin+n*(part+1)/parts;
                            auto &piece=pieces[part];
                            piece.reserve(offsets[last]-offsets[first]);
                            for (index i=first;i<last;++i) fill(i,piece,rules);
                        });
                        for (auto &piece:pieces)
                            result->samples.insert(result->samples.end(),std::make_move_iterator(piece.begin()),std::make_move_iterator(piece.end()));
                    }
                } });
            return FaceSamplingLayout(std::move(result));
        }

    public:
        const ActiveAssembly<dim> &Active() const { return _state->active; }
        uint64_t Id() const { return _state->id; }
        const auto &Samples() const { return _state->samples; }
        std::vector<VolumeQuery> QueriesAt(real lambda) const
        {
            _state->active.Validate();
            const auto poses = _state->active.AssemblyEpoch().Motion().Poses(lambda);
            std::vector<VolumeQuery> result;
            result.reserve(_state->samples.size());
            for (size_t row = 0; row < _state->samples.size(); ++row)
            {
                const auto &sample = _state->samples[row];
                result.push_back({index(row), sample.domain, sample.referencePoint});
            }
            if (std::any_of(poses.begin(), poses.end(), [](const auto &pose)
                            { return !pose.IsIdentity(); }))
            {
                const int threads = int(std::min<size_t>(OMP::DistributedThreads(), 1 + result.size() / 256));
                OMP::ForSetupRowsWithThreads(0, index(result.size()), threads, [&](index row)
                                             {
                    auto &site=result[size_t(row)];
                    if (site.receiverDomain < poses.size() && !poses[site.receiverDomain].IsIdentity())
                        site.point=poses[site.receiverDomain].Apply(site.point); });
            }
            return result;
        }
        std::shared_ptr<const void> Publication() const { return _state; }
    };

    template <int dim>
    class OversetFaceGeometryPlan
    {
        FaceSamplingLayout<dim> _layout;
        VolumeDonorPlan<dim> _donors;
        OversetFaceGeometryPlan(FaceSamplingLayout<dim> layout, VolumeDonorPlan<dim> donors)
            : _layout(std::move(layout)), _donors(std::move(donors)) {}

    public:
        static OversetFaceGeometryPlan Prepare(FaceSamplingLayout<dim> layout, real lambda, uint64_t timeId, size_t pointByteLimit = 65536, bool buildRoutes = true)
        {
            const auto context = layout.Active().AssemblyEpoch().Masks().Overlay().Tree().Context();
            std::vector<VolumeQuery> queries;
            context->LocalStage([&]
                                { queries = layout.QueriesAt(lambda); });
            auto donors = VolumeDonorPlan<dim>::Prepare(layout.Active(), std::move(queries), lambda, timeId, layout.Id(), pointByteLimit, buildRoutes);
            return OversetFaceGeometryPlan(std::move(layout), std::move(donors));
        }
        const auto &Layout() const { return _layout; }
        const auto &Donors() const { return _donors; }
        void ValidateFor(const FaceSamplingLayout<dim> &layout, real lambda, uint64_t timeId) const
        {
            DNDS_check_throw_info(layout.Publication() == _layout.Publication(), "facial geometry plan uses another sampling layout");
            _donors.ValidateFor(layout.Active(), lambda, timeId, layout.Id());
        }
    };
}
