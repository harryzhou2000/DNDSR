#include "ImmersedColumns.hpp"
#include "ImmersedObservations.hpp"
#include "ImmersedWall.hpp"
#include "FiniteVolume.hpp"
#include "Cauchy/Boundary/WallStationSelection.hpp"
#include "Geom/Cartesian/SegmentQueries.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        namespace C = Geom::Cartesian;
        namespace R = Runtime;
        using Geom::tPoint;
        using Geom::tPointConstMap;
        using Geom::Setup::ExchangeRecords;

        int Slot(index i)
        {
            DNDS_check_throw_info(i >= 0 && i <= INT32_MAX, "immersed station index exceeds int32");
            return int(i);
        }

        struct Station
        {
            int donor, cell, depth;
            real height, begin, end;
            tPoint center;
            bool active;
        };

        struct Segment
        {
            tPoint from, to;
            index body, primitive;
        };

        // Both the normal prefix and the oblique path to a candidate's
        // center must be clear. The wall support retained by a single
        // receiver cannot certify a segment longer than its halo.
        template <int dim>
        std::vector<bool> Visible(const CartesianDomainSource<dim> &source, const ImmersedWall &wall,
                                  const std::vector<Segment> &segments)
        {
            const auto &tree = source.space.Mesh().Topology();
            const auto context = tree.Context();
            const MPIInfo mpi(context->Communicator());
            const C::RootQueryGeometry<dim> root(source.space.Mesh().Root(), tree.Topology().Height());
            std::vector<bool> clear(segments.size(), true);
            if (!wall.stationary)
            {
                const auto poses = wall.At(0, context);
                for (size_t i = 0; i < segments.size(); ++i)
                {
                    const auto &s = segments[i];
                    const tPoint delta = s.to - s.from;
                    for (size_t j = 0; j < wall.bodies.size(); ++j)
                    {
                        const auto &surface = wall.bodies[j].surface;
                        if (surface.Body() == s.body)
                            continue;
                        const auto [x, r] = surface.BoundingBall(poses[j].pose);
                        const real t = std::clamp((x - s.from).dot(delta) / delta.squaredNorm(), real(0), real(1));
                        if ((s.from + t * delta - x).squaredNorm() <= r * r)
                            clear[i] = false;
                    }
                }
                return clear;
            }
            std::vector<std::vector<index>> send(mpi.size), back(mpi.size);
            std::vector<std::array<real, 6>> lines;
            std::vector<std::array<index, 2>> ids;
            context->LocalStage([&]
                                {
                for (size_t i=0;i<segments.size();++i)
                {
                    const auto &s=segments[i];
                    const C::SegmentQuery<dim> ray(root,s.from,s.to);
                    bool issued=false;
                    tree.VisitIntersectingRanks(ray.Box(),ray,[&](int rank){
                        send[rank].push_back(index(i));issued=true;
                    });
                    DNDS_check_throw_info(issued,"unroutable immersed visibility segment");
                    lines.push_back({s.from.x(),s.from.y(),s.from.z(),s.to.x(),s.to.y(),s.to.z()});
                    ids.push_back({index(i),s.primitive});
                } });
            const auto keys = ExchangeRecords(context, ids, send);
            const auto received = ExchangeRecords(context, lines, send);
            std::vector<std::array<index, 1>> blocked;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(received.sourceOffsets==keys.sourceOffsets,"mismatched visibility query IDs");
                const auto points=received.rows.Read();
                const auto key=keys.rows.Read();
                for (int peer=0;peer<mpi.size;++peer)
                    for (index i=keys.sourceOffsets[peer];i<keys.sourceOffsets[peer+1];++i)
                    {
                        const auto *v=points.View().Row(i);
                        if (!wall.stationary->ClearLocalSegment(tPointConstMap(v),tPointConstMap(v+3),key.View()(i,1)))
                        {
                            back[peer].push_back(index(blocked.size()));
                            blocked.push_back({key.View()(i,0)});
                        }
                    } });
            const auto veto = ExchangeRecords(context, blocked, back);
            context->LocalStage([&]
                                {
                const auto read=veto.rows.Read();
                for (index i=0;i<index(veto.rows.RowCount());++i) clear.at(read.View()(i,0))=false; });
            return clear;
        }

        struct Ray
        {
            index site;
            real low, high;
            std::vector<Station> stations;
        };

        template <int dim>
        void Trace(const CartesianDomainSource<dim> &source, const ImmersedWall &wall,
                   const std::vector<ImmersedReceiver> &sites, const WallRaySearchSettings &search,
                   real length, std::vector<Ray> &rays)
        {
            const auto &tree = source.space.Mesh().Topology();
            const auto &context = tree.Context();
            const MPIInfo mpi(context->Communicator());
            const C::RootQueryGeometry<dim> root(source.space.Mesh().Root(), tree.Topology().Height());
            std::vector<std::array<real, 8>> lines;
            std::vector<std::vector<index>> send(mpi.size), back(mpi.size);
            context->LocalStage([&]
                                {
                for (size_t i=0;i<rays.size();++i)
                {
                    auto &ray=rays[i];
                    const auto &q=sites[ray.site];
                    const auto &a=q.point;
                    const tPoint b=a+ray.high*q.normal;
                    const C::SegmentQuery<dim> query(root,a,b);
                    lines.push_back({real(Slot(i)),a.x(),a.y(),a.z(),b.x(),b.y(),b.z(),ray.high});
                    tree.VisitIntersectingRanks(query.Box(),query,[&](int rank){send[rank].push_back(i);});
                } });
            const auto remote = ExchangeRecords(context, lines, send);
            std::vector<std::array<real, 8>> crossings;
            context->LocalStage([&]
                                {
                const auto &active=source.solid.Activity().Flags();
                const auto read=remote.rows.Read();
                for (int peer=0;peer<mpi.size;++peer)
                    for (index i=remote.sourceOffsets[peer];i<remote.sourceOffsets[peer+1];++i)
                    {
                        const auto *v=read.View().Row(i);
                        const C::SegmentQuery<dim> query(root,tPointConstMap(v+1),tPointConstMap(v+4));
                        tree.VisitOwnedLeaves(query.Box(),query,[&](index cell){
                            const auto key=tree.OwnedNode(cell);
                            const auto hit=query.Intersection(key);
                            DNDS_check_throw_info(hit,"lost immersed ray interval");
                            const tPoint center=root.Sample(key,1u<<dim);
                            const auto numeric=source.numbering->LeafToCell(cell);
                            DNDS_check_throw_info(!active[cell] || numeric != UnInitIndex,"active wall station has no numerical cell");
                            back[peer].push_back(index(crossings.size()));
                            crossings.push_back({v[0],real(active[cell] ? Slot(numeric) : 0),hit->begin*v[7],hit->end*v[7],
                                                 center.x(),center.y(),center.z(),real(active[cell])});
                        });
                    } });
            const auto leaves = ExchangeRecords(context, crossings, back);
            std::vector<Segment> segments;
            context->LocalStage([&]
                                {
                const auto read=leaves.rows.Read();
                for (int peer=0;peer<mpi.size;++peer)
                    for (index i=leaves.sourceOffsets[peer];i<leaves.sourceOffsets[peer+1];++i)
                    {
                        const auto *v=read.View().Row(i);
                        rays.at(size_t(v[0])).stations.push_back({peer,int(v[1]),0,0,v[2],v[3],tPointConstMap(v+4),v[7]>0});
                    }
                for (auto &r:rays)
                {
                    const auto &q=sites[r.site];
                    auto &s=r.stations;
                    std::sort(s.begin(),s.end(),[](const auto &a,const auto &b){return a.begin<b.begin;});
                    DNDS_check_throw_info(!s.empty(),"missing immersed ray support");
                    real previous=0;
                    int depth=0;
                    const real tol=128*std::numeric_limits<real>::epsilon()*r.high;
                    for (auto &x:s)
                    {
                        DNDS_check_throw_info(std::abs(x.begin-previous)<=tol && x.end>x.begin,
                                              "gap or duplicate in immersed ray ownership");
                        previous=x.end;
                        x.depth=depth++;
                        const tPoint offset=x.center-q.point;
                        x.height=offset.dot(q.normal);
                        x.active=x.active && x.height>0 && x.height>=x.begin && x.height<=x.end &&
                            (offset-x.height*q.normal).norm()<=search.maxCenterOffset*length;
                        if (!x.active) continue;
                        segments.push_back({q.point,q.point+x.height*q.normal,q.body,q.primitive});
                        segments.push_back({q.point,x.center,q.body,q.primitive});
                    }
                } });
            const auto visible = Visible(source, wall, segments);
            context->LocalStage([&]
                                {
                size_t j=0;
                for (auto &ray:rays)
                    for (auto &x:ray.stations)
                        if (x.active)
                        {
                            x.active=visible.at(j)&&visible.at(j+1);
                            j+=2;
                        } });
        }

        template <class T>
        R::Array<T> ArrayOf(const std::vector<T> &items)
        {
            return R::BuildArrayRows<T>(items.size(), [](size_t)
                                        { return 1; }, [&](size_t i, auto row)
                                        { row[0] = items[i]; }, 1);
        }

        template <int dim>
        ImmersedColumnPlan Build(const FiniteVolume &fv, const CartesianDomainSource<dim> &source)
        {
            const auto context = fv.Metrics().Communication();
            const MPIInfo mpi(context->Communicator());
            const auto &wall = *fv.PreparedGeometry().Immersed();
            const auto &settings = fv.Settings();
            const auto &model = settings.numerics.wallModel;
            const auto &search = model.search;
            const auto &sites = ImmersedObservations::Of(fv).Sites();
            std::vector<Ray> rays;
            context->LocalStage([&]
                                {
                for (auto zone:search.zones)
                    DNDS_check_throw_info(wall.HasZone(zone),"wall search must target immersed zones");
                for (size_t i=0;i<sites.size();++i)
                {
                    const auto &q=sites[i];
                    const auto &bc=settings.boundaries.at(std::to_string(q.zone));
                    const bool selected=std::find(search.zones.begin(),search.zones.end(),q.zone)!=search.zones.end();
                    const bool eligible=bc.kind=="noSlipWall" && bc.thermal=="isothermal" && bc.temperature>0;
                    DNDS_check_throw_info(!selected || eligible,"immersed wall model needs a stationary isothermal wall");
                    if (!eligible || (!search.zones.empty() && !selected)) continue;
                    real lo=search.minHeight,hi=search.maxHeight;
                    for (const auto &region:search.regions)
                    {
                        if (region.zone!=-1 && region.zone!=q.zone) continue;
                        const tPoint x=q.point/model.referenceLength;
                        if ((x.array()<tPointConstMap(region.lower.data()).array()).any() ||
                            (x.array()>tPointConstMap(region.upper.data()).array()).any()) continue;
                        lo=region.minHeight;hi=region.maxHeight;break;
                    }
                    rays.push_back({index(i),lo*model.referenceLength,hi*model.referenceLength,{}});
                }
                std::stable_sort(rays.begin(),rays.end(),[&](const auto &a,const auto &b){
                    return sites[a.site].faceRow<sites[b.site].faceRow;
                }); });
            DNDS_check_throw_info(MPI::AllreduceValue<MPI::Reduction::Sum>(index(rays.size()), mpi.comm) > 0,
                                  "empty immersed wall-model selection");
            Trace(source, wall, sites, search, model.referenceLength, rays);
            R::Array<ImmersedColumn> columnRows;
            R::Array<WallModel::PointRow> stationRows;
            R::Array<ImmersedFaceColumns> faceRows;
            index remote = 0;
            std::vector<R::RowRequest> requests;
            context->LocalStage([&]
                                {
                std::map<std::pair<int,int>,int> slots;
                const auto insert=[&](const Station &s){
                    auto [it,added]=slots.try_emplace({s.donor,s.cell},Slot(requests.size()));
                    if (added)
                    {
                        requests.push_back({s.donor,s.cell,it->second});
                        remote+=s.donor!=mpi.rank;
                    }
                    return it->second;
                };
                const auto read=source.space.Mesh().AcquireRead();
                const auto grid=read.HostView();
                const auto records=fv.ReadBoundaryFaces();
                const bool modal=settings.numerics.reconstruction=="variational";
                std::map<index,std::pair<index,index>> ranges;
                if (modal)
                {
                    const auto points=fv.BoundaryPoints();
                    for (index j=0;j<index(points.size());++j)
                    {
                        auto &range=ranges[points[j].face];
                        if (!range.second) range.first=j;
                        DNDS_check_throw_info(j==range.first+range.second,"disjoint quadrature row range");
                        ++range.second;
                    }
                }
                std::vector<ImmersedColumn> columns;
                std::vector<WallModel::PointRow> stations;
                std::vector<ImmersedFaceColumns> faces;
                index last=-1;
                for (auto &r:rays)
                {
                    const auto &q=sites[r.site];
                    if (last!=q.faceRow)
                    {
                        const auto &row=records.View()(q.faceRow,0);
                        const auto n=modal?ranges.at(row.face).second:1;
                        const auto first=modal?ranges.at(row.face).first:q.faceRow;
                        DNDS_check_throw_info(first>=0 && n>0,"invalid immersed face quadrature");
                        faces.push_back({index(columns.size()),index(columns.size()),first,n,std::pow(grid.FaceSide(row.face),dim-1)});
                        last=q.faceRow;
                    }
                    ++faces.back().end;
                    ImmersedColumn c;
                    c.site=r.site;
                    c.area=q.weight;
                    c.wall={{q.normal.x(),q.normal.y(),q.normal.z()},settings.boundaries.at(std::to_string(q.zone)).temperature};
                    std::vector<Station> eligible;
                    for (const auto &s:r.stations)
                    {
                        if (!s.active) continue;
                        if (c.molecular<0) {c.molecular=insert(s);c.height=s.height;}
                        if (s.depth>=search.skipLayers && s.height>=r.low && s.height<=r.high) eligible.push_back(s);
                    }
                    WallModel::SelectStations(eligible,search.stations);
                    c.first=stations.size();
                    int previous=-2;
                    for (const auto &s:eligible)
                    {
                        stations.push_back({insert(s),s.depth==previous+1,s.height});
                        previous=s.depth;
                    }
                    c.end=stations.size();
                    columns.push_back(c);
                }
                columnRows=ArrayOf(columns);
                stationRows=ArrayOf(stations);
                faceRows=ArrayOf(faces); });
            R::RowTransferPlan route(context, source.numbering->Cells().NumOwned(), index(requests.size()), requests);
            return {std::move(columnRows), std::move(stationRows), std::move(faceRows), std::move(route), index(sites.size()), remote};
        }
    }

    ImmersedColumnPlan ImmersedColumnPlan::Prepare(const FiniteVolume &fv)
    {
        return fv.PreparedGeometry().VisitSource([&](const auto &source) -> ImmersedColumnPlan
                                                 {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>,ssp<Geom::UnstructuredMesh>>)
                throw std::logic_error("immersed column search requires Cartesian tree");
            else return Build(fv,source); });
    }
}
