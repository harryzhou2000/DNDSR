#include "MaterialWallDistance.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"

namespace DNDS::Geom::TreeOverset
{
    namespace
    {
        namespace R = Runtime;
        namespace Q = ElementsGeometry;
        using Context = std::shared_ptr<R::CommunicationContext>;
        using Values = R::Array<real>;
        using Ids = R::Array<index>;
        constexpr int competitionColumn = 3, numericalColumn = 7, nodeWidth = 11, facetWidth = 14;
        struct Facet
        {
            index id;
            int zone;
            tSmallCoords coordinates;
            std::vector<index> nodes;
        };

        bool Contains(const std::vector<int> &zones, int zone)
        {
            return std::binary_search(zones.begin(), zones.end(), zone);
        }

        // The material representation is independent of the search backend.
        // Preserve the fitted P1 center fan and persistent cell/slot identity.
        WallSelection Patches(int dim, const std::vector<Facet> &facets, const std::vector<int> &zones, const std::string &name)
        {
            WallSelection selected{name, dim, {}};
            for (const auto &f : facets)
            {
                if (!Contains(zones, f.zone))
                    continue;
                const auto &x = f.coordinates;
                if (x.cols() == 4)
                {
                    const tPoint center = x.rowwise().mean();
                    for (int j = 0; j < 4; ++j)
                    {
                        auto &p = selected.patches.emplace_back();
                        p.source = f.id;
                        p.piece = j;
                        p.xyz.col(0) = x.col(j);
                        p.xyz.col(1) = x.col((j + 1) % 4);
                        p.xyz.col(2) = center;
                    }
                }
                else
                {
                    auto &p = selected.patches.emplace_back();
                    p.source = f.id;
                    p.xyz.leftCols(dim) = x;
                }
            }
            return selected;
        }

        Values ReadRows(const Context &context, const Serializer::SerializerBaseSSP &file,
                        const std::string &name, const Ids &ids, int width)
        {
            const MPIInfo mpi(context->Communicator());
            index total = 0;
            file->ReadIndex(name + "_count", total);
            DNDS_check_throw_info(total == MPI::AllreduceValue<MPI::Reduction::Sum>(index(ids.RowCount()), mpi.comm),
                                  "wrong fitted wall archive " + name + " count");
            const auto split = EvenSplitRange(mpi.rank, mpi.size, total);
            const Serializer::ArrayGlobalOffset part{split.second - split.first, split.first};
            const auto from = R::ReadArray<index>(file, name + "_ids", mpi, part);
            const auto data = R::ReadArray<real>(file, name, mpi, part);
            context->Preflight(!data.Layout().IsVariable() && data.Layout().Width() == width,
                               "invalid fitted wall archive row shape");
            Values result(R::RowLayout::Dense(ids.RowCount(), width));
            const auto route = R::BuildRowTransferById(context, from, ids, true);
            R::PayloadPlan(route, data.Layout(), result.Layout(), R::ElementSchema::For<real>())
                .Bind(data, result, R::TransferTransport::Direct, {R::TransferMode::Transient, context, 0})
                .Begin()
                .Wait();
            return result;
        }

        void WriteRows(const MPIInfo &mpi, const Serializer::SerializerBaseSSP &file, const std::string &name,
                       const Ids &ids, const Values &rows)
        {
            file->WriteIndex(name + "_count", MPI::AllreduceValue<MPI::Reduction::Sum>(index(ids.RowCount()), mpi.comm));
            R::WriteArray(ids, file, name + "_ids", mpi);
            R::WriteArray(rows, file, name, mpi);
        }
    }

    MaterialWallDistance MaterialWallDistance::Prepare(UnstructuredMesh &mesh, int dimension, WallDistanceInput input)
    {
        const auto mpi = mesh.getMPI();
        const auto context = R::CommunicationContext::Duplicate(mpi.comm);
        SortUnique(input.competition);
        SortUnique(input.noSlip);
        const bool numerical = !input.noSlip.empty();
        const auto legacyHeader = nlohmann::ordered_json{{"format", "DNDS.materialWallDistance.1"}, {"dimension", dimension}, {"domain", input.domain}, {"competition", input.competition}, {"noSlip", input.noSlip}, {"frame", "unposed mesh coordinates"}, {"units", "mesh length"}, {"error", input.uncertainty}}.dump();
        auto schema = nlohmann::ordered_json::parse(legacyHeader);
        schema["format"] = "DNDS.materialWallDistance.2";
        schema["representation"] = "P1-center-fan";
        schema["tie"] = "persistent-cell-slot-piece";
        schema["uncertainty"] = "absolute-represented-minimum";
        const auto header = schema.dump();
        Setup::AgreeControl(context, header);
        Setup::AgreeControl(context, input.archive);
        Setup::AgreeControl(context, std::array<uint64_t, 1>{input.read});
        context->Preflight((dimension == 2 || dimension == 3) && !input.domain.empty() && !input.competition.empty() &&
                               std::isfinite(input.uncertainty) && input.uncertainty >= 0 && (!input.read || !input.archive.empty()),
                           "invalid fitted wall field source, selection or error bound");
        const auto space = mesh.Entities(EntityKind::Node);
        const index n = space.NumOwned();
        std::vector<Facet> facets;
        Ids nodeIds(R::RowLayout::Dense(n, 1)), facetIds;
        Values nodes(R::RowLayout::Dense(n, nodeWidth)), walls;
        real extent = 0;
        context->LocalStage([&]
                            {
            const auto lease = mesh.AcquireRead(MeshReadRequirements::CellFlux());
            const auto view = lease.HostView();
            auto ids = nodeIds.Write();
            auto x = nodes.Write();
            for (index row = 0; row < n; ++row)
            {
                ids.View()(row,0) = mesh.OriginalEntityId(EntityKind::Node,row);
                const tPoint p = view.Coord(row);
                DNDS_check_throw_info(p.allFinite(),"nonfinite material coordinate");
                extent = std::max(extent,p.cwiseAbs().maxCoeff());
                auto dst = x.View().Row(row);
                std::copy_n(p.data(),3,dst);
                std::fill_n(dst+3,nodeWidth-3,0.);
            }
            for (index row = 0; row < view.NumCell(); ++row)
            {
                const auto faces = view.CellFaces(row);
                for (index slot = 0; slot < index(faces.size()); ++slot)
                {
                    const auto face = faces[slot];
                    const int zone = view.GetFaceZone(face);
                    if (!Contains(input.competition,zone) && !Contains(input.noSlip,zone)) continue;
                    const index parent = mesh.OriginalEntityId(EntityKind::Cell,row);
                    DNDS_check_throw_info(parent >= 0 && slot < 8 && parent <= (INT64_MAX-slot)/8,"invalid material wall parent");
                    auto &f = facets.emplace_back();
                    f.id = parent*8+slot;
                    f.zone = zone;
                    view.GetCoordsOnFace(face,f.coordinates);
                    const auto vertices = view.FaceNodes(face);
                    f.nodes.assign(vertices.begin(),vertices.end());
                    DNDS_check_throw_info((dimension == 2 && vertices.size() == 2) ||
                        (dimension == 3 && (vertices.size() == 3 || vertices.size() == 4)), "expected P1 fitted wall");
                }
            }
            facetIds = Ids(R::RowLayout::Dense(facets.size(),1));
            walls = Values(R::RowLayout::Dense(facets.size(),facetWidth));
            auto keys = facetIds.Write();
            auto data = walls.Write();
            for (size_t i = 0; i < facets.size(); ++i)
            {
                const auto &f = facets[i];
                keys.View()(i,0) = f.id;
                auto dst = data.View().Row(i);
                std::fill_n(dst,facetWidth,0.);
                dst[0] = f.zone;
                dst[1] = f.coordinates.cols();
                std::copy_n(f.coordinates.data(),f.coordinates.size(),dst+2);
            } });
        const real length = 4 * MPI::AllreduceValue<MPI::Reduction::Max>(extent, mpi.comm);
        context->Preflight(std::isfinite(length) && length > 0, "invalid fitted geometry extent");
        if (input.read)
        {
            auto file = std::make_shared<Serializer::SerializerH5>(mpi);
            file->OpenFile(input.archive, true);
            std::string stored;
            file->ReadString("metadata", stored);
            context->Preflight(stored == header || (input.search.backend == "automatic" && stored == legacyHeader), "incompatible wall archive body, units, frame, wall subset or error");
            auto values = ReadRows(context, file, "nodes", nodeIds, nodeWidth);
            auto boundaries = ReadRows(context, file, "facets", facetIds, facetWidth);
            file->CloseFile();
            context->LocalStage([&]
                                {
                const auto saved = values.Read(), current = nodes.Read();
                for (index i = 0; i < n; ++i)
                    DNDS_check_throw_info(std::equal(saved.View().Row(i),saved.View().Row(i)+3,current.View().Row(i)),
                                          "stale fitted wall archive node geometry");
                const auto a = boundaries.Read(), b = walls.Read();
                for (size_t i = 0; i < facets.size(); ++i)
                    DNDS_check_throw_info(std::equal(a.View().Row(i),a.View().Row(i)+facetWidth,b.View().Row(i)),
                                          "stale fitted wall archive patch topology"); });
            nodes = std::move(values);
        }
        else
        {
            std::vector<WallSelection> sets;
            auto search = input.search;
            if (search.backend == "automatic")
                search.backend = "pointQuery";
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(search.backend!="legacyReplicated","fitted fields require a certified nearest backend");
                sets.push_back(Patches(dimension,facets,input.competition,"competition"));
                if(numerical && input.noSlip!=input.competition)
                    sets.push_back(Patches(dimension,facets,input.noSlip,"numerical")); });
            auto values = mesh.SearchNodeWallDistance(sets, search, input.execution);
            context->LocalStage([&]
                                {
                auto write=nodes.Write();
                for(size_t field=0;field<values.size();++field)
                    for(index row=0;row<n;++row)
                    {
                        auto &hit=values[field].owned[row];
                        DNDS_check_throw_info(hit.Certified(),"missing or uncertified material wall distance");
                        hit.AddError(16*std::numeric_limits<real>::epsilon()*length);
                        hit.AddError(input.uncertainty);
                        auto out=write.View().Row(row)+(field ? numericalColumn : competitionColumn);
                        std::copy_n(hit.displacement.data(),3,out);
                        out[3]=hit.absoluteError;
                    } });
        }
        const int second = input.noSlip == input.competition ? competitionColumn : numericalColumn;
        const bool distinct = numerical && input.noSlip != input.competition;
        MaterialWallDistance result{Values(R::RowLayout::Dense(n, distinct ? 4 : 2)), Values(R::RowLayout::Dense(n, 3))};
        context->LocalStage([&]
                            {
            const auto read = nodes.Read();
            auto scalars = result.nodal.Write(), vectors = result.numerical.Write();
            for (index i = 0; i < n; ++i)
            {
                const auto row = read.View().Row(i);
                for (int field = 0; field < (distinct ? 2 : 1); ++field)
                {
                    const int col = field ? second : competitionColumn;
                    const real d = tPointConstMap(row+col).norm();
                    const real e = row[col+3];
                    DNDS_check_throw_info(std::isfinite(d) && d <= length && std::isfinite(e) && e >= input.uncertainty,
                                          "invalid fitted distance or uncertainty");
                    scalars.View()(i,2*field) = d;
                    scalars.View()(i,2*field+1) = e;
                }
                std::copy_n(row+second,3,vectors.View().Row(i));
                if (!numerical) vectors.View()(i,0) = std::pow(veryLargeReal,.25);
            } });
        const auto ghosts = EntityGhostMapping(space).TransferRows(space, result.nodal, R::ElementSchema::Arithmetic<real>());
        context->LocalStage([&]
                            {
            const auto owned = result.nodal.Read(), halo = ghosts.Read();
            for (const auto &f : facets)
                for (const auto i : f.nodes)
                {
                    const auto values = i < n ? owned.View()[i] : halo.View()[i-n];
                    for (int field = 0; field < (distinct ? 2 : 1); ++field)
                        if (Contains(field ? input.noSlip : input.competition,f.zone))
                            DNDS_check_throw_info(values[2*field] <= 64*std::numeric_limits<real>::epsilon()*length,
                                                  "nonzero fitted distance on a selected wall node");
                } });
        if (!input.read && !input.archive.empty())
        {
            auto file = std::make_shared<Serializer::SerializerH5>(mpi);
            file->OpenFile(input.archive, false);
            file->WriteString("metadata", header);
            WriteRows(mpi, file, "nodes", nodeIds, nodes);
            WriteRows(mpi, file, "facets", facetIds, walls);
            file->CloseFile();
        }
        return result;
    }
}
