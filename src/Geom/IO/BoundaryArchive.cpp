#include "Geom/IO/BoundaryCGNS.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Boundary/BoundaryGeometryData.hpp"
#include "Geom/IO/NativeMeshArchive.hpp"
#include "Geom/IO/ArchiveProtocol.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace DNDS::Geom
{
    namespace
    {
        // The saved body selection is frozen. An archive with permuted
        // labels or duplicate piece IDs must not silently change contacts.
        void ValidatePieces(const BoundaryGeometry &wall, const MPIInfo &mpi)
        {
            auto context = wall.DistributionContext();
            std::vector<std::array<index, 1>> ids;
            std::vector<std::vector<index>> buckets;
            std::vector<index> totals;
            real localSeamOffset = 0;
            context->LocalStage([&]
                                {
                buckets.resize(mpi.size);
                totals.resize(wall.Bodies().size());
                std::map<index,index> selection;
                for(size_t i=0;i<wall.Bodies().size();++i)
                    for(auto label:wall.Bodies()[i].selectedLabels){
                        const auto entry=selection.emplace(label,index(i));
                        DNDS_check_throw_info(entry.second || entry.first->second==index(i),"ambiguous archived wall selection");
                    }
                struct Side { real lower, upper, seam; };
                std::map<index, Side> sides;
                if (wall.Symmetry())
                {
                    const auto labels = wall.CellLabels().Read();
                    for (index cell = 0; cell < wall.Mesh().NumCell(); ++cell)
                    {
                        tSmallCoords coordinates;
                        wall.Mesh().GetCoordsOnCell(cell, coordinates);
                        Side side{std::numeric_limits<real>::infinity(), -std::numeric_limits<real>::infinity(), 0};
                        for (index node = 0; node < coordinates.cols(); ++node)
                        {
                            const real d = wall.Symmetry()->Distance(coordinates.col(node));
                            DNDS_check_throw_info(std::isfinite(d), "nonfinite archived wall symmetry distance");
                            side.lower = std::min(side.lower, d);
                            side.upper = std::max(side.upper, d);
                            if (std::abs(d) <= wall.Symmetry()->tolerance) side.seam = std::max(side.seam, std::abs(d));
                        }
                        DNDS_check_throw_info(sides.emplace(labels.View()(cell, 1), side).second, "duplicate archived source primitive identity");
                    }
                }
                for(index row=0;row<wall.Size();++row)
                {
                    const auto record=wall.Primitive(row);
                    index body=-1;
                    for(index start:{record.sectionLabel,record.boundaryLabel})
                        for(index label=start;label>=0;label=wall.Labels().at(label).parent)
                        {
                            const auto it=selection.find(label);
                            if(it==selection.end())continue;
                            DNDS_check_throw_info(body<0 || body==it->second,"overlapping archived wall selections");
                            body=it->second;
                        }
                    if (body >= 0 && wall.Symmetry())
                    {
                        DNDS_check_throw_info(record.sourceType != Elem::Quad4,
                                              "archived symmetry requires original BAR2 or TRI3 facets");
                        const auto side = sides.at(record.id - record.piece);
                        const real tolerance = wall.Symmetry()->tolerance;
                        DNDS_check_throw_info(!(side.lower < -tolerance && side.upper > tolerance) &&
                                                  (side.lower < -tolerance || side.upper > tolerance),
                                              "archived wall facet crosses or lies on the logical symmetry seam");
                        if (side.upper <= tolerance) body = -1;
                        else localSeamOffset = std::max(localSeamOffset, side.seam);
                    }
                    DNDS_check_throw_info(record.bodyId==(body<0 ? -1 : wall.Bodies().at(body).id),"archive cell selection differs from metadata");
                    if(body>=0)++totals[body];
                    ids.push_back({record.id});
                    buckets[record.id%mpi.size].push_back(row);
                } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum, index>({totals.data(), totals.size()}, mpi.comm);
            if (wall.Symmetry())
            {
                const auto globalSeamOffset = MPI::AllreduceValue<MPI::Reduction::Max>(localSeamOffset, mpi.comm);
                DNDS_check_throw_info(globalSeamOffset == wall.Symmetry()->maximumSeamOffset,
                                      "archived symmetry seam provenance differs from source coordinates");
            }
            for (size_t i = 0; i < totals.size(); ++i)
                DNDS_check_throw_info(totals[i] == wall.Bodies()[i].primitives, "archive body primitive count differs from metadata");
            const auto owned = Setup::ExchangeRecords(context, ids, std::move(buckets));
            context->LocalStage([&]
                                {
                auto rows=owned.rows.Read();
                std::set<index> unique;
                for(index row=0;row<index(owned.rows.RowCount());++row)
                    DNDS_check_throw_info(unique.insert(rows.View()(row,0)).second,"duplicate distributed wall primitive ID"); });
        }

        void ValidateLabels(const MPIInfo &mpi, const NativeOwnedMeshData &owned,
                            const Runtime::Array<index> &labels)
        {
            ArchiveProtocol::Local(mpi, [&]
                                   {
                const auto &ids = owned.ids.at(EntityKind::Cell);
                DNDS_check_throw_info(labels.RowCount() == ids.RowCount(), "wall label and cell partitions differ");
                const auto label = labels.Read();
                const auto id = ids.Read();
                for (index row = 0; row < labels.RowCount(); ++row)
                    DNDS_check_throw_info(label.View().RowSize(row) == 6 && id.View().RowSize(row) == 1 &&
                                              label.View()(row, 0) == id.View()(row, 0),
                                          "wall label does not match persistent cell identity"); });
        }
    }

    void WriteBoundaryArchive(const BoundaryGeometry &wall, const std::string &path)
    {
        auto context = wall.DistributionContext();
        DNDS_check_throw_info(context, "wall archive requires distributed geometry");
        const MPIInfo mpi(context->Communicator());
        BoundaryCGNSOptions options;
        options.physicalDimension = wall.PhysicalDimension();
        auto control = Detail::WallControl(mpi, path, options, context);
        auto owned = NativeMeshAssembler::CaptureOwned(*wall.Mesh().CurrentNativeState(), mpi, NativeMeshAssembler::CaptureScope::Primary);
        ValidateLabels(mpi, owned, wall.CellLabels());
        std::string metadata;
        control->LocalStage([&]
                            { metadata = Detail::EncodeWallMetadata(wall); });
        Runtime::Detail::IOAgree(metadata, mpi, false);
        auto serializer = std::make_shared<Serializer::SerializerH5>(mpi);
        serializer->OpenFile(path, false);
        WriteNativeMeshArchive(owned, mpi, serializer, "meshPart");
        serializer->CreatePath("wall");
        serializer->GoToPath("wall");
        serializer->WriteString("metadata_json", metadata);
        serializer->WriteString("mesh_namespace", owned.identity.meshNamespace);
        serializer->WriteIndex("writer_ranks", mpi.size);
        Runtime::WriteArray(wall.CellLabels(), serializer, "cell_labels", mpi);
        serializer->CloseFile();
    }

    BoundaryGeometry ReadBoundaryArchive(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                         std::shared_ptr<Runtime::CommunicationContext> communication)
    {
        auto control = Detail::WallControl(mpi, path, options, communication);
        auto serializer = std::make_shared<Serializer::SerializerH5>(mpi);
        control->LocalStage([&]
                            {
            std::ifstream probe(path,std::ios::binary);
            DNDS_check_throw_info(probe.good(),"wall archive is not readable"); });
        serializer->OpenFile(path, true);
        const auto groups = serializer->ListCurrentPath();
        control->Preflight(groups.count("meshPart") && groups.count("wall"), "expected a bare-wall archive with meshPart and wall");
        serializer->GoToPath("wall");
        const auto fields = serializer->ListCurrentPath();
        control->Preflight(fields.count("metadata_json") && fields.count("mesh_namespace") &&
                               fields.count("writer_ranks") && fields.count("cell_labels"),
                           "missing required wall archive field");
        std::string metadata, meshNamespace;
        index writerRanks = 0;
        serializer->ReadString("metadata_json", metadata);
        serializer->ReadString("mesh_namespace", meshNamespace);
        serializer->ReadIndex("writer_ranks", writerRanks);
        auto data = std::make_shared<Detail::BoundaryGeometryData>();
        control->LocalStage([&]
                            {
            DNDS_check_throw_info(writerRanks > 0, "invalid wall archive writer count");
            Detail::DecodeWallMetadata(metadata, *data, options);
            data->distribution = control; });
        const bool recut = options.repartition || writerRanks != mpi.size;
        const auto partition = recut ? Serializer::ArrayGlobalOffset_EvenSplit : Serializer::ArrayGlobalOffset_Unknown;
        data->cellLabels = Runtime::ReadArray<index>(serializer, "cell_labels", mpi, partition);
        serializer->GoToPath("/");
        auto owned = ReadNativeMeshArchiveOwned(mpi, serializer, "meshPart", partition);
        serializer->CloseFile();
        control->LocalStage([&]
                            { DNDS_check_throw_info(owned.dimension == data->dimension - 1 && !owned.periodic &&
                                                        owned.spaces.at(EntityKind::Cell).NumGlobal() == data->globalSourceElements &&
                                                        owned.identity.meshNamespace == meshNamespace,
                                                    "wall archive mesh namespace differs from wall metadata"); });
        ValidateLabels(mpi, owned, data->cellLabels);
        auto wall = Detail::PlaceWall(std::move(data), std::move(owned), mpi,
                                      recut ? BoundaryDistribution::Metis : BoundaryDistribution::ReaderOwned);
        ValidatePieces(wall, mpi);
        return wall;
    }
}
