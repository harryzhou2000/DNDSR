#include "Cauchy/Discretization/FiniteVolumeReconstructionStateInternal.hpp"
#include "Cauchy/Core/FieldMigration.hpp"

namespace DNDS::Cauchy
{
    BoundaryInputs FiniteVolume::TransferBoundaryInputs(const FiniteVolume &source, const BoundaryInputs &input,
                                                        CFV::DerivedDataTransfer &transfer, BoundaryMigrationCache &cache,
                                                        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers) const
    {
        for (const auto &entry : cache)
            if (input.SamePublication(entry.first))
                return entry.second;
        if (!input.IsPublished())
            return BuildBoundaryInputs(std::move(workers));
        auto moved = TransferBoundaryPackets(source, {input}, transfer, std::move(workers));
        cache.emplace_back(input, moved.front());
        return std::move(moved.front());
    }

    std::vector<BoundaryInputs> FiniteVolume::TransferBoundaryPackets(
        const FiniteVolume &source, const std::vector<BoundaryInputs> &inputs, CFV::DerivedDataTransfer &transfer,
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers) const
    {
        std::vector<BoundaryInputs> results;
        const auto &context = transfer.Cells().Context();
        if (transfer.IsCartesian())
        {
            context->LocalStage([&]
                                {
                const auto noInterfaces = [](const FiniteVolume &owner)
                {
                    for (const auto &point : owner.BoundaryFaces()) if (point.interface) return false;
                    for (const auto &point : owner.BoundaryPoints()) if (point.interface) return false;
                    return true;
                };
                DNDS_check_throw_info(PreparedGeometry().IsCartesian() && source.PreparedGeometry().IsCartesian() &&
                                      noInterfaces(source) && noInterfaces(*this),
                                      "Cartesian redistribution does not support coupled interface receivers");
                // Physical-only packets have no transported interface rows.
                for (const auto &input : inputs)
                {
                    source.ValidateBoundaryInputs(input, input.Time());
                    DNDS_check_throw_info(input.InterfaceSources().empty(), "Cartesian redistribution does not support coupled interface payloads");
                    auto &result = results.emplace_back(BuildBoundaryInputs(workers));
                    PublishBoundaryInputs(result, input.Time(), input.Epoch());
                } });
            return results;
        }
        namespace R = Runtime;
        struct Row
        {
            index packet;
            bool center;
            BoundaryPoint geometry;
        };
        struct Rows
        {
            std::vector<index> prefix{0};
            std::vector<Row> rows;
        };
        const auto layout = [](const FiniteVolume &fv, Geom::UnstructuredMesh &mesh)
        {
            Rows result;
            const auto access = mesh.AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto view = access.HostView();
            std::vector<std::vector<Row>> parents(size_t(view.NumBnd()));
            const auto append = [&](const auto &points, bool center)
            {
                for (index row = 0; row < index(points.size()); ++row)
                    if (points[row].interface)
                    {
                        const auto boundaries = view.FaceBoundaries(points[row].face);
                        DNDS_check_throw_info(boundaries.size() == 1 && boundaries[0] >= 0 && boundaries[0] < view.NumBnd(),
                                              "interface migration needs its authoritative owned boundary parent");
                        parents[size_t(boundaries[0])].push_back({row, center, points[row]});
                    }
            };
            append(fv.BoundaryPoints(), false);
            append(fv.BoundaryFaces(), true);
            for (const auto &parent : parents)
            {
                result.rows.insert(result.rows.end(), parent.begin(), parent.end());
                result.prefix.push_back(IndexBounds::Cast<index>(result.rows.size(), "boundary migration rows"));
            }
            return result;
        };
        // One child order, one set of geometry keys and one payload for
        // every retained publication in this domain. Shields are independent
        // scalar fields outside the equation schema.
        struct Columns
        {
            const R::Array<real> &oldQuad, &oldCenter;
            R::Array<real> &newQuad, &newCenter;
            index column, width;
        };
        std::vector<Columns> columns;
        Rows old, next;
        R::Array<real> packed, received;
        index width = 7;
        context->LocalStage([&]
                            {
            old = layout(source, *transfer.Mesh().SourceMesh());
            next = layout(*this, *transfer.Mesh().DestinationMesh());
            const auto add = [&](const auto &q, const auto &c, auto &nextQ, auto &nextC)
            {
                const index n = q.Layout().Width();
                DNDS_check_throw_info(c.Layout().Width() == n && nextQ.Layout().Width() == n && nextC.Layout().Width() == n,
                                      "interface migration changed packet width");
                columns.push_back({q, c, nextQ, nextC, width, n});
                width = IndexBounds::Add<index>(width, n, "interface packet columns");
            };
            results.reserve(inputs.size());
            for (const auto &input : inputs)
            {
                source.ValidateBoundaryInputs(input, input.Time());
                auto &result = results.emplace_back(BuildBoundaryInputs(workers));
                DNDS_check_throw_info(bool(result._shields) == bool(input._shields) &&
                                      result._quadrature.PhysicalFieldNumber() == input._quadrature.PhysicalFieldNumber(),
                                      "interface migration changed packet layout");
                for (index field = 0; field < input._quadrature.PhysicalFieldNumber(); ++field)
                    add(input._quadrature.PhysicalField(field).Owned(), input._faceCenters.PhysicalField(field).Owned(),
                        result._quadrature.PhysicalField(field).Owned(), result._faceCenters.PhysicalField(field).Owned());
                if (input._shields)
                    add(input._shields->quadrature, input._shields->centers, result._shields->quadrature, result._shields->centers);
            }
            packed = R::Array<real>(R::RowLayout::Dense(old.rows.size(), width));
            received = R::Array<real>(R::RowLayout::Dense(next.rows.size(), width));
            auto write = packed.Write();
            const auto values = write.View();
            for (index i = 0; i < index(old.rows.size()); ++i)
            {
                for (int d = 0; d < 3; ++d)
                {
                    values(i, d) = old.rows[i].geometry.point[d];
                    values(i, d + 3) = old.rows[i].geometry.normal[d];
                }
                values(i, 6) = old.rows[i].center;
            }
            for (const auto &field : columns)
            {
                const auto quad = field.oldQuad.To(R::Device::Host());
                const auto center = field.oldCenter.To(R::Device::Host());
                const auto qr = quad.Read(), cr = center.Read();
                const auto q = qr.View(), c = cr.View();
                for (index i = 0; i < index(old.rows.size()); ++i)
                    for (index j = 0; j < field.width; ++j)
                        values(i, field.column + j) = old.rows[i].center ? c(old.rows[i].packet, j) : q(old.rows[i].packet, j);
            } });
        const auto parent = transfer.Mesh().ParentRows(Geom::EntityKind::Bnd);
        const CFV::ParentRangeTransfer ranges(parent, std::move(old.prefix));
        ranges.Copy(packed, received, width);
        parent.Context()->LocalStage([&]
                                     {
            DNDS_check_throw_info(ranges.DestinationOffsets() == next.prefix, "interface child rule changed during redistribution");
            std::vector<index> permutation(next.rows.size());
            const auto read = received.Read();
            const auto values = read.View();
            for (size_t b = 0; b + 1 < next.prefix.size(); ++b)
            {
                std::vector<bool> used(size_t(next.prefix[b + 1] - next.prefix[b]), false);
                for (index i = next.prefix[b]; i < next.prefix[b + 1]; ++i)
                {
                    index match = -1;
                    for (index j = next.prefix[b]; j < next.prefix[b + 1]; ++j)
                    {
                        if (used[size_t(j - next.prefix[b])] || values(j, 6) != real(next.rows[i].center)) continue;
                        real error = 0, scale = 1;
                        for (int d = 0; d < 3; ++d)
                        {
                            error = std::max(error, std::abs(values(j, d) - next.rows[i].geometry.point[d]));
                            error = std::max(error, std::abs(values(j, d + 3) - next.rows[i].geometry.normal[d]));
                            scale = std::max(scale, std::abs(next.rows[i].geometry.point[d]));
                        }
                        if (error < 1e-11 * scale) { match = j; break; }
                    }
                    DNDS_check_throw_info(match >= 0, "interface point order/frame has no same-geometry correspondence");
                    used[size_t(match - next.prefix[b])] = true;
                    permutation[i] = match;
                }
            }
            for (auto &field : columns)
            {
                auto quad = field.newQuad.To(R::Device::Host());
                auto center = field.newCenter.To(R::Device::Host());
                {
                    auto qw = quad.Write(), cw = center.Write();
                    const auto q = qw.View(), c = cw.View();
                    for (index i = 0; i < index(next.rows.size()); ++i)
                        for (index j = 0; j < field.width; ++j)
                            (next.rows[i].center ? c(next.rows[i].packet, j) : q(next.rows[i].packet, j)) =
                                values(permutation[i], field.column + j);
                }
                field.newQuad.CopyFrom(quad, {Device(), nullptr}).Wait();
                field.newCenter.CopyFrom(center, {Device(), nullptr}).Wait();
                const auto bytes = IndexBounds::Multiply<uint64_t>(field.width, sizeof(real), "interface field bytes");
                transfer.Record("Cauchy/interface/frozen", IndexBounds::Multiply<uint64_t>(next.rows.size(), bytes, "interface bytes"), true);
            }
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                auto origins = inputs[i].InterfaceSources();
                for (auto &origin : origins)
                {
                    // Preserve identity without pinning old donor storage.
                    origin.routeOwner = std::make_shared<const uint64_t>(origin.routeGeneration);
                    origin.localDonor.reset();
                }
                PublishBoundaryInputs(results[i], inputs[i].Time(), inputs[i].Epoch(), std::move(origins));
            } });
        return results;
    }

    void FiniteVolume::CollectReconstructionTransfer(FieldMigrationBatch &fields, size_t slot, ReconstructionState &destination,
                                                     const ReconstructionState &source, CFV::DerivedDataTransfer &transfer) const
    {
        DNDS_check_throw_info(destination.owner == _data && bool(destination.coefficients) == bool(source.coefficients) &&
                                  destination.distinctFinalized == source.distinctFinalized &&
                                  bool(destination.limitedVRHistory) == bool(source.limitedVRHistory),
                              "reconstruction migration changed representation");
        if (source.coefficients)
            fields.Add(slot, *this, transfer, *destination.coefficients, *source.coefficients);
        if (source.distinctFinalized && source.FinalizedCurrent())
            fields.Add(slot, *this, transfer, *destination.fluxCoefficients, *source.fluxCoefficients);
        if (source.limitedVRHistory)
            fields.Add(slot, *this, transfer, *destination.limitedVRHistory, *source.limitedVRHistory, "Cauchy/LVR/history");
    }

    void FiniteVolume::PublishReconstructionTransfer(ReconstructionState &destination, const ReconstructionState &source) const
    {
        DNDS_check_throw_info(destination.owner == _data, "foreign reconstruction migration destination");
        if (source.FinalizedCurrent())
            destination.PublishFinalized();
        else
        {
            destination.finalizedFrom.reset();
            destination.finalizedPublication.reset();
        }
        destination.newLimitedVRStage = source.newLimitedVRStage;
        destination.meanEpoch = source.meanEpoch;
    }
}
