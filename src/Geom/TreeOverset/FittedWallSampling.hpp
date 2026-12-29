#pragma once

#include "Geom/Geometry/WallDistanceSampling.hpp"
#include "ForegroundSnapshot.hpp"
#include "SpatialOverlay.hpp"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"

namespace DNDS::Geom::TreeOverset
{
    enum class NumericalWallSet : uint8_t
    {
        Empty,
        Competition,
        Separate
    };

    /// Frozen epoch data. Read local values from the native node field and
    /// use the existing geometry handles for the sparse imported suffix.
    template <int dim>
    struct FittedWallQuery
    {
        SpatialOverlay<dim> overlay;
        std::vector<NumericalWallSet> selection;
        Runtime::Array<index>::ReadLease support;
        std::optional<Runtime::Array<real>::ReadLease> numerical;

        FittedWallQuery(SpatialOverlay<dim> source, std::vector<NumericalWallSet> sets)
            : overlay(std::move(source)), selection(std::move(sets)), support(overlay.ReadLeafSupport()) {}

        /// Zero width means there is no additional numerical payload for
        /// this source. A row requested by several peers is packed once.
        DNDS_LOCAL_OPERATOR Runtime::Array<real> Pack() const
        {
            const auto &owned = overlay.Owned();
            std::vector<size_t> widths(owned.size());
            for (const auto &peer : overlay.SourceToGeometry().SendRows())
                for (index row : peer)
                    if (selection.at(owned.Body(size_t(row))) == NumericalWallSet::Separate)
                        widths.at(size_t(row)) = 16;
            Runtime::Array<real> values(Runtime::RowLayout::Ragged(widths));
            {
                auto write = values.Write();
                for (size_t i = 0; i < widths.size(); ++i)
                    if (widths[i])
                    {
                        const auto field = owned.NumericalDistance(i);
                        std::copy(field.begin(), field.end(), write.View().Row(i));
                    }
            }
            return values;
        }

        DNDS_LOCAL_OPERATOR void Bind(const Runtime::Array<real> &remote)
        {
            DNDS_check_throw_info(remote.RowCount() == overlay.HandleCount(), "missing fitted distance rows");
            for (size_t i = overlay.Owned().size(); i < remote.RowCount(); ++i)
            {
                const bool separate = selection.at(overlay.Body(index(i))) == NumericalWallSet::Separate;
                DNDS_check_throw_info(remote.Layout().RowSize(i) == (separate ? 16 : 0),
                                      "incomplete imported numerical distance");
            }
            numerical.emplace(remote.Read());
        }

        /// An entry owns its prepared material inverse, never a borrow of the
        /// transient row. A weak epoch key prevents reuse across publications
        /// without pinning the mesh for the lifetime of the worker.
        DNDS_LOCAL_OPERATOR ElementsGeometry::PointCellResult Locate(index handle, const MaterialCell &cell, const tPoint &point) const
        {
            namespace E = ElementsGeometry;
            if (cell.Geometry().GetCapabilities().preparation != E::P1Backend::Mapped)
                return overlay.Geometry(cell).PointCell(point);
            const auto materialPoint = overlay.Poses()[cell.body].Inverse(E::GeometryPoint::FromCoordinates(point));
            // A conservative cell box can hide a material miss even inside
            // the box. Resolve that case independently of the inverse budget.
            if (E::P1Surface::ClassifyValidatedVolume(cell.Geometry(), materialPoint) == E::QueryStatus::Outside)
                return {E::QueryStatus::Outside};
            struct Entry
            {
                index row = -1;
                std::weak_ptr<const void> publication;
                std::optional<E::PreparedP1Point> inverse;
            };
            thread_local std::array<Entry, 32> cache;
            auto &slot = cache[size_t(handle) % cache.size()];
            if (slot.row != handle || slot.publication.lock() != overlay.Publication())
            {
                auto inverse = E::PreparedP1Point::Prepare(cell.Geometry(), overlay.GeometrySettings());
                DNDS_check_throw_info(inverse.ValidateGeometry() == E::QueryStatus::Inside,
                                      "invalid mapped fitted distance source");
                slot = Entry{handle, overlay.Publication(), std::move(inverse)};
            }
            return slot.inverse->PointCell(materialPoint);
        }

        /// Sampling is local, including on dislocated ranks. A material
        /// miss gives the caller's explicit uncovered-distance warning.
        DNDS_LOCAL_OPERATOR std::optional<real> Sample(index leaf, const tPoint &point) const
        {
            std::optional<real> minimum;
            const ElementsGeometry::QueryBox query{point, point};
            for (const auto entry : support.BorrowRow(size_t(leaf)))
            {
                const auto field = selection.at(overlay.Body(entry));
                if (field == NumericalWallSet::Empty ||
                    !RootGeometry<dim>::Intersects(query, overlay.Bounds().at(size_t(entry))))
                    continue;
                auto cell = overlay.Cell(entry);
                const auto located = Locate(entry, cell, point);
                if (located.status == ElementsGeometry::QueryStatus::Outside)
                    continue;
                DNDS_check_throw_info(located.Contained(), "unresolved fitted distance on background leaf " + std::to_string(leaf));
                if (field == NumericalWallSet::Separate)
                {
                    const auto unpack = [&](const auto &values)
                    {
                        std::copy_n(values.begin(), 8, cell.distance.begin());
                        std::copy_n(values.begin() + 8, 8, cell.nodalError.begin());
                    };
                    if (size_t(entry) < overlay.Owned().size())
                        unpack(overlay.Owned().NumericalDistance(size_t(entry)));
                    else
                        unpack(numerical.value().BorrowRow(size_t(entry)));
                }
                real nominal = 0;
                ElementsGeometry::InterpolateScalar(located, cell.distance.data(), cell.nodalError.data(),
                                                    located.count, cell.interpolationError, &nominal);
                DNDS_check_throw_info(std::isfinite(nominal) && nominal >= 0, "invalid fitted wall interpolation");
                minimum = minimum ? std::min(*minimum, nominal) : nominal;
            }
            return minimum;
        }
    };

    /// Controller over all fitted bodies on the coupling group. Freeze the
    /// sampler at interval origin, including on replay. A separate numerical
    /// field reuses the unique import route with zero-width local slots.
    template <int dim>
    std::shared_ptr<WallDistanceSampling> PrepareWallSampling(
        SpatialOverlay<dim> overlay, const std::vector<std::optional<ForegroundSnapshot>> &snapshots,
        std::vector<NumericalWallSet> selection)
    {
        const auto context = overlay.Tree().Context();
        std::shared_ptr<FittedWallQuery<dim>> query;
        Setup::ControlRecord controls;
        const bool separate = std::find(selection.begin(), selection.end(), NumericalWallSet::Separate) != selection.end();
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(selection.size() == snapshots.size() && selection.size() == overlay.Poses().size(),
                                  "inconsistent fitted material descriptors");
            size_t rows = 0;
            for (size_t b = 0; b < snapshots.size(); ++b)
            {
                DNDS_check_throw_info(selection[b] == NumericalWallSet::Empty || selection[b] == NumericalWallSet::Competition ||
                                          selection[b] == NumericalWallSet::Separate, "invalid fitted distance source");
                controls.Append(uint64_t(selection[b]));
                if (!snapshots[b]) continue;
                const auto &material = snapshots[b]->cells;
                const auto offset = overlay.Owned().Offset(uint32_t(b), material);
                DNDS_check_throw_info(offset == rows, "wrong FG material order for the numerical wall field");
                rows += material.size();
                if (selection[b] == NumericalWallSet::Separate && !material.empty())
                    (void)material.NumericalDistance(0);
            }
            DNDS_check_throw_info(rows == overlay.Owned().size(), "incomplete material publication for wall sampling");
            query = std::make_shared<FittedWallQuery<dim>>(std::move(overlay), std::move(selection)); });
        controls.Agree(context);
        if (separate)
        {
            Runtime::Array<real> own;
            context->LocalStage([&]
                                { own = query->Pack(); });
            const auto remote = Setup::Transfer(query->overlay.SourceToGeometry(), own);
            context->LocalStage([&]
                                { query->Bind(remote); });
        }
        auto result = std::make_shared<WallDistanceSampling>();
        result->sample = [query = std::move(query)](index leaf, const tPoint &point)
        { return query->Sample(leaf, point); };
        return result;
    }
}
