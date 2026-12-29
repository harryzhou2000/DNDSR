#pragma once

#include "ActiveCellFaces.hpp"
#include "TreeOversetManager.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// Active operator incidence bound to one manager epoch. It retains the
    /// underlying material numbering and native/Cartesian EntitySpaces. Build
    /// this in the consumer's preparation phase, then attach it to the pending
    /// epoch with the rest of the numerical state. No live mesh is modified.
    template <int dim>
    class ActiveAssembly
    {
        using Epoch = typename TreeOversetManager<dim>::AssemblyEpoch;
        struct State
        {
            Epoch epoch;
            ActiveCellFaces background;
            Cartesian::CellActivity backgroundActivity;
            std::vector<std::optional<ActiveCellFaces>> foreground;
            State(Epoch source, ActiveCellFaces bg, Cartesian::CellActivity activity)
                : epoch(std::move(source)), background(std::move(bg)), backgroundActivity(std::move(activity)) {}
        };
        std::shared_ptr<const State> _state;
        explicit ActiveAssembly(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        /// Every coupling rank supplies the same per-body far-zone sets.
        /// Nonmembers have no FG view but join the shared mask route. All
        /// active-hole faces and the active part of each far set are enumerated.
        static ActiveAssembly Build(Epoch epoch, std::vector<std::vector<int32_t>> farZones)
        {
            epoch = epoch.GeometryOnly();
            const auto context = epoch.Masks().Overlay().Tree().Context();
            epoch.AgreeActiveBuild(farZones.size());
            std::vector<uint8_t> bgActive;
            std::optional<Cartesian::CellActivity> backgroundActivity;
            context->LocalStage([&]
                                {
                epoch.Validate();
                DNDS_check_throw_info(farZones.size() == epoch.Foreground().size(), "far-zone sets must name every FG body");
                const auto bg = epoch.Masks().ReadBackgroundActive();
                bgActive.resize(size_t(epoch.BackgroundCells().Cells().NumOwned()));
                for (size_t row = 0; row < bgActive.size(); ++row)
                    bgActive[row] = bg.View()(row, 0);
                backgroundActivity.emplace(epoch.BackgroundCells().Cells(), bgActive); });
            const auto backgroundRead = epoch.Background().AcquireRead();
            std::vector<std::optional<MeshReadAccess>> reads(farZones.size());
            std::vector<std::optional<ActiveCellFaces::Input>> slots(farZones.size() + 1);
            context->LocalStage([&]
                                {
                const auto fgFlags = epoch.Masks().ReadForegroundActive();
                const auto &owned = epoch.Masks().Overlay().Owned();
                for(size_t body = 0; body < farZones.size(); ++body)
                {
                    const auto &fg = epoch.Foreground()[body];
                    if(fg.mesh)
                    {
                        std::vector<uint8_t> mask;
                        const auto &capture=epoch.Snapshots()[body];
                        DNDS_check_throw_info(capture && capture->source == fg.mesh->CurrentNativeState() &&
                                              capture->cellSpace.SameOrder(fg.mesh->Entities(EntityKind::Cell)),
                                              "active FG capture belongs to another mesh order");
                        const size_t first = owned.Offset(uint32_t(body), capture->cells);
                        mask.reserve(capture->cells.size());
                        for (size_t row = 0; row < capture->cells.size(); ++row)
                            mask.push_back(fgFlags.View()(first + row, 0));
                        reads[body].emplace(fg.mesh->AcquireRead(MeshReadRequirements::CellFlux()));
                        const auto domain = capture->source->PreparationCommunication();
                        auto cells = domain ? capture->cellSpace.WithCommunication(domain) : capture->cellSpace;
                        slots[body].emplace(ActiveCellFaces::Input{fg.mesh->getMPI().comm, cells,
                            reads[body]->HostView().CellFaceIncidences(), std::move(mask),
                            capture->source, epoch.Masks().Publication(), [epoch]{epoch.Validate();}});
                    }
                    else DNDS_check_throw_info(!epoch.Snapshots()[body], "absent native domain owns FG overlay cells");
                }
                slots.back().emplace(ActiveCellFaces::Input{context->Communicator(),
                     epoch.BackgroundCells().Cells().WithCommunication(context), backgroundRead.HostView().Incidence(),
                     std::move(bgActive),epoch.Background().Publication(),epoch.Masks().Publication(),[epoch]{epoch.Validate();}});
                farZones.emplace_back(); });
            auto faces = ActiveCellFaces::PrepareBatch(context, std::move(slots), std::move(farZones));
            std::shared_ptr<State> result;
            context->LocalStage([&]
                                {
                result = std::make_shared<State>(epoch,std::move(*faces.back()),std::move(*backgroundActivity));
                faces.pop_back();
                result->foreground = std::move(faces); });
            return ActiveAssembly(std::move(result));
        }
        /// Reclassify inactive BG neighbors on the numerical communicator.
        /// The coupling halo already contains authoritative active flags.
        /// The ordered owner prefix may drop empty ranks, but every owned
        /// and ghost leaf must keep its row. The zone resolver is local.
        ActiveCellFaces ProjectBackground(const Cartesian::CartesianCellSpace<dim> &space,
                                          const InactiveBoundaryPolicy &policy) const
        {
            Validate();
            const auto &mesh = space.Mesh();
            const auto &cells = space.Cells();
            space.ValidateFor(mesh);
            DNDS_check_throw_info(policy.kind == InactiveBoundaryPolicy::Kind::Classified && policy.physicalZone,
                                  "background projection requires classified interface zones");
            const auto oldMesh = _state->epoch.Background().AcquireRead();
            const auto read = mesh.AcquireRead();
            const auto source = oldMesh.HostView(), target = read.HostView();
            const auto activity = Background().AcquireRead();
            const auto flags = activity.HostView();
            DNDS_check_throw_info(source.ownedCells == target.ownedCells && source.localCells == target.localCells &&
                                      flags.ownedCells == target.ownedCells && flags.localCells == target.localCells &&
                                      source.localFaces == target.localFaces && source.periodic.Mask() == target.periodic.Mask(),
                                  "background projection changed cell closure");
            std::vector<uint8_t> active(size_t(flags.localCells));
            for (index cell = 0; cell < flags.localCells; ++cell)
            {
                DNDS_check_throw_info(source.CellKey(cell) == target.CellKey(cell), "background SFC or ghost order changed");
                active[size_t(cell)] = flags.IsActive(cell);
            }
            ActiveCellFaces::Input input{mesh.Topology().Context()->Communicator(), cells, target.Incidence(), {}, mesh.Publication(), Publication(), [assembly = *this]
                                         { assembly.Validate(); }};
            return ActiveCellFaces::Classify(input, {}, active, policy);
        }
        const Epoch &AssemblyEpoch() const { return _state->epoch; }
        const ActiveCellFaces &Background() const { return _state->background; }
        Cartesian::CellActivity BackgroundActivity() const
        {
            Validate();
            return _state->backgroundActivity;
        }
        const auto &Foreground() const { return _state->foreground; }
        /// Incidence-ordered native donor rows, resolved once per epoch from
        /// authoritative body and persistent IDs. Every material row has a native parent.
        void Validate() const
        {
            _state->epoch.Validate();
            _state->background.Validate();
            for (const auto &body : _state->foreground)
                if (body)
                    body->Validate();
        }
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
