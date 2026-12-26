#pragma once

#include "Geom/Setup/MeshGroup.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"

namespace DNDS::Geom::Setup
{
    /// Mesh-local sparse integer record. The peer names the destination
    /// before submission and the sender after completion. The provider adds
    /// the group slot to the wire format, never to an entity identifier.
    struct MeshRecord
    {
        int peer;
        index key, value;
        static constexpr int width = 2;
        void Pack(index *dst) const
        {
            dst[0] = key;
            dst[1] = value;
        }
        static MeshRecord Unpack(int peer, const index *src) { return {peer, src[0], src[1]}; }
    };

    /// One count discovery and one transient Runtime transfer for a whole
    /// batch of inverse incidences or row requests. A rank with no outgoing
    /// rows can still receive. No global entity table is materialized.
    template <class Lane, class Record = MeshRecord>
    class MeshRecords
    {
        using Batch = MeshGroup<Lane>;
        static constexpr int columns = 1 + Record::width;
        Batch &_batch;
        Runtime::Array<index> _incoming;
        Runtime::TransferOperation _pending;
        std::vector<index> _offsets;

        explicit MeshRecords(Batch &batch) : _batch(batch) {}

    public:
        static MeshRecords Submit(Batch &batch)
        {
            MeshRecords round(batch);
            int any = 0;
            for (auto *lane : batch.members)
                any |= !lane->outgoing.empty();
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(any, batch.control.comm))
                return round;
            std::vector<std::vector<index>> destinations;
            Runtime::Array<index> source;
            MPI::LocalStage(batch.control, [&]
                            {
                destinations.resize(size_t(batch.control.size));
                size_t count = 0;
                for (auto *lane : batch.members)
                    count = CheckedSize::Add(count, lane->outgoing.size());
                source = Runtime::Array<index>(Runtime::RowLayout::Dense(count, columns));
                auto write = source.Write();
                auto values = write.View<Runtime::FixedRows<columns, columns>>();
                index row = 0;
                for (auto *lane : batch.members)
                {
                    for (const auto &entry : lane->outgoing)
                    {
                        destinations.at(lane->controlRanks.at(entry.peer)).push_back(row);
                        values(row, 0) = index(lane->slot);
                        entry.Pack(values.Row(row)+1);
                        ++row;
                    }
                    lane->outgoing.clear();
                } });
            const auto route = Runtime::SparseBatchExchange::Build(batch.Context(), source.RowCount(), std::move(destinations));
            const Runtime::PayloadPlan payload(route.Route(), source.Layout(), Runtime::ElementSchema::Arithmetic<index>());
            MPI::LocalStage(batch.control, [&]
                            {
                round._offsets = route.ReceiveOffsets();
                round._incoming = Runtime::Array<index>(payload.DestinationLayout()); });
            Runtime::TransferOptions options;
            options.mode = Runtime::TransferMode::Transient;
            options.channel = "mesh-setup-records";
            round._pending = payload.Bind(source, round._incoming, Runtime::TransferTransport::Direct, options).Begin();
            return round;
        }

        void Wait()
        {
            if (_offsets.empty())
                return;
            _pending.Wait();
            MPI::LocalStage(_batch.control, [&]
                            {
                const auto read = _incoming.Read();
                const auto rows = read.View<Runtime::FixedRows<columns, columns>>();
                for (int r = 0; r < _batch.control.size; ++r)
                    for (index i = _offsets[r]; i < _offsets[r+1]; ++i)
                    {
                        auto &lane = _batch.slots.at(size_t(rows(i, 0)));
                        DNDS_check_throw_info(lane && lane->memberRanks[r] >= 0, "mesh record outside membership");
                        lane->received.push_back(Record::Unpack(lane->memberRanks[r],rows.Row(i)+1));
                    } });
        }
    };
}
