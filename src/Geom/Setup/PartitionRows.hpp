#pragma once

#include "DNDS/Legacy/PermutationTransfer.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "DNDS/Runtime/Communication/TransferLayout.hpp"

namespace DNDS::Geom::Setup
{
    /// A source array and a stable output slot in an unpublished mesh.
    /// Partition and incoming offsets use domain ranks. The batch translates
    /// them into control ranks without changing the sender order of a column.
    template <class T>
    struct PartitionColumn
    {
        Runtime::Array<T> rows;
        Runtime::Array<T> *output;
        const PermutationTransfer *partition;
        const std::vector<index> *incoming;
    };

    /// Combine columns of one element type, in mesh slot then column order.
    /// Only logical entries travel. Preserve the local prototype, including
    /// stride and padded capacity, on the independently allocated output.
    /// The wire representation is private setup scratch and never published.
    template <class T>
    class PartitionRows
    {
        using Array = Runtime::Array<T>;
        struct Slice
        {
            const PartitionColumn<T> *column;
            index first;
        };
        std::vector<Slice> _slices;
        std::vector<size_t> _lengths;
        Array _send, _receive;

    public:
        void Append(Runtime::RowTransferPlan::KnownRows &route, const std::vector<int> &peers,
                    const std::vector<PartitionColumn<T>> &columns)
        {
            for (const auto &column : columns)
            {
                const auto &partition = *column.partition;
                const auto &incoming = *column.incoming;
                DNDS_check_throw_info(partition.size() == column.rows.RowCount() &&
                                          partition.pushStart.size() == peers.size() + 1 &&
                                          incoming.size() == peers.size() + 1,
                                      "partition column extent mismatch");
                _slices.push_back({&column, route.destinationRows});
                const auto source = route.sourceRows, target = route.destinationRows;
                route.sourceRows = CheckedSize::Add(source, partition.size());
                route.destinationRows = CheckedSize::Add(target, incoming.back());
                for (size_t r = 0; r < peers.size(); ++r)
                {
                    auto &send = route.send.at(peers[r]);
                    auto &receive = route.receive.at(peers[r]);
                    for (auto i = partition.pushStart[r]; i < partition.pushStart[r + 1]; ++i)
                        send.push_back(source + i);
                    for (auto i = incoming[r]; i < incoming[r + 1]; ++i)
                        receive.push_back(target + i);
                }
                const auto shape = column.rows.Layout();
                for (auto row : partition.pushIndex)
                    _lengths.push_back(size_t(shape.RowSize(row)));
            }
        }

        void Pack()
        {
            _send = Array(Runtime::RowLayout::Ragged(_lengths));
            std::vector<size_t>().swap(_lengths);
            auto writer = _send.Write();
            const auto out = writer.View();
            index start = 0;
            for (const auto &slice : _slices)
            {
                const auto &column = *slice.column;
                const auto &order = column.partition->pushIndex;
                auto reader = column.rows.Read();
                const auto in = reader.View();
                Runtime::FillKnownRows(order.size(), true, [&](size_t i)
                                       {
                    const auto row = order[i];
                    if (auto n = in.RowSize(row))
                        std::copy_n(in.Row(row), n, out.Row(start + index(i))); });
                start += index(order.size());
            }
        }

        Runtime::TransferBinding Bind(const Runtime::RowTransferPlan &route)
        {
            const Runtime::PayloadPlan payload(route, _send.Layout(), Runtime::ElementSchema::For<T>());
            route.Context()->LocalStage([&]
                                        { _receive = Array(payload.DestinationLayout()); });
            Runtime::TransferOptions options;
            options.channel = "native-mesh-transition";
            return payload.Bind(_send, _receive, Runtime::TransferTransport::Direct, options);
        }

        void Unpack()
        {
            if (_slices.empty())
                return;
            auto reader = _receive.Read();
            const auto in = reader.View();
            std::vector<size_t> sizes;
            for (const auto &slice : _slices)
            {
                const auto *column = slice.column;
                const auto first = slice.first;
                sizes.resize(size_t(column->incoming->back()));
                for (size_t i = 0; i < sizes.size(); ++i)
                    sizes[i] = size_t(in.RowSize(first + index(i)));
                const auto layout = Runtime::TransferLayout{}.Apply(column->rows.Layout(), sizes);
                *column->output = Runtime::BuildArrayRows<T>(layout, [&](size_t i, auto row)
                                                             {
                    if (sizes[i])
                        std::copy_n(in.Row(first + index(i)), sizes[i], row.begin()); }, true);
            }
        }
    };
}
