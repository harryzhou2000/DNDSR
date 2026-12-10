#pragma once

#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "DNDS/Serializer/SerializerBase.hpp"

namespace DNDS::Cauchy
{
    /// Immutable controller-captured geometry. The writer only serializes
    /// retained owned arrays on its explicit I/O context. No setup collectives,
    /// wall queries or calls on the live numerical communicator occur there.
    class DomainGeometryArchive
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit DomainGeometryArchive(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static DomainGeometryArchive Capture(const PreparedDomainGeometry &geometry,
                                             Geom::DyadicTree::BalanceMode balance = Geom::DyadicTree::BalanceMode::Face);
        void Write(const std::shared_ptr<Runtime::CommunicationContext> &io,
                   const Serializer::SerializerBaseSSP &serializer) const;
        /// Authoritative Cartesian ingress, before Domain/state construction.
        /// Reads a contiguous even partition, reconstructs topology and replays
        /// complete solid records/patch zones; no external wall file is needed.
        static PreparedDomainGeometry ReadCartesian(
            int dimension, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const Serializer::SerializerBaseSSP &serializer);
    };
}
