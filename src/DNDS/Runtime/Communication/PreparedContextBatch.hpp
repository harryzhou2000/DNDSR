#pragma once

#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "DNDS/MPI/Failure.hpp"
#include <climits>
#include <exception>
#include <vector>

namespace DNDS::Runtime
{
    /// Duplicate previously admitted, ordered intracommunicators for a
    /// checked protocol. The caller agrees membership, rank order and source
    /// namespace per slot before posting. Prepare belongs in that admission
    /// stage. Skip absent slots. Members with zero rows still post.
    ///
    /// The controller posts every independent group before waiting. No
    /// allocation, validation or group policy vote can separate the posts.
    /// Completed duplicates that are not adopted remain owned by this batch.
    class PreparedContextBatch
    {
        MPI_Comm _control;
        std::vector<MPI_Request> _requests;
        std::vector<MPI_Comm> _copies;
        size_t _next = 0;
        int _posted = 0;

    public:
        explicit PreparedContextBatch(MPI_Comm control) : _control(control) {}
        PreparedContextBatch(const PreparedContextBatch &) = delete;
        PreparedContextBatch &operator=(const PreparedContextBatch &) = delete;
        ~PreparedContextBatch()
        {
            if (std::uncaught_exceptions())
                MPI::AbortIfSolverFailure("solver unwinding before communicator batch cleanup");
            Wait();
            for (auto &copy : _copies)
                if (copy != MPI_COMM_NULL)
                    MPI_Comm_free(&copy);
        }

        void Prepare(size_t count)
        {
            DNDS_check_throw_info(_copies.empty() && count <= size_t(INT_MAX), "invalid context batch extent");
            _copies.resize(count, MPI_COMM_NULL);
            _requests.resize(count, MPI_REQUEST_NULL);
        }

        /// Check a local source against the admitted placement, including
        /// nonmembership. Use the admitted namespace itself for the post.
        static void CheckMember(MPI_Comm expected, MPI_Comm actual)
        {
            if (expected == actual)
                return;
            int order = MPI_UNEQUAL;
            DNDS_check_throw_info(expected != MPI_COMM_NULL && actual != MPI_COMM_NULL &&
                                      MPI_Comm_compare(expected, actual, &order) == MPI_SUCCESS &&
                                      (order == MPI_IDENT || order == MPI_CONGRUENT),
                                  "context source differs from the admitted membership or rank order");
        }

        /// Visit admitted slots in ascending order, skipping absent members.
        void Post(size_t slot, MPI_Comm group) noexcept
        {
            if (group == MPI_COMM_NULL)
                return;
            if (slot >= _copies.size() || slot < _next ||
                MPI_Comm_idup(group, &_copies[slot], &_requests[_posted++]) != MPI_SUCCESS)
                MPI::Abort(_control, "failed to post communicator duplication");
            _next = slot + 1;
        }

        void Wait() noexcept
        {
            if (_posted && MPI_Waitall(_posted, _requests.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS)
                MPI::Abort(_control, "failed to complete communicator duplication");
            _posted = 0;
        }

        /// Local ownership handoff only after the whole round completes.
        std::shared_ptr<CommunicationContext> Take(size_t slot)
        {
            DNDS_check_throw_info(!_posted, "context duplication is not complete");
            return CommunicationContext::AdoptPreparedChecked(_copies.at(slot));
        }
    };
}
