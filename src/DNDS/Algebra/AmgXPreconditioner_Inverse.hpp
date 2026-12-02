#pragma once

namespace DNDS::Algebra
{
    /// Completed diagnostic counts for the guarded 5/6/7 block inverse. Reason
    /// counts can overlap; truncatedModes counts discarded singular directions.
    struct GuardedAmgXInverseStatistics
    {
        int fallbackBlocks = 0, nonfiniteInputs = 0, rejectedPivots = 0;
        int excessiveGrowth = 0, nonfiniteOutputs = 0;
        int svdBlocks = 0, truncatedModes = 0;
        int failedRow = -1, failureStatus = -1;
    };

    /// Internal application callback. Immutable row-major diagonals remain
    /// available for exceptional-row replay. Completes on the current device.
    int ComputeGuardedAmgXBlockInverse(int rows, int width, const int *diag,
                                       const double *values, double *inverse,
                                       GuardedAmgXInverseStatistics *statistics = nullptr);
}
