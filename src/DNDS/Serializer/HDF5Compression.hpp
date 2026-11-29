#pragma once

#include <hdf5.h>

namespace DNDS::Serializer
{
    /// Lossless HDF5 dataset filters. Keep gzip's existing level control
    /// and allow one alternative filter chain for the same chunk.
    struct HDF5Compression
    {
        int deflateLevel = 0;
        bool bitshuffleLZ4 = false;
        static constexpr H5Z_filter_t bitshuffleFilter = 32008;

        bool Enabled() const { return deflateLevel > 0 || bitshuffleLZ4; }
        bool Valid() const { return deflateLevel >= 0 && deflateLevel <= 9 && !(deflateLevel > 0 && bitshuffleLZ4); }

        static bool CanWriteBitshuffleLZ4()
        {
            unsigned int capabilities = 0;
            return H5Zfilter_avail(bitshuffleFilter) > 0 &&
                   H5Zget_filter_info(bitshuffleFilter, &capabilities) >= 0 &&
                   (capabilities & H5Z_FILTER_CONFIG_ENCODE_ENABLED) != 0;
        }

        herr_t Apply(hid_t creation) const
        {
            if (bitshuffleLZ4)
            {
                const unsigned int options[]{0, 2}; // Default block length and LZ4 codec (Bitshuffle filter 32008).
                return H5Pset_filter(creation, bitshuffleFilter, H5Z_FLAG_MANDATORY, 2, options);
            }
#ifdef H5_HAVE_FILTER_DEFLATE
            if (deflateLevel > 0)
                return H5Pset_deflate(creation, deflateLevel);
#endif
            return 0;
        }
    };
}
