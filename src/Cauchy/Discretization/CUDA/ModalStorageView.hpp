#pragma once

#include "DNDS/Runtime/Array/ArrayView.hpp"

namespace DNDS::Cauchy::CUDA
{
    /// Borrow one AoS coefficient operand. Only the pointer element type
    /// varies. Point arithmetic, gradients and prescribed states stay FP64.
    template <bool Write>
    struct ModalStorageView
    {
        using Wide = std::conditional_t<Write, real, const real>;
        using Narrow = std::conditional_t<Write, float, const float>;
        Wide *wide = nullptr;
        Narrow *narrow = nullptr;
        index rows = 0, width = 0, stride = 0;
        Runtime::RowLayoutKind kind = Runtime::RowLayoutKind::Table;
        Runtime::Device device = Runtime::Device::Unspecified();

        ModalStorageView() = default;
        template <class T, bool Checks, class Policy>
        ModalStorageView(Runtime::ArrayView<T, Checks, Policy> v)
            : rows(v.rows), width(v.width), stride(v.stride), kind(v.kind), device(v.device)
        {
            if constexpr (std::is_same_v<std::remove_const_t<T>, float>)
                narrow = v.data;
            else
                wide = v.data;
        }
        void ValidateDevice(Runtime::Device d) const
        {
            DNDS_check_throw_info(!rows || (device == d && (wide || narrow) && kind == Runtime::RowLayoutKind::Table && stride >= width),
                                  "invalid CUDA modal storage view");
        }
        DNDS_HD_INLINE index RowCount() const { return rows; }
        DNDS_HD_INLINE index Width() const { return width; }
        DNDS_HD_INLINE real operator()(index i, index j) const
        {
            return narrow ? real(narrow[i * stride + j]) : wide[i * stride + j];
        }
        DNDS_HD_INLINE void Store(index i, index j, real value) const
        {
            static_assert(Write);
            if (narrow)
                narrow[i * stride + j] = float(value);
            else
                wide[i * stride + j] = value;
        }
    };
}
