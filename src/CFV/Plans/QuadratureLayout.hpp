#pragma once
#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Config/IndexWidths.hpp"
#include "DNDS/Core/Span.hpp"

namespace DNDS::CFV
{
    /// Semantic owner of one parent-to-quadrature prefix. Plan copies retain
    /// this owner; scalar/vector samples borrow the same offsets.
    class QuadratureLayout
    {
        struct Data
        {
            Runtime::Array<LocalIndex> offsets;
            explicit Data(Runtime::Array<LocalIndex> value) : offsets(std::move(value)) {}
        };
        std::shared_ptr<Data> _data;

    public:
        QuadratureLayout() : QuadratureLayout(Runtime::Array<LocalIndex>(Runtime::RowLayout::Dense(0, 1))) {}
        QuadratureLayout(Runtime::Array<LocalIndex> offsets) : _data(std::make_shared<Data>(std::move(offsets))) {}
        const Runtime::Array<LocalIndex> &Offsets() const { return _data->offsets; }
        operator const Runtime::Array<LocalIndex> &() const { return Offsets(); }
        auto Read(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const { return Offsets().Read(context); }
        auto Write() { return _data->offsets.Write(); }
        auto Layout() const { return Offsets().Layout(); }
        index RowCount() const { return Offsets().RowCount(); }
        QuadratureLayout To(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            return QuadratureLayout(Offsets().To(device, context));
        }
        void SetName(const std::string &name, Runtime::AllocationSite site) const { Offsets().SetName(name, site); }
        bool Same(const QuadratureLayout &other) const { return _data == other._data; }
    };

    /// Flat sampled scalars and a borrowed canonical prefix. No CSR metadata
    /// belongs to the values array. The enclosing read scope pins both owners.
    template <class T>
    struct SampledScalarRows
    {
        T *data = nullptr;
        const LocalIndex *offsets = nullptr;
        index rows = 0;
        Runtime::Device device = Runtime::Device::Unspecified();
        DNDS_DEVICE_CALLABLE index RowCount() const { return rows; }
        DNDS_DEVICE_CALLABLE index RowSize(index row) const { return offsets[row + 1] - offsets[row]; }
        DNDS_DEVICE_CALLABLE T &operator()(index row, index q) const { return data[offsets[row] + q]; }
        DNDS_DEVICE_CALLABLE SpanView<T, false> operator[](index row) const { return {data + offsets[row], RowSize(row)}; }
        void ValidateDevice(Runtime::Device expected) const
        {
            DNDS_check_throw_info(expected.IsValid() && rows >= 0, "invalid quadrature scalar view");
            if (!rows && device == Runtime::Device::Unspecified())
                return;
            DNDS_check_throw_info(device == expected, "quadrature scalar placement differs");
        }
    };
}
