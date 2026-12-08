#include "CFV/Detail/CartesianBasisRead.hpp"
#include "CFV/Detail/CartesianReconstruction.hpp"
#include "CFV/CPU/ReconstructionBasisKernels.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    struct CartesianBasisReadData
    {
        FiniteVolumeRead geometry;
        R::Array<Math::CartesianTaylorBasisParameters>::ReadLease parameters;
        R::ExecutionContext context;
        R::Completion completion;
        bool completed = false;
        CartesianBasisReadData(const CartesianBasisPublication &source, R::ExecutionContext execution)
            : geometry(source.metrics.AcquireRead(execution)), parameters(source.parameters.Read(execution)), context(execution) {}
        void Complete(R::Completion ready)
        {
            DNDS_check_throw_info(!completed && ready.Matches(context), "Cartesian basis completion mismatch or already attached");
            completion = std::move(ready);
            completed = true;
            geometry.Complete(completion);
            parameters.Complete(completion);
        }
        void Wait()
        {
            if (!completed)
                Complete(R::Completion::Record(context));
            completion.Wait();
        }
        ~CartesianBasisReadData()
        {
            try
            {
                Wait();
            }
            catch (...)
            {
            }
        }
    };
    CartesianBasisPublication::CartesianBasisPublication(FiniteVolumePlan geometry,
                                                         R::Array<Math::CartesianTaylorBasisParameters> basis,
                                                         int order, bool identity)
        : metrics(std::move(geometry)), parameters(std::move(basis)), degree(order),
          modes(Math::TaylorBasis(metrics.Dimension(), degree).Size() - 1), identityAxes(identity)
    {
        Validate();
    }
    void CartesianBasisPublication::Validate() const
    {
        metrics.Validate();
        DNDS_check_throw_info(metrics.IsCartesian() && degree >= 1 && degree <= 3 &&
                                  parameters.GetDevice() == metrics.Device() && parameters.RowCount() == 1 &&
                                  !parameters.Layout().IsVariable() && parameters.Layout().Width() == 1,
                              "invalid Cartesian arithmetic basis publication");
    }
    std::shared_ptr<const CartesianBasisPublication> CartesianBasisPublication::Placed(R::Device device, R::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(context.device == (device == R::Device::Host() ? Device() : device),
                              "Cartesian basis placement requires the transfer device context");
        if (device == Device())
            return std::make_shared<CartesianBasisPublication>(*this);
        return std::make_shared<CartesianBasisPublication>(metrics.Placed(device, context), parameters.To(device, context), degree, identityAxes);
    }
    CartesianBasisRead CartesianBasisPublication::AcquireRead(R::ExecutionContext context) const
    {
        Validate();
        return CartesianBasisRead(*this, context);
    }
    CartesianBasisRead::CartesianBasisRead(const CartesianBasisPublication &source, R::ExecutionContext context)
        : _source(std::make_shared<CartesianBasisReadData>(source, context))
    {
        _source->geometry.VisitTyped([&](const auto &geometry)
                                     {
            using Geometry = std::decay_t<decltype(geometry)>;
            if constexpr (!std::is_same_v<Geometry, FiniteVolumeHostView>)
            {
                constexpr int dim = std::is_same_v<Geometry, CartesianFiniteVolumeView<2>> ? 2 : 3;
                CartesianPointBasisView<dim> view;
                view.mesh = geometry.mesh;
                view.parameters = _source->parameters.View();
                view.active = geometry.activeFaces.active;
                view.modes = source.modes;
                view.availableDerivatives = source.modes + 1;
                view.identityAxes = source.identityAxes;
                view.ValidateDevice(context.device);
                _view = view;
            } });
    }
    void CartesianBasisRead::CheckReadable() const
    {
        DNDS_check_throw_info(_source && !_source->completed, "Cartesian basis read was moved or sealed");
    }
    void CartesianBasisRead::Complete(R::Completion completion)
    {
        CheckReadable();
        _source->Complete(std::move(completion));
    }
    void CartesianBasisRead::Wait()
    {
        if (_source)
            _source->Wait();
    }

    std::shared_ptr<const CartesianBasisPublication> CaptureCartesianBasis(
        const FiniteVolumePlan &metrics, const std::shared_ptr<const ReconstructionData> &data, R::ExecutionContext context)
    {
        DNDS_check_throw_info(data && data->IsCartesian() && metrics.IsCartesian() && metrics.SameNumericalDomain(data->metrics) &&
                                  metrics.IntegrationOrder() == data->metrics.IntegrationOrder() &&
                                  metrics.FaceIntegrationOrder() == data->metrics.FaceIntegrationOrder(),
                              "Cartesian sampling geometry differs from reconstruction");
        metrics.Validate();
        DNDS_check_throw_info((data->metrics.Device() == R::Device::Host() || context.device == data->metrics.Device()) &&
                                  (metrics.Device() == R::Device::Host() || context.device == metrics.Device()),
                              "Cartesian sampling source context differs from resident operands");
        const auto &payload = *data->Cartesian();
        {
            auto read = metrics.AcquireRead(metrics.Device() == R::Device::Host() ? R::ExecutionContext{} : context);
            read.VisitTyped([&](const auto &geometry)
                            {
                using Geometry = std::decay_t<decltype(geometry)>;
                if constexpr (!std::is_same_v<Geometry, FiniteVolumeHostView>)
                {
                    constexpr int dim = std::is_same_v<Geometry, CartesianFiniteVolumeView<2>> ? 2 : 3;
                    const auto *bank = std::get_if<CartesianReconstructionBank<dim>>(&payload.bank);
                    DNDS_check_throw_info(bank, "Cartesian sampling dimension differs from reconstruction");
                    bank->ValidateFor(geometry.mesh, geometry.activeFaces);
                } });
        }
        auto hostMetrics = metrics.Device() == R::Device::Host() ? metrics : metrics.Placed(R::Device::Host(), context);
        auto parameters = payload.basis.GetDevice() == R::Device::Host() ? payload.basis : payload.basis.To(R::Device::Host(), context);
        return std::make_shared<CartesianBasisPublication>(std::move(hostMetrics), std::move(parameters), data->settings.maxOrder, payload.identityAxes);
    }

    struct UnstructuredBasisRead
    {
        std::shared_ptr<const ReconstructionData> data;
        FiniteVolumeRead geometry;
        std::optional<R::Array<real>::ReadLease> basis;
        R::Array<real>::ReadLease moments;
        std::shared_ptr<Geom::MeshReadAccess> mesh;
        ReconstructionBasisEvaluationView evaluation;
        ReconstructionPointBasisView view;
        UnstructuredBasisRead(std::shared_ptr<const ReconstructionData> source, ssp<Geom::UnstructuredMesh> sourceMesh)
            : data(std::move(source)), geometry(data->metrics.AcquireRead()), moments(data->Unstructured().moments.Read()),
              mesh(std::make_shared<Geom::MeshReadAccess>(sourceMesh->AcquireRead(Geom::MeshReadRequirements::CellFlux())))
        {
            if (data->settings.cacheDiffBase)
                basis.emplace(data->Unstructured().faceBasis.Read());
            evaluation = {basis ? basis->View<R::TableRows>() : decltype(evaluation.cached){}, moments.View<R::TableRows>(),
                          geometry.HostView(), mesh->HostView(), data->metrics.Dimension(), data->settings.maxOrder,
                          data->n, data->cachedDerivatives};
            if (basis)
                view.cached = basis->View<R::TableRows, false>();
            view.moments = moments.View<R::TableRows, false>();
            view.cellCent = evaluation.geometry.cellCent;
            view.cellScale = evaluation.geometry.cellScale;
            view.polynomial = Math::TaylorBasis(data->metrics.Dimension(), data->settings.maxOrder).KernelParameters();
            view.cachedDerivatives = data->cachedDerivatives;
            view.availableDerivatives = data->n + 1;
        }
        void Complete(const R::Completion &completion)
        {
            geometry.Complete(completion);
            moments.Complete(completion);
            if (basis)
                basis->Complete(completion);
        }
    };
    struct ReconstructionBasisReadData
    {
        std::shared_ptr<UnstructuredBasisRead> host;
        std::optional<ReconstructionResidentRead> resident;
        std::optional<CartesianBasisRead> cartesian;
        R::ExecutionContext context;
        R::Completion completion;
        bool completed = false;
        explicit ReconstructionBasisReadData(R::ExecutionContext execution) : context(execution) {}
        void Complete(R::Completion ready)
        {
            DNDS_check_throw_info(!completed && ready.Matches(context), "reconstruction basis completion mismatch or already attached");
            completion = std::move(ready);
            completed = true;
            if (host)
                host->Complete(completion);
            if (cartesian)
                cartesian->Complete(completion);
        }
        void Wait()
        {
            if (!completed)
                Complete(R::Completion::Record(context));
            completion.Wait();
        }
        ~ReconstructionBasisReadData()
        {
            try
            {
                Wait();
            }
            catch (...)
            {
            }
        }
    };
}

namespace DNDS::CFV
{
    namespace R = Runtime;
    ReconstructionBasisRead::ReconstructionBasisRead(const VariationalReconstructionPlan &plan, R::ExecutionContext context)
        : _source(std::make_shared<Detail::ReconstructionBasisReadData>(context))
    {
        DNDS_check_throw_info(context.device == plan.Device(), "basis read requires the existing reconstruction placement");
        if (plan._data && plan._data->IsCartesian())
        {
            const auto &data = *plan._data->Cartesian();
            const Detail::CartesianBasisPublication publication(plan._data->metrics, data.basis, plan._data->settings.maxOrder, data.identityAxes);
            _source->cartesian.emplace(publication.AcquireRead(context));
            _source->cartesian->VisitTyped([&](const auto &view)
                                           { _view = view; });
        }
        else if (plan.Device() != R::Device::Host())
        {
            _source->resident.emplace(plan.AcquireResidentRead());
            _view = _source->resident->PointBasisView();
        }
        else
        {
            DNDS_check_throw_info(plan._data, "host basis read requires retained host payloads");
            _source->host = std::make_shared<Detail::UnstructuredBasisRead>(plan._data, plan._data->metrics._data->Unstructured().mesh);
            _view = _source->host->view;
        }
    }
    void ReconstructionBasisRead::CheckReadable() const
    {
        DNDS_check_throw_info(_source && !_source->completed, "reconstruction basis read was moved or sealed");
    }
    void ReconstructionBasisRead::Complete(R::Completion completion)
    {
        CheckReadable();
        _source->Complete(std::move(completion));
    }
    void ReconstructionBasisRead::Wait()
    {
        if (_source)
            _source->Wait();
    }
    ReconstructionBasisHostView ReconstructionBasisRead::HostView() const
    {
        CheckReadable();
        DNDS_check_throw_info(_source && _source->host && _source->host->basis,
                              "cached host basis requires an unstructured host cache; use VisitTyped for arithmetic basis");
        const auto &host = *_source->host;
        return {host.view.cached, host.evaluation.geometry.faceOffsets, host.data->n, host.data->cachedDerivatives};
    }
    const ReconstructionBasisEvaluationView &ReconstructionBasisRead::EvaluationView() const
    {
        CheckReadable();
        DNDS_check_throw_info(_source && _source->host, "stored host basis requires an unstructured host plan; use VisitTyped");
        return _source->host->evaluation;
    }
    Math::ReconstructionBasisView ReconstructionBasisRead::FaceBasis(index face, int side, index point,
                                                                     int derivativeOrder, Math::SmallMatrix &scratch) const
    {
        return CPU::EvaluateFaceBasis(EvaluationView(), face, side, point, derivativeOrder, scratch);
    }
    ReconstructionBasisRead VariationalReconstructionPlan::AcquireBasisRead(R::ExecutionContext context) const
    {
        Validate();
        return ReconstructionBasisRead(*this, context);
    }
}
