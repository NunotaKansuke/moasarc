#include "moasarc/moasarc.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <memory>
#include <stdexcept>

#ifdef MOASARC_HAS_LCBININT_ROUTER
#include "moasarc/lcbinint_router.hpp"
#include "vbm_bridge.hpp"
#endif

namespace py = pybind11;

namespace {

#ifdef MOASARC_HAS_LCBININT_ROUTER
constexpr const char* kRouterCapsuleName = "moasarc.lcbinint_router.v1";

moasarc_router_context* router_context(const py::capsule& capsule)
{
    if (!PyCapsule_IsValid(capsule.ptr(), kRouterCapsuleName))
        throw std::invalid_argument("invalid lcbinint router capsule");
    return static_cast<moasarc_router_context*>(PyCapsule_GetPointer(capsule.ptr(), kRouterCapsuleName));
}
#endif

class PythonProblem final : public moasarc::Problem {
public:
    explicit PythonProblem(py::object object) : object_(std::move(object)) {}

    std::size_t dimension() const override
    {
        if (py::hasattr(object_, "dimension"))
            return object_.attr("dimension").cast<std::size_t>();
        return object_.attr("n_params")().cast<std::size_t>();
    }

    std::vector<moasarc::Bounds> bounds() const override
    {
        py::object value = py::hasattr(object_, "bounds")
            ? object_.attr("bounds") : object_.attr("optimizer_bounds");
        if (PyCallable_Check(value.ptr())) value = value();
        std::vector<moasarc::Bounds> result;
        for (const auto item : value) {
            const auto pair = py::cast<std::pair<double, double>>(item);
            result.push_back({pair.first, pair.second});
        }
        return result;
    }

    double log_prob(const std::vector<double>& position) override
    {
        return object_.attr("log_prob")(position).cast<double>();
    }

    std::vector<double> log_prob_batch(
        const std::vector<std::vector<double>>& positions) override
    {
        if (py::hasattr(object_, "log_prob_batch"))
            return object_.attr("log_prob_batch")(positions).cast<std::vector<double>>();
        return Problem::log_prob_batch(positions);
    }

    std::vector<std::string> parameter_names() const override
    {
        if (!py::hasattr(object_, "param_names")) return {};
        py::object value = object_.attr("param_names");
        if (PyCallable_Check(value.ptr())) value = value();
        return value.cast<std::vector<std::string>>();
    }

    std::vector<std::string> transforms() const override
    {
        if (!py::hasattr(object_, "transforms")) return {};
        py::object value = object_.attr("transforms");
        if (PyCallable_Check(value.ptr())) value = value();
        return value.cast<std::vector<std::string>>();
    }

private:
    py::object object_;
};

py::array_t<double> samples_array(const moasarc::sample::Chain& chain)
{
    py::array_t<double> result({chain.nsteps, chain.nwalkers, chain.dimension});
    std::copy(chain.samples.begin(), chain.samples.end(), result.mutable_data());
    return result;
}

py::array_t<double> log_prob_array(const moasarc::sample::Chain& chain)
{
    py::array_t<double> result({chain.nsteps, chain.nwalkers});
    std::copy(chain.log_prob.begin(), chain.log_prob.end(), result.mutable_data());
    return result;
}

py::array_t<double> selected_samples_array(
    const moasarc::sample::Chain& chain, bool flat, int discard, int thin)
{
    if (discard < 0 || discard > chain.nsteps || thin < 1)
        throw std::invalid_argument("invalid discard or thin");
    const int selected = (chain.nsteps - discard + thin - 1) / thin;
    const int rows = selected * chain.nwalkers;
    py::array_t<double> result = flat
        ? py::array_t<double>({rows, chain.dimension})
        : py::array_t<double>({selected, chain.nwalkers, chain.dimension});
    double* output = result.mutable_data();
    std::size_t offset = 0;
    for (int step = discard; step < chain.nsteps; step += thin) {
        const auto begin = chain.samples.begin()
            + static_cast<std::size_t>(step) * chain.nwalkers * chain.dimension;
        const auto end = begin + static_cast<std::size_t>(chain.nwalkers) * chain.dimension;
        const auto count = static_cast<std::size_t>(std::distance(begin, end));
        std::copy(begin, end, output + offset);
        offset += count;
    }
    return result;
}

py::array_t<double> selected_log_prob_array(
    const moasarc::sample::Chain& chain, bool flat, int discard, int thin)
{
    if (discard < 0 || discard > chain.nsteps || thin < 1)
        throw std::invalid_argument("invalid discard or thin");
    const int selected = (chain.nsteps - discard + thin - 1) / thin;
    py::array_t<double> result = flat
        ? py::array_t<double>({selected * chain.nwalkers})
        : py::array_t<double>({selected, chain.nwalkers});
    double* output = result.mutable_data();
    std::size_t offset = 0;
    for (int step = discard; step < chain.nsteps; step += thin) {
        const auto begin = chain.log_prob.begin()
            + static_cast<std::size_t>(step) * chain.nwalkers;
        std::copy(begin, begin + chain.nwalkers, output + offset);
        offset += static_cast<std::size_t>(chain.nwalkers);
    }
    return result;
}

py::dict selected_physical_arrays(
    const moasarc::sample::Chain& chain, bool flat, int discard, int thin)
{
    if (discard < 0 || discard > chain.nsteps || thin < 1)
        throw std::invalid_argument("invalid discard or thin");
    const int selected = (chain.nsteps - discard + thin - 1) / thin;
    py::dict result;
    for (const auto& item : chain.physical_samples) {
        const auto& source = item.second;
        if (source.size() != static_cast<std::size_t>(chain.nsteps * chain.nwalkers))
            throw std::runtime_error("physical sample storage has the wrong shape");
        py::array_t<double> values = flat
            ? py::array_t<double>({selected * chain.nwalkers})
            : py::array_t<double>({selected, chain.nwalkers});
        double* output = values.mutable_data();
        std::size_t offset = 0;
        for (int step = discard; step < chain.nsteps; step += thin) {
            const auto begin = source.begin()
                + static_cast<std::size_t>(step) * chain.nwalkers;
            std::copy(begin, begin + chain.nwalkers, output + offset);
            offset += static_cast<std::size_t>(chain.nwalkers);
        }
        result[py::str(item.first)] = std::move(values);
    }
    return result;
}

moasarc::likelihood::Distribution distribution_from_string(const std::string& value)
{
    if (value == "gaussian") return moasarc::likelihood::Distribution::gaussian;
    if (value == "student_t") return moasarc::likelihood::Distribution::student_t;
    throw std::invalid_argument("distribution must be gaussian or student_t");
}

moasarc::likelihood::FluxMode flux_mode_from_string(const std::string& value)
{
    if (value == "fit") return moasarc::likelihood::FluxMode::fit;
    if (value == "sample") return moasarc::likelihood::FluxMode::sample;
    if (value == "marginalize") return moasarc::likelihood::FluxMode::marginalize;
    throw std::invalid_argument("flux mode must be fit, sample, or marginalize");
}

} // namespace

PYBIND11_MODULE(_moasarc, module)
{
    module.doc() = "Backend-neutral optimization and sampling core";
    auto optimize = module.def_submodule("optimize");
    auto sample = module.def_submodule("sample");
    auto native = module.def_submodule("native");

#ifdef MOASARC_HAS_LCBININT_ROUTER
    native.attr("has_vbm") = true;
    native.def("make_lcbinint_router", [](const lcbi_options& options, const std::string& mode) {
        if (mode != "auto" && mode != "vbm")
            throw std::invalid_argument("router mode must be auto or vbm");
        auto* context = moasarc_router_create(&options, mode == "vbm");
        if (context == nullptr) throw std::bad_alloc();
        return py::capsule(context, kRouterCapsuleName, [](PyObject* object) {
            auto* value = static_cast<moasarc_router_context*>(
                PyCapsule_GetPointer(object, kRouterCapsuleName));
            PyErr_Clear();
            moasarc_router_destroy(value);
        });
    }, py::arg("options"), py::arg("mode"));
    native.def("router_magnification_batch", [](const py::capsule& capsule,
        py::array_t<double, py::array::c_style | py::array::forcecast> times,
        const py::sequence& parameter_rows) {
        if (times.ndim() != 1) throw std::invalid_argument("times must be one-dimensional");
        std::vector<lcbi_params> parameters;
        parameters.reserve(static_cast<std::size_t>(py::len(parameter_rows)));
        for (const auto& row : parameter_rows) parameters.push_back(row.cast<lcbi_params>());
        py::array_t<double> result({static_cast<py::ssize_t>(parameters.size()), times.shape(0)});
        auto* context = router_context(capsule);
        {
            py::gil_scoped_release release;
            if (!moasarc_router_magnification_batch(context, times.data(),
                static_cast<std::size_t>(times.shape(0)), parameters.data(), parameters.size(), result.mutable_data()))
                throw std::runtime_error("native lcbinint router evaluation failed");
        }
        return result;
    }, py::arg("router"), py::arg("times"), py::arg("parameter_rows"));
    native.def("router_diagnostics", [](const py::capsule& capsule, std::size_t count, bool reset) {
        auto* context = router_context(capsule);
        py::dict result;
        result["calls"] = moasarc_router_vbm_calls(context);
        result["failures"] = moasarc_router_vbm_failures(context);
        std::unique_ptr<bool[]> mask(count == 0 ? nullptr : new bool[count]);
        if (count != 0 && moasarc_router_mask(context, count, mask.get())) {
            py::array_t<bool> array(static_cast<py::ssize_t>(count));
            for (std::size_t i = 0; i < count; ++i) *array.mutable_data(i) = mask[i];
            result["mask"] = std::move(array);
        } else result["mask"] = py::none();
        if (reset) moasarc_router_reset_stats(context);
        return result;
    }, py::arg("router"), py::arg("count"), py::arg("reset") = false);
#endif
    // Native state machine for likelihood-callback parallel tempering.  Python
    // supplies one vectorized chi2 batch per slice stage; all RNG, directions,
    // bracket shrinking, accept/reject and replica swaps stay in C++.
    native.def("tempered_directional_slice", [](py::function chi2_batch,
        py::array_t<double, py::array::c_style | py::array::forcecast> center,
        py::array_t<double, py::array::c_style | py::array::forcecast> factor,
        py::array_t<double, py::array::c_style | py::array::forcecast> betas,
        int sweeps, int burnin, int thin, int shrink_steps, std::uint64_t seed) {
        const int d = static_cast<int>(center.size()), nt = static_cast<int>(betas.size());
        if (center.ndim()!=1 || factor.ndim()!=2 || factor.shape(0)!=d || factor.shape(1)!=d ||
            betas.ndim()!=1 || nt<2 || sweeps<1 || burnin<0 || thin<1 || shrink_steps<1)
            throw std::invalid_argument("invalid tempered slice shapes or controls");
        std::mt19937_64 rng(seed); std::normal_distribution<double> normal; std::uniform_real_distribution<double> unif(0.,1.);
        std::vector<double> state(static_cast<std::size_t>(nt)*d), delta(nt,0.), slice(nt), left(nt,-1.), right(nt,1.);
        for(int i=0;i<nt;++i) std::copy(center.data(),center.data()+d,state.data()+static_cast<std::size_t>(i)*d);
        std::vector<double> direction(state.size()), proposal(state.size()); std::vector<char> active(nt);
        std::vector<double> history, delta_history; long long calls=0,batches=0,swaps=0,swap_ok=0,accepted=0,proposed=0;
        for(int sweep=0;sweep<sweeps;++sweep) {
            for(int i=0;i<nt;++i) { double norm=0.; for(int j=0;j<d;++j){ direction[static_cast<std::size_t>(i)*d+j]=normal(rng); norm+=direction[static_cast<std::size_t>(i)*d+j]*direction[static_cast<std::size_t>(i)*d+j]; } norm=std::sqrt(norm); std::vector<double> unit(d); for(int j=0;j<d;++j) unit[j]=direction[static_cast<std::size_t>(i)*d+j]/norm; for(int j=0;j<d;++j){ direction[static_cast<std::size_t>(i)*d+j]=0.; for(int k=0;k<d;++k) direction[static_cast<std::size_t>(i)*d+j]+=unit[k]*factor.data()[static_cast<std::size_t>(j)*d+k]; } slice[i]=-.5*betas.data()[i]*delta[i]+std::log(unif(rng)); left[i]=-1.;right[i]=1.;active[i]=1; }
            for(int stage=0;stage<shrink_steps;++stage) {
                std::vector<double> u(nt); for(int i=0;i<nt;++i){u[i]=left[i]+(right[i]-left[i])*unif(rng); for(int j=0;j<d;++j) proposal[static_cast<std::size_t>(i)*d+j]=state[static_cast<std::size_t>(i)*d+j]+u[i]*direction[static_cast<std::size_t>(i)*d+j];}
                py::array_t<double> rows({nt,d}); std::copy(proposal.begin(),proposal.end(),rows.mutable_data()); auto values=chi2_batch(rows).cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(); if(values.size()!=nt) throw std::runtime_error("chi2 batch returned wrong size"); ++batches; calls+=nt;
                for(int i=0;i<nt;++i) if(active[i]) { ++proposed; const double v=values.data()[i]; if(std::isfinite(v) && -.5*betas.data()[i]*v>=slice[i]) {std::copy(proposal.data()+static_cast<std::size_t>(i)*d,proposal.data()+static_cast<std::size_t>(i+1)*d,state.data()+static_cast<std::size_t>(i)*d);delta[i]=v;active[i]=0;++accepted;} else if(u[i]>0) right[i]=u[i]; else left[i]=u[i]; }
            }
            for(int i=sweep%2;i+1<nt;i+=2){++swaps; const double a=.5*(betas.data()[i]-betas.data()[i+1])*(delta[i]-delta[i+1]); if(std::log(unif(rng))<std::min(0.,a)){for(int j=0;j<d;++j)std::swap(state[static_cast<std::size_t>(i)*d+j],state[static_cast<std::size_t>(i+1)*d+j]);std::swap(delta[i],delta[i+1]);++swap_ok;}}
            if(sweep>=burnin && (sweep-burnin)%thin==0){history.insert(history.end(),state.begin(),state.end());delta_history.insert(delta_history.end(),delta.begin(),delta.end());}
        }
        const int kept=static_cast<int>(delta_history.size()); py::dict out; py::array_t<double> xs({kept,nt,d}), ds({kept,nt}); std::copy(history.begin(),history.end(),xs.mutable_data());std::copy(delta_history.begin(),delta_history.end(),ds.mutable_data()); out["states"]=xs;out["delta_chi2"]=ds;out["likelihood_calls"]=calls;out["batches"]=batches;out["accepted"]=accepted;out["proposed"]=proposed;out["swaps_attempted"]=swaps;out["swaps_accepted"]=swap_ok;return out;
    }, py::arg("chi2_batch"),py::arg("center"),py::arg("factor"),py::arg("betas"),py::arg("sweeps"),py::arg("burnin"),py::arg("thin"),py::arg("shrink_steps")=12,py::arg("seed")=0);
#ifdef MOASARC_HAS_LCBININT_ROUTER
    native.def("vbm_magnification_geometry", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> separation,
        py::array_t<double, py::array::c_style | py::array::forcecast> mass_ratio,
        py::array_t<double, py::array::c_style | py::array::forcecast> source_x,
        py::array_t<double, py::array::c_style | py::array::forcecast> source_y,
        py::array_t<double, py::array::c_style | py::array::forcecast> source_radius,
        py::array_t<double, py::array::c_style | py::array::forcecast> limb_c,
        py::array_t<double, py::array::c_style | py::array::forcecast> limb_d,
        py::array_t<double, py::array::c_style | py::array::forcecast> atol,
        py::array_t<double, py::array::c_style | py::array::forcecast> rtol) {
        const py::ssize_t count = separation.size();
        const auto one_dimensional = [count](const auto& value) {
            return value.ndim() == 1 && value.size() == count;
        };
        if (!one_dimensional(separation) || !one_dimensional(mass_ratio) ||
            !one_dimensional(source_x) || !one_dimensional(source_y) ||
            !one_dimensional(source_radius) || !one_dimensional(limb_c) ||
            !one_dimensional(limb_d) || !one_dimensional(atol) ||
            !one_dimensional(rtol))
            throw std::invalid_argument("geometry arrays must be aligned and one-dimensional");
        py::array_t<double> output(count);
        std::unique_ptr<moasarc_vbm_context, decltype(&moasarc_vbm_destroy)> context(
            moasarc_vbm_create(), &moasarc_vbm_destroy);
        bool ok = false;
        {
            py::gil_scoped_release release;
            ok = count == 0 || moasarc_vbm_binary_magnification_batch(
                context.get(), static_cast<std::size_t>(count), separation.data(),
                mass_ratio.data(), source_x.data(), source_y.data(),
                source_radius.data(), limb_c.data(), limb_d.data(), atol.data(),
                rtol.data(), output.mutable_data());
        }
        if (!ok) throw std::runtime_error("native VBM geometry evaluation failed");
        return output;
    }, py::arg("separation"), py::arg("mass_ratio"), py::arg("source_x"),
       py::arg("source_y"), py::arg("source_radius"), py::arg("limb_c"),
       py::arg("limb_d"), py::arg("atol"), py::arg("rtol"));
#else
    native.attr("has_vbm") = false;
#endif

    native.def("light_curve_log_likelihood_batch", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> magnifications,
        py::array_t<double, py::array::c_style | py::array::forcecast> flux,
        py::array_t<double, py::array::c_style | py::array::forcecast> error,
        const std::string& distribution, const std::string& flux_mode, double nu,
        py::object sampled_source, py::object sampled_blend) {
        if (magnifications.ndim() != 2 || flux.ndim() != 1 || error.ndim() != 1)
            throw std::invalid_argument("expected magnifications[nposition, ndata] and 1D data");
        const auto npositions = static_cast<std::size_t>(magnifications.shape(0));
        const auto ndata = static_cast<std::size_t>(magnifications.shape(1));
        if (static_cast<std::size_t>(flux.shape(0)) != ndata ||
            static_cast<std::size_t>(error.shape(0)) != ndata)
            throw std::invalid_argument("flux/error length does not match magnifications");
        py::array_t<double, py::array::c_style | py::array::forcecast> source;
        py::array_t<double, py::array::c_style | py::array::forcecast> blend;
        const double* source_ptr = nullptr;
        const double* blend_ptr = nullptr;
        if (!sampled_source.is_none() || !sampled_blend.is_none()) {
            if (sampled_source.is_none() || sampled_blend.is_none())
                throw std::invalid_argument("both sampled flux arrays are required");
            source = sampled_source.cast<decltype(source)>();
            blend = sampled_blend.cast<decltype(blend)>();
            if (source.ndim() != 1 || blend.ndim() != 1 ||
                static_cast<std::size_t>(source.shape(0)) != npositions ||
                static_cast<std::size_t>(blend.shape(0)) != npositions)
                throw std::invalid_argument("sampled flux arrays must have nposition values");
            source_ptr = source.data();
            blend_ptr = blend.data();
        }
        moasarc::likelihood::BatchResult result;
        {
            py::gil_scoped_release release;
            result = moasarc::likelihood::evaluate_batch(
                magnifications.data(), npositions, ndata, flux.data(), error.data(),
                distribution_from_string(distribution), flux_mode_from_string(flux_mode),
                nu, source_ptr, blend_ptr);
        }
        py::dict output;
        output["log_likelihood"] = std::move(result.log_likelihood);
        output["source_flux"] = std::move(result.source_flux);
        output["blend_flux"] = std::move(result.blend_flux);
        output["conditional_scale"] = std::move(result.conditional_scale);
        output["conditional_df"] = std::move(result.conditional_df);
        return output;
    }, py::arg("magnifications"), py::arg("flux"), py::arg("error"),
       py::arg("distribution") = "gaussian", py::arg("flux_mode") = "fit",
       py::arg("nu") = 4.0, py::arg("sampled_source") = py::none(),
       py::arg("sampled_blend") = py::none());

    native.def("integrated_autocorrelation_time", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> values,
        double c) {
        if (values.ndim() != 3)
            throw std::invalid_argument("samples must have shape [step, walker, parameter]");
        std::vector<double> result;
        {
            py::gil_scoped_release release;
            result = moasarc::diagnostics::integrated_autocorrelation_time(
                values.data(), static_cast<int>(values.shape(0)),
                static_cast<int>(values.shape(1)), static_cast<int>(values.shape(2)), c);
        }
        return result;
    }, py::arg("samples"), py::arg("c") = 5.0);

    py::class_<moasarc::optimize::Result>(optimize, "Result")
        .def_readonly("position", &moasarc::optimize::Result::position)
        .def_readonly("value", &moasarc::optimize::Result::value)
        .def_readonly("iterations", &moasarc::optimize::Result::iterations)
        .def_readonly("converged", &moasarc::optimize::Result::converged)
        .def_readonly("message", &moasarc::optimize::Result::message);

    py::class_<moasarc::optimize::DifferentialEvolution>(
        optimize, "DifferentialEvolution")
        .def(py::init<int, int, double, double, unsigned int, std::vector<double>, double, double, int>(),
             py::arg("population_size") = 64, py::arg("max_iterations") = 2000,
             py::arg("mutation") = 0.8, py::arg("crossover") = 0.9,
             py::arg("seed") = 0, py::arg("initial") = std::vector<double>{},
             py::arg("initial_radius") = 1.0, py::arg("tolerance") = 1.0e-6,
             py::arg("stagnation_iterations") = 25)
        .def("maximize", [](const moasarc::optimize::DifferentialEvolution& optimizer,
                             py::object problem) {
            PythonProblem adapter(std::move(problem));
            return optimizer.maximize(adapter);
        });

    py::class_<moasarc::sample::State>(sample, "State")
        .def_readonly("nwalkers", &moasarc::sample::State::nwalkers)
        .def_readonly("ndim", &moasarc::sample::State::dimension)
        .def_readonly("n_step", &moasarc::sample::State::steps)
        .def_property_readonly("acceptance_fraction",
            &moasarc::sample::State::acceptance_fraction)
        .def("reset_history", &moasarc::sample::State::reset_history)
        .def_property_readonly("pos", [](const moasarc::sample::State& state) {
            py::array_t<double> result({state.nwalkers, state.dimension});
            std::copy(state.positions.begin(), state.positions.end(), result.mutable_data());
            return result;
        })
        .def_property_readonly("log_prob", [](const moasarc::sample::State& state) {
            py::array_t<double> result({static_cast<py::ssize_t>(state.log_prob.size())});
            std::copy(state.log_prob.begin(), state.log_prob.end(), result.mutable_data());
            return result;
        });

    py::class_<moasarc::sample::Chain>(sample, "Chain")
        .def_readonly("nsteps", &moasarc::sample::Chain::nsteps)
        .def_readonly("nwalkers", &moasarc::sample::Chain::nwalkers)
        .def_readonly("ndim", &moasarc::sample::Chain::dimension)
        .def_readonly("acceptance_fraction",
            &moasarc::sample::Chain::acceptance_fraction)
        .def_readonly("param_names", &moasarc::sample::Chain::parameter_names)
        .def_readonly("transforms", &moasarc::sample::Chain::transforms)
        .def("get_chain", &samples_array)
        .def("get_log_prob", &log_prob_array)
        .def("get_samples", &selected_samples_array,
             py::arg("flat") = true, py::arg("discard") = 0, py::arg("thin") = 1)
        .def("get_log_prob", &selected_log_prob_array,
             py::arg("flat") = true, py::arg("discard") = 0, py::arg("thin") = 1)
        .def("tau", [](const moasarc::sample::Chain& chain, double c) {
            py::gil_scoped_release release;
            return moasarc::diagnostics::integrated_autocorrelation_time(
                chain.samples.data(), chain.nsteps, chain.nwalkers, chain.dimension, c);
        }, py::arg("c") = 5.0)
        .def("ess", [](const moasarc::sample::Chain& chain, double c) {
            py::gil_scoped_release release;
            return moasarc::diagnostics::effective_sample_size(
                chain.samples.data(), chain.nsteps, chain.nwalkers, chain.dimension, c);
        }, py::arg("c") = 5.0)
        .def("get_physical", &selected_physical_arrays,
             py::arg("flat") = true, py::arg("discard") = 0, py::arg("thin") = 1)
        .def("summary", [](const moasarc::sample::Chain& chain) {
            py::dict result;
            const std::size_t total = static_cast<std::size_t>(chain.nsteps) * chain.nwalkers;
            if (total == 0) return result;
            for (int parameter = 0; parameter < chain.dimension; ++parameter) {
                std::vector<double> values(total);
                for (std::size_t row = 0; row < total; ++row)
                    values[row] = chain.samples[row * chain.dimension + parameter];
                std::sort(values.begin(), values.end());
                auto quantile = [&](double probability) {
                    const double position = probability * static_cast<double>(total - 1);
                    const auto lower = static_cast<std::size_t>(std::floor(position));
                    const auto upper = std::min(lower + 1, total - 1);
                    const double fraction = position - static_cast<double>(lower);
                    return values[lower] + fraction * (values[upper] - values[lower]);
                };
                double mean = 0.0;
                for (double value : values) mean += value;
                mean /= static_cast<double>(total);
                double variance = 0.0;
                for (double value : values) variance += (value - mean) * (value - mean);
                variance /= static_cast<double>(total > 1 ? total - 1 : 1);
                py::dict stats;
                stats["median"] = quantile(0.5);
                stats["lo"] = quantile(0.16);
                stats["hi"] = quantile(0.84);
                stats["mean"] = mean;
                stats["std"] = std::sqrt(variance);
                const std::string name = parameter < static_cast<int>(chain.parameter_names.size())
                    ? chain.parameter_names[static_cast<std::size_t>(parameter)]
                    : "param_" + std::to_string(parameter);
                result[py::str(name)] = std::move(stats);
            }
            return result;
        });

    sample.def("_chain_from_arrays", [](
        py::array_t<double, py::array::c_style | py::array::forcecast> samples,
        py::array_t<double, py::array::c_style | py::array::forcecast> log_prob,
        std::vector<std::string> names, std::vector<std::string> transforms,
        double acceptance, py::dict physical) {
        if (samples.ndim() != 3 || log_prob.ndim() != 2 ||
            samples.shape(0) != log_prob.shape(0) || samples.shape(1) != log_prob.shape(1))
            throw std::invalid_argument("chain arrays must have shapes [step,walker,parameter] and [step,walker]");
        moasarc::sample::Chain chain;
        chain.nsteps = static_cast<int>(samples.shape(0));
        chain.nwalkers = static_cast<int>(samples.shape(1));
        chain.dimension = static_cast<int>(samples.shape(2));
        chain.acceptance_fraction = acceptance;
        chain.samples.assign(samples.data(), samples.data() + samples.size());
        chain.log_prob.assign(log_prob.data(), log_prob.data() + log_prob.size());
        chain.parameter_names = std::move(names);
        chain.transforms = std::move(transforms);
        for (auto item : physical) {
            const std::string name = py::cast<std::string>(item.first);
            auto values = py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(item.second);
            if (values.size() != log_prob.size())
                throw std::invalid_argument("physical field has the wrong shape");
            chain.physical_samples[name].assign(values.data(), values.data() + values.size());
        }
        return chain;
    }, py::arg("samples"), py::arg("log_prob"), py::arg("param_names") = std::vector<std::string>{},
       py::arg("transforms") = std::vector<std::string>{}, py::arg("acceptance") = 0.0,
       py::arg("physical") = py::dict());

    py::class_<moasarc::sample::EnsembleSampler>(sample, "EnsembleSampler")
        .def(py::init<int, unsigned int, double>(),
             py::arg("nwalkers") = 64, py::arg("seed") = 0,
             py::arg("stretch_scale") = 2.0)
        .def("init_state", [](const moasarc::sample::EnsembleSampler& sampler,
                              py::object problem) {
            PythonProblem adapter(std::move(problem));
            return sampler.initialize(adapter);
        })
        .def("init_state", [](const moasarc::sample::EnsembleSampler& sampler,
                              py::object problem,
                              const std::vector<std::vector<double>>& positions) {
            PythonProblem adapter(std::move(problem));
            return sampler.initialize(adapter, positions);
        })
        .def("step", [](const moasarc::sample::EnsembleSampler& sampler,
                        py::object problem, moasarc::sample::State& state) {
            PythonProblem adapter(std::move(problem));
            sampler.step(adapter, state);
        })
        .def("collect", [](const moasarc::sample::EnsembleSampler& sampler,
                           py::object problem, const moasarc::sample::State& state,
                           int discard) {
            PythonProblem adapter(std::move(problem));
            return sampler.collect(adapter, state, discard);
        }, py::arg("problem"), py::arg("state"), py::arg("discard") = 0)
        .def("run", [](const moasarc::sample::EnsembleSampler& sampler,
                       py::object problem, int nsteps, int burnin) {
            PythonProblem adapter(std::move(problem));
            return sampler.run(adapter, nsteps, burnin);
        }, py::arg("problem"), py::arg("nsteps") = 1000,
           py::arg("burnin") = 0)
        .def("run_to_backend", [](
                const moasarc::sample::EnsembleSampler& sampler,
                py::object problem, py::object backend, int nsteps,
                int burnin, int checkpoint_steps) {
            if (nsteps < 0 || burnin < 0 || checkpoint_steps < 1)
                throw std::invalid_argument(
                    "nsteps/burnin must be non-negative and checkpoint_steps positive");
            PythonProblem adapter(std::move(problem));
            auto state = sampler.initialize(adapter);
            for (int step = 0; step < burnin; ++step) sampler.step(adapter, state);
            state.reset_history();
            backend.attr("initialize")(
                state.nwalkers, state.dimension,
                py::arg("param_names") = adapter.parameter_names(),
                py::arg("transforms") = adapter.transforms());
            for (int completed = 0; completed < nsteps;) {
                const int count = std::min(checkpoint_steps, nsteps - completed);
                for (int step = 0; step < count; ++step) sampler.step(adapter, state);
                const py::ssize_t stored = static_cast<py::ssize_t>(
                    state.history.size()
                    / (static_cast<std::size_t>(state.nwalkers) * state.dimension));
                py::array_t<double> positions(
                    {stored, static_cast<py::ssize_t>(state.nwalkers),
                     static_cast<py::ssize_t>(state.dimension)});
                py::array_t<double> probabilities(
                    {stored, static_cast<py::ssize_t>(state.nwalkers)});
                std::copy(
                    state.history.begin(), state.history.end(),
                    positions.mutable_data());
                std::copy(
                    state.log_prob_history.begin(), state.log_prob_history.end(),
                    probabilities.mutable_data());
                backend.attr("append")(positions, probabilities);
                state.reset_history();
                completed += count;
            }
            if (py::hasattr(backend, "finalize")) {
                backend.attr("finalize")(state.acceptance_fraction());
            }
            return state;
        }, py::arg("problem"), py::arg("backend"),
           py::arg("nsteps") = 1000, py::arg("burnin") = 0,
           py::arg("checkpoint_steps") = 64);
}
