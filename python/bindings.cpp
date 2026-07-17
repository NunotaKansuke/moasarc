#include "moasarc/moasarc.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {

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

} // namespace

PYBIND11_MODULE(_moasarc, module)
{
    module.doc() = "Backend-neutral optimization and sampling core";
    auto optimize = module.def_submodule("optimize");
    auto sample = module.def_submodule("sample");

    py::class_<moasarc::optimize::Result>(optimize, "Result")
        .def_readonly("position", &moasarc::optimize::Result::position)
        .def_readonly("value", &moasarc::optimize::Result::value)
        .def_readonly("iterations", &moasarc::optimize::Result::iterations)
        .def_readonly("converged", &moasarc::optimize::Result::converged)
        .def_readonly("message", &moasarc::optimize::Result::message);

    py::class_<moasarc::optimize::DifferentialEvolution>(
        optimize, "DifferentialEvolution")
        .def(py::init<int, int, double, double, unsigned int>(),
             py::arg("population_size") = 64, py::arg("max_iterations") = 2000,
             py::arg("mutation") = 0.8, py::arg("crossover") = 0.9,
             py::arg("seed") = 0)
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
            py::array_t<double> result(state.log_prob.size());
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
        .def("get_log_prob", &log_prob_array);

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
           py::arg("burnin") = 0);
}
