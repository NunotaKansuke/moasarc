#include "moasarc/moasarc.hpp"

#include <cassert>
#include <cmath>
#include <vector>

class Gaussian final : public moasarc::Problem {
public:
    std::size_t dimension() const override { return 2; }
    std::vector<moasarc::Bounds> bounds() const override
    {
        return {{-5.0, 5.0}, {-5.0, 5.0}};
    }
    double log_prob(const std::vector<double>& x) override
    {
        return -0.5 * (x[0] * x[0] + x[1] * x[1]);
    }
};

int main()
{
    Gaussian problem;
    moasarc::optimize::DifferentialEvolution optimizer(20, 100, 0.8, 0.9, 7);
    const auto optimum = optimizer.maximize(problem);
    assert(std::abs(optimum.position[0]) < 1.0e-3);
    assert(std::abs(optimum.position[1]) < 1.0e-3);

    moasarc::sample::EnsembleSampler sampler(12, 11);
    const auto chain = sampler.run(problem, 40, 10);
    assert(chain.nsteps == 40);
    assert(chain.samples.size() == 40u * 12u * 2u);
    assert(chain.acceptance_fraction > 0.0);

    const std::vector<double> magnifications = {
        1.0, 1.2, 1.4, 1.6,
        1.0, 1.1, 1.2, 1.3,
    };
    const std::vector<double> flux = {12.0, 14.0, 16.0, 18.0};
    const std::vector<double> error(4, 1.0);
    const auto likelihood = moasarc::likelihood::evaluate_batch(
        magnifications.data(), 2, 4, flux.data(), error.data(),
        moasarc::likelihood::Distribution::gaussian,
        moasarc::likelihood::FluxMode::fit, 4.0);
    assert(std::abs(likelihood.log_likelihood[0]) < 1.0e-12);
    assert(std::abs(likelihood.source_flux[0] - 10.0) < 1.0e-12);
    assert(std::abs(likelihood.blend_flux[0] - 2.0) < 1.0e-12);

    std::vector<double> diagnostic_samples(64 * 4 * 2);
    for (int step = 0; step < 64; ++step)
        for (int walker = 0; walker < 4; ++walker)
            for (int parameter = 0; parameter < 2; ++parameter)
                diagnostic_samples[(step * 4 + walker) * 2 + parameter] =
                    std::sin(0.7 * step + 1.3 * walker + parameter);
    const auto tau = moasarc::diagnostics::integrated_autocorrelation_time(
        diagnostic_samples.data(), 64, 4, 2);
    assert(tau.size() == 2u);
    assert(std::isfinite(tau[0]));
}
