#include "moasarc/moasarc.hpp"

#include <cassert>
#include <cmath>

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
}

