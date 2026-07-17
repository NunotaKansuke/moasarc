#pragma once

#include "problem.hpp"
#include <map>
#include <random>
#include <string>
#include <vector>

namespace moasarc::sample {

struct State {
    int nwalkers = 0;
    int dimension = 0;
    int steps = 0;
    long long accepted = 0;
    long long proposed = 0;
    std::vector<double> positions;
    std::vector<double> log_prob;
    std::vector<double> history;
    std::vector<double> log_prob_history;
    std::mt19937_64 random;

    double acceptance_fraction() const;
    double* row(int walker);
    const double* row(int walker) const;
    void reset_history();
};

struct Chain {
    int nsteps = 0;
    int nwalkers = 0;
    int dimension = 0;
    double acceptance_fraction = 0.0;
    std::vector<double> samples;
    std::vector<double> log_prob;
    std::vector<std::string> parameter_names;
    std::vector<std::string> transforms;
    // Each physical field uses [step, walker] flat storage. These auxiliaries
    // are optional and do not participate in sampling transitions.
    std::map<std::string, std::vector<double>> physical_samples;
};

class EnsembleSampler {
public:
    EnsembleSampler(int nwalkers = 64, unsigned int seed = 0,
                    double stretch_scale = 2.0);

    State initialize(Problem& problem) const;
    State initialize(Problem& problem,
                     const std::vector<std::vector<double>>& positions) const;
    void step(Problem& problem, State& state) const;
    Chain collect(Problem& problem, const State& state, int discard = 0) const;
    Chain run(Problem& problem, int nsteps = 1000, int burnin = 0) const;

private:
    int nwalkers_;
    unsigned int seed_;
    double stretch_scale_;
};

} // namespace moasarc::sample
