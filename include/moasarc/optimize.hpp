#pragma once

#include "problem.hpp"
#include <string>
#include <vector>

namespace moasarc::optimize {

struct Result {
    std::vector<double> position;
    double value = 0.0;
    int iterations = 0;
    bool converged = false;
    std::string message;
};

class DifferentialEvolution {
public:
    DifferentialEvolution(int population_size = 64, int max_iterations = 2000,
                          double mutation = 0.8, double crossover = 0.9,
                          unsigned int seed = 0,
                          std::vector<double> initial = {},
                          double initial_radius = 1.0,
                          double tolerance = 1.0e-6,
                          int stagnation_iterations = 25);
    Result maximize(Problem& problem) const;

private:
    int population_size_;
    int max_iterations_;
    double mutation_;
    double crossover_;
    unsigned int seed_;
    std::vector<double> initial_;
    double initial_radius_;
    double tolerance_;
    int stagnation_iterations_;
};

} // namespace moasarc::optimize
