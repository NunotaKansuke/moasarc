#include "moasarc/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace moasarc::optimize {

DifferentialEvolution::DifferentialEvolution(
    int population_size, int max_iterations, double mutation,
    double crossover, unsigned int seed)
    : population_size_(population_size), max_iterations_(max_iterations),
      mutation_(mutation), crossover_(crossover), seed_(seed)
{
    if (population_size_ < 4)
        throw std::invalid_argument("population_size must be at least 4");
    if (max_iterations_ < 1)
        throw std::invalid_argument("max_iterations must be positive");
    if (!(mutation_ > 0.0 && mutation_ <= 2.0))
        throw std::invalid_argument("mutation must be in (0, 2]");
    if (!(crossover_ >= 0.0 && crossover_ <= 1.0))
        throw std::invalid_argument("crossover must be in [0, 1]");
}

Result DifferentialEvolution::maximize(Problem& problem) const
{
    validate_problem(problem);
    const int dimension = static_cast<int>(problem.dimension());
    const auto bounds = problem.bounds();
    std::mt19937_64 random(seed_);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    std::vector<std::vector<double>> population(
        population_size_, std::vector<double>(dimension));
    for (auto& member : population)
        for (int j = 0; j < dimension; ++j)
            member[j] = bounds[j].lower + uniform(random) *
                (bounds[j].upper - bounds[j].lower);
    auto values = problem.log_prob_batch(population);
    if (values.size() != population.size())
        throw std::runtime_error("log_prob_batch returned the wrong number of values");

    int best = static_cast<int>(std::distance(
        values.begin(), std::max_element(values.begin(), values.end())));
    std::vector<double> trial(dimension);

    for (int iteration = 0; iteration < max_iterations_; ++iteration) {
        for (int target = 0; target < population_size_; ++target) {
            int a, b, c;
            do { a = std::uniform_int_distribution<int>(0, population_size_ - 1)(random); }
            while (a == target);
            do { b = std::uniform_int_distribution<int>(0, population_size_ - 1)(random); }
            while (b == target || b == a);
            do { c = std::uniform_int_distribution<int>(0, population_size_ - 1)(random); }
            while (c == target || c == a || c == b);
            const int forced = std::uniform_int_distribution<int>(0, dimension - 1)(random);
            for (int j = 0; j < dimension; ++j) {
                if (j == forced || uniform(random) < crossover_) {
                    trial[j] = population[a][j] + mutation_ *
                        (population[b][j] - population[c][j]);
                    trial[j] = std::clamp(trial[j], bounds[j].lower, bounds[j].upper);
                } else {
                    trial[j] = population[target][j];
                }
            }
            const double value = problem.log_prob(trial);
            if (value >= values[target]) {
                population[target] = trial;
                values[target] = value;
                if (value > values[best]) best = target;
            }
        }
    }

    return {population[best], values[best], max_iterations_, true,
            "maximum iterations reached"};
}

} // namespace moasarc::optimize

