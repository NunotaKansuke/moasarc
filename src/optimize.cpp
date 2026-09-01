#include "moasarc/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace moasarc::optimize {

DifferentialEvolution::DifferentialEvolution(
    int population_size, int max_iterations, double mutation,
    double crossover, unsigned int seed, std::vector<double> initial,
    double initial_radius, double tolerance, int stagnation_iterations)
    : population_size_(population_size), max_iterations_(max_iterations),
      mutation_(mutation), crossover_(crossover), seed_(seed),
      initial_(std::move(initial)), initial_radius_(initial_radius),
      tolerance_(tolerance), stagnation_iterations_(stagnation_iterations)
{
    if (population_size_ < 4)
        throw std::invalid_argument("population_size must be at least 4");
    if (max_iterations_ < 1)
        throw std::invalid_argument("max_iterations must be positive");
    if (!(mutation_ > 0.0 && mutation_ <= 2.0))
        throw std::invalid_argument("mutation must be in (0, 2]");
    if (!(crossover_ >= 0.0 && crossover_ <= 1.0))
        throw std::invalid_argument("crossover must be in [0, 1]");
    if (!(initial_radius_ > 0.0 && initial_radius_ <= 1.0))
        throw std::invalid_argument("initial_radius must be in (0, 1]");
    if (!(tolerance_ > 0.0))
        throw std::invalid_argument("tolerance must be positive");
    if (stagnation_iterations_ < 1)
        throw std::invalid_argument("stagnation_iterations must be positive");
}

Result DifferentialEvolution::maximize(Problem& problem) const
{
    validate_problem(problem);
    const int dimension = static_cast<int>(problem.dimension());
    const auto bounds = problem.bounds();
    if (!initial_.empty() && static_cast<int>(initial_.size()) != dimension)
        throw std::invalid_argument("initial position dimension does not match problem");
    std::mt19937_64 random(seed_);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    std::vector<std::vector<double>> population(
        population_size_, std::vector<double>(dimension));
    for (auto& member : population) {
        for (int j = 0; j < dimension; ++j) {
            if (initial_.empty()) {
                member[j] = bounds[j].lower + uniform(random) *
                    (bounds[j].upper - bounds[j].lower);
            } else {
                const double width = initial_radius_ *
                    (bounds[j].upper - bounds[j].lower);
                member[j] = std::clamp(initial_[j] + (2.0 * uniform(random) - 1.0) * width,
                    bounds[j].lower, bounds[j].upper);
            }
        }
    }
    if (!initial_.empty())
        for (int j = 0; j < dimension; ++j)
            population[0][j] = std::clamp(initial_[j], bounds[j].lower, bounds[j].upper);
    auto values = problem.log_prob_batch(population);
    if (values.size() != population.size())
        throw std::runtime_error("log_prob_batch returned the wrong number of values");

    int best = static_cast<int>(std::distance(
        values.begin(), std::max_element(values.begin(), values.end())));
    std::vector<std::vector<double>> trials(
        population_size_, std::vector<double>(dimension));

    double previous_best = values[best];
    int stagnant = 0;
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
                    trials[target][j] = population[a][j] + mutation_ *
                        (population[b][j] - population[c][j]);
                    trials[target][j] = std::clamp(
                        trials[target][j], bounds[j].lower, bounds[j].upper);
                } else {
                    trials[target][j] = population[target][j];
                }
            }
        }
        const auto trial_values = problem.log_prob_batch(trials);
        if (trial_values.size() != trials.size())
            throw std::runtime_error("log_prob_batch returned the wrong number of values");
        for (int target = 0; target < population_size_; ++target) {
            if (trial_values[target] >= values[target]) {
                population[target] = trials[target];
                values[target] = trial_values[target];
            }
        }
        best = static_cast<int>(std::distance(
            values.begin(), std::max_element(values.begin(), values.end())));
        const double current_best = values[best];
        if (std::abs(current_best - previous_best) <= tolerance_ *
            (1.0 + std::abs(previous_best))) {
            ++stagnant;
        } else {
            stagnant = 0;
        }
        previous_best = current_best;
        double maximum_width = 0.0;
        for (int j = 0; j < dimension; ++j) {
            double lower = population[0][j];
            double upper = lower;
            for (const auto& member : population) {
                lower = std::min(lower, member[j]);
                upper = std::max(upper, member[j]);
            }
            maximum_width = std::max(maximum_width,
                (upper - lower) / (bounds[j].upper - bounds[j].lower));
        }
        if (maximum_width <= tolerance_ || stagnant >= stagnation_iterations_)
            return {population[best], current_best, iteration + 1, true,
                    maximum_width <= tolerance_ ? "population tolerance reached"
                                                : "best value stagnated"};
    }

    return {population[best], values[best], max_iterations_, false,
            "maximum iterations reached"};
}

} // namespace moasarc::optimize
