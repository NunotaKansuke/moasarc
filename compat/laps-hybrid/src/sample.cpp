#include "moasarc/sample.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace moasarc::sample {

double State::acceptance_fraction() const
{
    return proposed ? static_cast<double>(accepted) / proposed : 0.0;
}

double* State::row(int walker) { return positions.data() + walker * dimension; }
const double* State::row(int walker) const { return positions.data() + walker * dimension; }

void State::reset_history()
{
    history.clear();
    log_prob_history.clear();
}

EnsembleSampler::EnsembleSampler(
    int nwalkers, unsigned int seed, double stretch_scale)
    : nwalkers_(nwalkers), seed_(seed), stretch_scale_(stretch_scale)
{
    if (nwalkers_ < 4 || nwalkers_ % 2 != 0)
        throw std::invalid_argument("nwalkers must be even and at least 4");
    if (!(stretch_scale_ > 1.0))
        throw std::invalid_argument("stretch_scale must exceed 1");
}

State EnsembleSampler::initialize(Problem& problem) const
{
    validate_problem(problem);
    const auto bounds = problem.bounds();
    std::mt19937_64 random(seed_);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<std::vector<double>> positions(
        nwalkers_, std::vector<double>(problem.dimension()));
    for (auto& position : positions)
        for (std::size_t j = 0; j < position.size(); ++j)
            position[j] = bounds[j].lower + uniform(random) *
                (bounds[j].upper - bounds[j].lower);
    auto state = initialize(problem, positions);
    state.random = std::move(random);
    return state;
}

State EnsembleSampler::initialize(
    Problem& problem, const std::vector<std::vector<double>>& positions) const
{
    validate_problem(problem);
    const int dimension = static_cast<int>(problem.dimension());
    if (static_cast<int>(positions.size()) != nwalkers_)
        throw std::invalid_argument("positions must have nwalkers rows");
    for (const auto& row : positions)
        if (static_cast<int>(row.size()) != dimension)
            throw std::invalid_argument("position dimension does not match problem");

    State state;
    state.nwalkers = nwalkers_;
    state.dimension = dimension;
    state.random.seed(seed_);
    state.positions.reserve(nwalkers_ * dimension);
    for (const auto& row : positions)
        state.positions.insert(state.positions.end(), row.begin(), row.end());
    state.log_prob = problem.log_prob_batch(positions);
    if (static_cast<int>(state.log_prob.size()) != nwalkers_)
        throw std::runtime_error("log_prob_batch returned the wrong number of values");
    if (std::none_of(state.log_prob.begin(), state.log_prob.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::runtime_error(
            "initial positions have no finite log probability; provide a valid initial ensemble");
    return state;
}

void EnsembleSampler::step(Problem& problem, State& state) const
{
    if (state.nwalkers != nwalkers_ || state.dimension != static_cast<int>(problem.dimension()))
        throw std::invalid_argument("state does not match sampler or problem");
    const int half = nwalkers_ / 2;
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<std::vector<double>> complement(half, std::vector<double>(state.dimension));
    std::vector<std::vector<double>> proposals(half, std::vector<double>(state.dimension));
    std::vector<double> factors(half), thresholds(half);

    for (int phase = 0; phase < 2; ++phase) {
        const int begin = phase == 0 ? 0 : half;
        const int other = phase == 0 ? half : 0;
        for (int i = 0; i < half; ++i)
            std::copy(state.row(other + i), state.row(other + i) + state.dimension,
                      complement[i].begin());
        for (int i = 0; i < half; ++i) {
            const int walker = begin + i;
            const double u = uniform(state.random);
            const double width = (stretch_scale_ - 1.0) * u + 1.0;
            const double z = width * width / stretch_scale_;
            const int partner = std::uniform_int_distribution<int>(0, half - 1)(state.random);
            for (int j = 0; j < state.dimension; ++j)
                proposals[i][j] = complement[partner][j] + z *
                    (state.row(walker)[j] - complement[partner][j]);
            factors[i] = (state.dimension - 1.0) * std::log(z);
            thresholds[i] = std::log(uniform(state.random));
        }
        const auto proposed_values = problem.log_prob_batch(proposals);
        if (static_cast<int>(proposed_values.size()) != half)
            throw std::runtime_error("log_prob_batch returned the wrong number of values");
        for (int i = 0; i < half; ++i) {
            const int walker = begin + i;
            if (thresholds[i] <= factors[i] + proposed_values[i] - state.log_prob[walker]) {
                std::copy(proposals[i].begin(), proposals[i].end(), state.row(walker));
                state.log_prob[walker] = proposed_values[i];
                ++state.accepted;
            }
            ++state.proposed;
        }
    }
    ++state.steps;
    state.history.insert(state.history.end(), state.positions.begin(), state.positions.end());
    state.log_prob_history.insert(
        state.log_prob_history.end(), state.log_prob.begin(), state.log_prob.end());
}

Chain EnsembleSampler::collect(Problem& problem, const State& state, int discard) const
{
    if (discard < 0 || discard > state.steps)
        throw std::invalid_argument("discard is outside chain history");
    Chain chain;
    chain.nsteps = state.steps - discard;
    chain.nwalkers = state.nwalkers;
    chain.dimension = state.dimension;
    chain.acceptance_fraction = state.acceptance_fraction();
    chain.parameter_names = problem.parameter_names();
    chain.transforms = problem.transforms();
    const std::size_t sample_offset = static_cast<std::size_t>(discard) *
        state.nwalkers * state.dimension;
    const std::size_t probability_offset = static_cast<std::size_t>(discard) * state.nwalkers;
    chain.samples.assign(state.history.begin() + sample_offset, state.history.end());
    chain.log_prob.assign(
        state.log_prob_history.begin() + probability_offset, state.log_prob_history.end());
    return chain;
}

Chain EnsembleSampler::run(Problem& problem, int nsteps, int burnin) const
{
    if (nsteps < 0 || burnin < 0)
        throw std::invalid_argument("nsteps and burnin must be non-negative");
    auto state = initialize(problem);
    for (int step_index = 0; step_index < nsteps + burnin; ++step_index)
        step(problem, state);
    return collect(problem, state, burnin);
}

} // namespace moasarc::sample
