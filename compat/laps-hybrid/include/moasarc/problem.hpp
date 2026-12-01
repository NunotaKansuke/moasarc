#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace moasarc {

struct Bounds {
    double lower = 0.0;
    double upper = 0.0;
};

// Backend-neutral contract shared by optimizers and samplers. A problem may
// evaluate lcbinint, another native library, a Python callable, or no
// microlensing code at all.
class Problem {
public:
    virtual ~Problem() = default;
    virtual std::size_t dimension() const = 0;
    virtual std::vector<Bounds> bounds() const = 0;
    virtual double log_prob(const std::vector<double>& position) = 0;

    virtual std::vector<double> log_prob_batch(
        const std::vector<std::vector<double>>& positions)
    {
        std::vector<double> values;
        values.reserve(positions.size());
        for (const auto& position : positions)
            values.push_back(log_prob(position));
        return values;
    }

    virtual std::vector<std::string> parameter_names() const { return {}; }
    virtual std::vector<std::string> transforms() const { return {}; }

    virtual std::vector<double> residuals(const std::vector<double>&)
    {
        throw std::logic_error("this problem does not provide residuals");
    }
};

inline void validate_problem(Problem& problem)
{
    const auto dimension = problem.dimension();
    const auto bounds = problem.bounds();
    if (dimension == 0 || bounds.size() != dimension)
        throw std::invalid_argument("problem dimension and bounds do not match");
    for (const auto& bound : bounds) {
        if (!(bound.lower < bound.upper))
            throw std::invalid_argument("every lower bound must be below its upper bound");
    }
}

} // namespace moasarc

