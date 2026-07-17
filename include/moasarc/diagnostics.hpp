#pragma once

#include <vector>

namespace moasarc::diagnostics {

// Input layout is [step, walker, parameter].
std::vector<double> integrated_autocorrelation_time(
    const double* samples, int nsteps, int nwalkers, int dimension,
    double window_multiplier = 5.0);

std::vector<double> effective_sample_size(
    const double* samples, int nsteps, int nwalkers, int dimension,
    double window_multiplier = 5.0);

} // namespace moasarc::diagnostics
