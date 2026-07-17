#pragma once

#include <cstddef>
#include <vector>

namespace moasarc::likelihood {

enum class Distribution { gaussian, student_t };
enum class FluxMode { fit, sample, marginalize };

struct BatchResult {
    std::vector<double> log_likelihood;
    std::vector<double> source_flux;
    std::vector<double> blend_flux;
    std::vector<double> conditional_scale;
    std::vector<double> conditional_df;
};

// Evaluate one dataset for a batch of parameter positions. Magnifications use
// row-major [position, datum] storage. sampled_source/blend may be null unless
// flux_mode is sample.
BatchResult evaluate_batch(
    const double* magnifications, std::size_t npositions, std::size_t ndata,
    const double* flux, const double* error, Distribution distribution,
    FluxMode flux_mode, double nu, const double* sampled_source = nullptr,
    const double* sampled_blend = nullptr);

} // namespace moasarc::likelihood
