#include "moasarc/likelihood.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace moasarc::likelihood {
namespace {

constexpr double negative_infinity = -std::numeric_limits<double>::infinity();

struct LinearStats {
    double source = 0.0;
    double blend = 0.0;
    double chi2 = 0.0;
    double determinant = 0.0;
    double sum_weight = 0.0;
    bool valid = false;
};

LinearStats solve_flux(const double* magnification, std::size_t ndata,
                       const double* flux, const double* error)
{
    double sw = 0.0, swa = 0.0, swa2 = 0.0, swf = 0.0, swaf = 0.0;
    for (std::size_t i = 0; i < ndata; ++i) {
        if (!(std::isfinite(error[i]) && error[i] > 0.0)) return {};
        const double weight = 1.0 / (error[i] * error[i]);
        const double a = magnification[i];
        const double f = flux[i];
        sw += weight;
        swa += weight * a;
        swa2 += weight * a * a;
        swf += weight * f;
        swaf += weight * a * f;
    }
    const double determinant = swa2 * sw - swa * swa;
    if (!(std::isfinite(determinant) && determinant > 0.0)) return {};
    LinearStats result;
    result.source = (swaf * sw - swa * swf) / determinant;
    result.blend = (swa2 * swf - swa * swaf) / determinant;
    result.determinant = determinant;
    result.sum_weight = sw;
    result.valid = std::isfinite(result.source) && std::isfinite(result.blend);
    if (!result.valid) return result;
    for (std::size_t i = 0; i < ndata; ++i) {
        const double residual = flux[i] - result.source * magnification[i] - result.blend;
        result.chi2 += residual * residual / (error[i] * error[i]);
    }
    return result;
}

} // namespace

BatchResult evaluate_batch(
    const double* magnifications, std::size_t npositions, std::size_t ndata,
    const double* flux, const double* error, Distribution distribution,
    FluxMode flux_mode, double nu, const double* sampled_source,
    const double* sampled_blend)
{
    if (!magnifications || !flux || !error || npositions == 0 || ndata == 0)
        throw std::invalid_argument("likelihood batch arrays must be non-empty");
    if (distribution == Distribution::student_t &&
        (!(std::isfinite(nu)) || nu <= 0.0))
        throw std::invalid_argument("Student-t nu must be finite and positive");
    if (distribution == Distribution::student_t && flux_mode == FluxMode::marginalize)
        throw std::invalid_argument("Student-t flux marginalization is unsupported");
    if (flux_mode == FluxMode::sample && (!sampled_source || !sampled_blend))
        throw std::invalid_argument("sampled flux arrays are required");

    BatchResult result;
    result.log_likelihood.assign(npositions, negative_infinity);
    result.source_flux.assign(npositions, std::numeric_limits<double>::quiet_NaN());
    result.blend_flux.assign(npositions, std::numeric_limits<double>::quiet_NaN());
    result.conditional_scale.assign(npositions, std::numeric_limits<double>::quiet_NaN());
    result.conditional_df.assign(npositions, std::numeric_limits<double>::quiet_NaN());
    const double student_norm = distribution == Distribution::student_t
        ? std::lgamma(0.5 * (nu + 1.0)) - std::lgamma(0.5 * nu)
            - 0.5 * std::log(nu * std::acos(-1.0))
        : 0.0;

    for (std::size_t row = 0; row < npositions; ++row) {
        const double* magnification = magnifications + row * ndata;
        bool valid_magnification = true;
        for (std::size_t i = 0; i < ndata; ++i) {
            if (!std::isfinite(magnification[i])) {
                valid_magnification = false;
                break;
            }
        }
        if (!valid_magnification) continue;
        LinearStats stats = solve_flux(magnification, ndata, flux, error);
        double source = stats.source;
        double blend = stats.blend;
        if (flux_mode == FluxMode::sample) {
            source = sampled_source[row];
            blend = sampled_blend[row];
            if (!(std::isfinite(source) && std::isfinite(blend))) continue;
        } else if (!stats.valid) {
            continue;
        }
        result.source_flux[row] = source;
        result.blend_flux[row] = blend;

        if (distribution == Distribution::gaussian && flux_mode == FluxMode::marginalize) {
            const double dof = static_cast<double>(ndata) - 2.0;
            if (!(dof > 0.0 && stats.chi2 > 0.0)) continue;
            result.log_likelihood[row] =
                -0.5 * dof * std::log(stats.chi2) - 0.5 * std::log(stats.determinant);
            const double variance = stats.chi2 / dof * stats.sum_weight / stats.determinant;
            if (variance > 0.0 && std::isfinite(variance)) {
                result.conditional_scale[row] = std::sqrt(variance);
                result.conditional_df[row] = dof;
            }
            continue;
        }

        double total = 0.0;
        bool valid_residuals = true;
        for (std::size_t i = 0; i < ndata; ++i) {
            const double residual = (flux[i] - source * magnification[i] - blend) / error[i];
            if (!std::isfinite(residual)) {
                valid_residuals = false;
                break;
            }
            if (distribution == Distribution::gaussian) {
                total -= 0.5 * residual * residual;
            } else {
                total += student_norm - std::log(error[i])
                    - 0.5 * (nu + 1.0) * std::log1p(residual * residual / nu);
            }
        }
        if (valid_residuals && std::isfinite(total))
            result.log_likelihood[row] = total;
    }
    return result;
}

} // namespace moasarc::likelihood
