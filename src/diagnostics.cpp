#include "moasarc/diagnostics.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace moasarc::diagnostics {
namespace {

void fft(std::vector<std::complex<double>>& values, bool inverse)
{
    const std::size_t n = values.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(values[i], values[j]);
    }
    const double pi = std::acos(-1.0);
    for (std::size_t length = 2; length <= n; length <<= 1) {
        const double angle = 2.0 * pi / static_cast<double>(length)
            * (inverse ? 1.0 : -1.0);
        const std::complex<double> root(std::cos(angle), std::sin(angle));
        for (std::size_t begin = 0; begin < n; begin += length) {
            std::complex<double> factor(1.0, 0.0);
            for (std::size_t offset = 0; offset < length / 2; ++offset) {
                const auto even = values[begin + offset];
                const auto odd = values[begin + offset + length / 2] * factor;
                values[begin + offset] = even + odd;
                values[begin + offset + length / 2] = even - odd;
                factor *= root;
            }
        }
    }
    if (inverse)
        for (auto& value : values) value /= static_cast<double>(n);
}

double tau_parameter(const double* samples, int nsteps, int nwalkers,
                     int dimension, int parameter, double c)
{
    std::size_t nfft = 1;
    while (nfft < static_cast<std::size_t>(2 * nsteps)) nfft <<= 1;
    std::vector<double> acf(static_cast<std::size_t>(nsteps), 0.0);
    std::vector<std::complex<double>> buffer(nfft);
    for (int walker = 0; walker < nwalkers; ++walker) {
        double mean = 0.0;
        for (int step = 0; step < nsteps; ++step)
            mean += samples[(step * nwalkers + walker) * dimension + parameter];
        mean /= static_cast<double>(nsteps);
        std::fill(buffer.begin(), buffer.end(), std::complex<double>(0.0, 0.0));
        for (int step = 0; step < nsteps; ++step)
            buffer[static_cast<std::size_t>(step)] =
                samples[(step * nwalkers + walker) * dimension + parameter] - mean;
        fft(buffer, false);
        for (auto& value : buffer) value = std::norm(value);
        fft(buffer, true);
        for (int lag = 0; lag < nsteps; ++lag)
            acf[static_cast<std::size_t>(lag)] += buffer[static_cast<std::size_t>(lag)].real();
    }
    if (!(acf[0] > 0.0)) return std::numeric_limits<double>::quiet_NaN();
    for (double& value : acf) value /= acf[0];
    double tau = 1.0;
    for (int lag = 1; lag < nsteps; ++lag) {
        tau += 2.0 * acf[static_cast<std::size_t>(lag)];
        if (static_cast<double>(lag) >= c * tau) break;
    }
    return tau;
}

} // namespace

std::vector<double> integrated_autocorrelation_time(
    const double* samples, int nsteps, int nwalkers, int dimension, double c)
{
    if (!samples || nsteps < 1 || nwalkers < 1 || dimension < 1)
        throw std::invalid_argument("chain dimensions must be positive");
    if (!(std::isfinite(c) && c > 0.0))
        throw std::invalid_argument("window multiplier must be positive");
    std::vector<double> result(static_cast<std::size_t>(dimension));
    if (nsteps < 4 || nwalkers < 2) {
        std::fill(result.begin(), result.end(), std::numeric_limits<double>::quiet_NaN());
        return result;
    }
    for (int parameter = 0; parameter < dimension; ++parameter)
        result[static_cast<std::size_t>(parameter)] =
            tau_parameter(samples, nsteps, nwalkers, dimension, parameter, c);
    return result;
}

std::vector<double> effective_sample_size(
    const double* samples, int nsteps, int nwalkers, int dimension, double c)
{
    auto result = integrated_autocorrelation_time(
        samples, nsteps, nwalkers, dimension, c);
    const double total = static_cast<double>(nsteps) * nwalkers;
    for (double& value : result) value = total / value;
    return result;
}

} // namespace moasarc::diagnostics
