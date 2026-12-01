#include "vbm_bridge.hpp"

#include <VBMicrolensingLibrary.h>

#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>

struct moasarc_vbm_context {
    VBMicrolensing solver;
    std::mutex mutex;
    std::atomic<std::uint64_t> calls {0};
    std::atomic<std::uint64_t> failures {0};
};

namespace {

double binary_magnification_unlocked(
    VBMicrolensing& solver,
    double separation,
    double mass_ratio,
    double source_x,
    double source_y,
    double source_radius,
    double limb_darkening_c,
    double limb_darkening_d,
    double absolute_tolerance,
    double relative_tolerance)
{
    solver.Tol = absolute_tolerance;
    solver.RelTol = relative_tolerance;
    solver.a1 = limb_darkening_c;
    solver.a2 = limb_darkening_d;
    const bool uniform = limb_darkening_c == 0.0 && limb_darkening_d == 0.0;
    solver.SetLDprofile(
        uniform || limb_darkening_d == 0.0
            ? VBMicrolensing::LDlinear
            : VBMicrolensing::LDsquareroot);

    const bool reciprocal = std::abs(mass_ratio) > 1.0;
    const double q = reciprocal
        ? 1.0 / std::abs(mass_ratio) : std::abs(mass_ratio);
    const double x = reciprocal ? -source_x : source_x;
    const double y = reciprocal ? -source_y : source_y;
    return source_radius <= 0.0
        ? solver.BinaryMag0(std::abs(separation), q, x, y)
        : uniform
        ? solver.BinaryMag2(std::abs(separation), q, x, y, source_radius)
        : solver.BinaryMagDark(
            std::abs(separation), q, x, y, source_radius,
            absolute_tolerance);
}

} // namespace

extern "C" moasarc_vbm_context* moasarc_vbm_create()
{
    return new moasarc_vbm_context();
}

extern "C" void moasarc_vbm_destroy(moasarc_vbm_context* context)
{
    delete context;
}

extern "C" double moasarc_vbm_binary_magnification(
    moasarc_vbm_context* context,
    double separation,
    double mass_ratio,
    double source_x,
    double source_y,
    double source_radius,
    double limb_darkening_c,
    double limb_darkening_d,
    double absolute_tolerance,
    double relative_tolerance)
{
    if (context == nullptr) return std::numeric_limits<double>::quiet_NaN();
    std::lock_guard<std::mutex> lock(context->mutex);
    try {
        const double value = binary_magnification_unlocked(
            context->solver, separation, mass_ratio, source_x, source_y,
            source_radius, limb_darkening_c, limb_darkening_d,
            absolute_tolerance, relative_tolerance);
        context->calls.fetch_add(1, std::memory_order_relaxed);
        if (!(std::isfinite(value) && value > 0.0)) {
            context->failures.fetch_add(1, std::memory_order_relaxed);
        }
        return value;
    } catch (...) {
        context->failures.fetch_add(1, std::memory_order_relaxed);
        return std::numeric_limits<double>::quiet_NaN();
    }
}

extern "C" bool moasarc_vbm_binary_magnification_batch(
    moasarc_vbm_context* context,
    std::size_t count,
    const double* separation,
    const double* mass_ratio,
    const double* source_x,
    const double* source_y,
    const double* source_radius,
    const double* limb_darkening_c,
    const double* limb_darkening_d,
    const double* absolute_tolerance,
    const double* relative_tolerance,
    double* output)
{
    if (context == nullptr || count == 0 || separation == nullptr ||
        mass_ratio == nullptr || source_x == nullptr || source_y == nullptr ||
        source_radius == nullptr || limb_darkening_c == nullptr ||
        limb_darkening_d == nullptr || absolute_tolerance == nullptr ||
        relative_tolerance == nullptr ||
        output == nullptr) return false;
    std::lock_guard<std::mutex> lock(context->mutex);
    try {
        for (std::size_t index = 0; index < count; ++index) {
            const double value = binary_magnification_unlocked(
                context->solver, separation[index], mass_ratio[index],
                source_x[index], source_y[index], source_radius[index],
                limb_darkening_c[index], limb_darkening_d[index],
                absolute_tolerance[index], relative_tolerance[index]);
            if (!(std::isfinite(value) && value > 0.0)) {
                context->failures.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            output[index] = value;
        }
        context->calls.fetch_add(count, std::memory_order_relaxed);
        return true;
    } catch (...) {
        context->failures.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
}

extern "C" std::uint64_t moasarc_vbm_calls(
    const moasarc_vbm_context* context)
{
    return context == nullptr
        ? 0 : context->calls.load(std::memory_order_relaxed);
}

extern "C" std::uint64_t moasarc_vbm_failures(
    const moasarc_vbm_context* context)
{
    return context == nullptr
        ? 0 : context->failures.load(std::memory_order_relaxed);
}

extern "C" void moasarc_vbm_reset_stats(moasarc_vbm_context* context)
{
    if (context == nullptr) return;
    context->calls.store(0, std::memory_order_relaxed);
    context->failures.store(0, std::memory_order_relaxed);
}
