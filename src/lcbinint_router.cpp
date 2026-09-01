#include "moasarc/lcbinint_router.hpp"
#include "vbm_bridge.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace {

bool recommend_vbm(double rho, double caustic_distance, double point_magnification,
                   double limb_c, double limb_d)
{
    if (!(rho > 0.0) || !std::isfinite(caustic_distance) ||
        !std::isfinite(point_magnification)) return false;
    const double distance_ratio = caustic_distance / rho;
    const double point = std::abs(point_magnification);
    const bool uniform = limb_c == 0.0 && limb_d == 0.0;
    return uniform
        ? point < 1000.0 && !(distance_ratio > 0.95 && distance_ratio < 1.05)
        : point < 5.0 && distance_ratio > 1.05;
}

bool same_times(const std::vector<double>& left, const double* right, std::size_t count)
{
    if (left.size() != count) return false;
    for (std::size_t i = 0; i < count; ++i)
        if (left[i] != right[i]) return false;
    return true;
}

bool finite_positive(double value) { return std::isfinite(value) && value > 0.0; }

} // namespace

struct moasarc_router_context {
    lcbi_options options;
    moasarc_vbm_context* vbm;
    bool force_vbm;
    bool valid = false;
    std::vector<double> pilot_times;
    std::vector<bool> mask;

    explicit moasarc_router_context(const lcbi_options& value, bool forced)
        : options(value), vbm(moasarc_vbm_create()), force_vbm(forced) {}
    ~moasarc_router_context() { moasarc_vbm_destroy(vbm); }
};

namespace {

bool calibrate(moasarc_router_context& context, const double* times, std::size_t count,
               const lcbi_params& params, double* pilot_output)
{
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max())) return false;
    std::vector<lcbi_result> results(count);
    if (lcbi_magnification_array(times, static_cast<int>(count), &params,
                                 &context.options, results.data()) != LCBI_OK)
        return false;
    context.pilot_times.assign(times, times + count);
    context.mask.resize(count);
    std::size_t selected = 0;
    for (std::size_t i = 0; i < count; ++i) {
        context.mask[i] = context.force_vbm || recommend_vbm(
            params.rho, results[i].caustic_distance,
            results[i].point_source_magnification,
            params.limb_darkening_c, params.limb_darkening_d);
        selected += context.mask[i];
        pilot_output[i] = results[i].magnification;
    }
    if (!context.force_vbm) {
        const bool use_vbm = selected * 2 > count;
        std::fill(context.mask.begin(), context.mask.end(), use_vbm);
    }
    context.valid = true;
    return true;
}

bool evaluate(moasarc_router_context& context, const double* times, std::size_t count,
              const lcbi_params& params, double* output)
{
    if (count == 0) return true;
    if (!context.valid || !same_times(context.pilot_times, times, count)) {
        if (!calibrate(context, times, count, params, output)) return false;
        // Forced VBM has no native epochs to preserve, so use its calibrated
        // geometry immediately.  Auto deliberately returns the pilot's full
        // lcbinint result and only routes subsequent parameter rows.
        if (!context.force_vbm) return true;
    }

    std::vector<std::size_t> routed;
    routed.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (context.mask[i]) routed.push_back(i);
        else {
            lcbi_result result{};
            if (lcbi_magnification(times[i], &params, &context.options, &result) != LCBI_OK)
                return false;
            output[i] = result.magnification;
        }
    }
    if (routed.empty()) return true;

    std::vector<double> routed_times;
    routed_times.reserve(routed.size());
    for (const auto index : routed) routed_times.push_back(times[index]);
    std::vector<lcbi_geometry> geometry(routed.size());
    const auto status = lcbi_finite_source_geometry_array(
        routed_times.data(), static_cast<int>(routed_times.size()), &params,
        &context.options, geometry.data());
    if (status != LCBI_OK && status != LCBI_UNSUPPORTED) return false;

    std::vector<double> separation, ratio, x, y, radius, c, d, atol, rtol, values(routed.size());
    for (std::size_t i = 0; i < routed.size(); ++i) {
        const auto& item = geometry[i];
        separation.push_back(item.separation); ratio.push_back(item.mass_ratio);
        x.push_back(item.source_x); y.push_back(item.source_y); radius.push_back(item.source_radius);
        c.push_back(item.limb_darkening_c); d.push_back(item.limb_darkening_d);
        atol.push_back(item.absolute_tolerance); rtol.push_back(item.relative_tolerance);
    }
    const bool batched = moasarc_vbm_binary_magnification_batch(
        context.vbm, routed.size(), separation.data(), ratio.data(), x.data(), y.data(),
        radius.data(), c.data(), d.data(), atol.data(), rtol.data(), values.data());
    for (std::size_t i = 0; i < routed.size(); ++i) {
        double value = batched ? values[i] : moasarc_vbm_binary_magnification(
            context.vbm, separation[i], ratio[i], x[i], y[i], radius[i], c[i], d[i],
            atol[i], rtol[i]);
        if (!finite_positive(value)) {
            lcbi_result fallback{};
            if (lcbi_magnification(times[routed[i]], &params, &context.options, &fallback) != LCBI_OK)
                return false;
            value = fallback.magnification;
        }
        output[routed[i]] = value;
    }
    return true;
}

} // namespace

extern "C" moasarc_router_context* moasarc_router_create(const lcbi_options* options, int force_vbm)
{
    if (options == nullptr) return nullptr;
    try { return new moasarc_router_context(*options, force_vbm != 0); }
    catch (...) { return nullptr; }
}
extern "C" void moasarc_router_destroy(moasarc_router_context* context) { delete context; }
extern "C" bool moasarc_router_magnification(moasarc_router_context* context,
    const double* times, std::size_t count, const lcbi_params* params, double* output)
{
    return context != nullptr && params != nullptr && output != nullptr &&
        (count == 0 || times != nullptr) && evaluate(*context, times, count, *params, output);
}
extern "C" bool moasarc_router_magnification_batch(moasarc_router_context* context,
    const double* times, std::size_t count, const lcbi_params* parameters,
    std::size_t n_rows, double* output)
{
    if (context == nullptr || output == nullptr || (n_rows != 0 && parameters == nullptr) ||
        (count != 0 && times == nullptr)) return false;
    for (std::size_t row = 0; row < n_rows; ++row)
        if (!evaluate(*context, times, count, parameters[row], output + row * count)) return false;
    return true;
}
extern "C" std::uint64_t moasarc_router_vbm_calls(const moasarc_router_context* context)
{ return context == nullptr ? 0 : moasarc_vbm_calls(context->vbm); }
extern "C" std::uint64_t moasarc_router_vbm_failures(const moasarc_router_context* context)
{ return context == nullptr ? 0 : moasarc_vbm_failures(context->vbm); }
extern "C" void moasarc_router_reset_stats(moasarc_router_context* context)
{ if (context != nullptr) moasarc_vbm_reset_stats(context->vbm); }
extern "C" bool moasarc_router_mask(const moasarc_router_context* context,
    std::size_t count, bool* output)
{
    if (context == nullptr || output == nullptr || !context->valid || context->mask.size() != count)
        return false;
    for (std::size_t i = 0; i < count; ++i) output[i] = context->mask[i];
    return true;
}
