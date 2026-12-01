#pragma once

#include <cstdint>
#include <cstddef>

#if defined(_WIN32)
#define MOASARC_VBM_EXPORT __declspec(dllexport)
#else
#define MOASARC_VBM_EXPORT __attribute__((visibility("default")))
#endif

struct moasarc_vbm_context;

extern "C" {

MOASARC_VBM_EXPORT moasarc_vbm_context* moasarc_vbm_create();
MOASARC_VBM_EXPORT void moasarc_vbm_destroy(moasarc_vbm_context* context);
MOASARC_VBM_EXPORT double moasarc_vbm_binary_magnification(
    moasarc_vbm_context* context,
    double separation,
    double mass_ratio,
    double source_x,
    double source_y,
    double source_radius,
    double limb_darkening_c,
    double limb_darkening_d,
    double absolute_tolerance,
    double relative_tolerance);
MOASARC_VBM_EXPORT bool moasarc_vbm_binary_magnification_batch(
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
    double* output);
MOASARC_VBM_EXPORT std::uint64_t moasarc_vbm_calls(
    const moasarc_vbm_context* context);
MOASARC_VBM_EXPORT std::uint64_t moasarc_vbm_failures(
    const moasarc_vbm_context* context);
MOASARC_VBM_EXPORT void moasarc_vbm_reset_stats(
    moasarc_vbm_context* context);

}
