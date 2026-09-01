#pragma once

#include <cstddef>
#include <cstdint>

#include <lcbinint/lcbinint.h>

#if defined(_WIN32)
#define MOASARC_ROUTER_EXPORT __declspec(dllexport)
#else
#define MOASARC_ROUTER_EXPORT __attribute__((visibility("default")))
#endif

struct moasarc_router_context;

extern "C" {

MOASARC_ROUTER_EXPORT moasarc_router_context* moasarc_router_create(
    const lcbi_options* options, int force_vbm);
MOASARC_ROUTER_EXPORT void moasarc_router_destroy(moasarc_router_context* context);
MOASARC_ROUTER_EXPORT bool moasarc_router_magnification(
    moasarc_router_context* context, const double* times, std::size_t count,
    const lcbi_params* params, double* output);
MOASARC_ROUTER_EXPORT bool moasarc_router_magnification_batch(
    moasarc_router_context* context, const double* times, std::size_t count,
    const lcbi_params* parameters, std::size_t n_rows, double* output);
MOASARC_ROUTER_EXPORT std::uint64_t moasarc_router_vbm_calls(
    const moasarc_router_context* context);
MOASARC_ROUTER_EXPORT std::uint64_t moasarc_router_vbm_failures(
    const moasarc_router_context* context);
MOASARC_ROUTER_EXPORT void moasarc_router_reset_stats(
    moasarc_router_context* context);
MOASARC_ROUTER_EXPORT bool moasarc_router_mask(
    const moasarc_router_context* context, std::size_t count, bool* output);

}
