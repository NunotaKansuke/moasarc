#include "moasarc/lcbinint_router.hpp"
#include "vbm_bridge.hpp"

#include <cmath>
#include <memory>
#include <vector>

int main()
{
    auto options = lcbi_default_options();
    auto params = lcbi_default_params();
    params.t0 = 0.0;
    params.tE = 1.0;
    params.umin = 0.01;
    params.theta = 0.5;
    params.sep = 0.95;
    params.q = 0.01;
    params.rho = 0.01;
    const std::vector<double> times {-0.2, -0.05, 0.0, 0.05, 0.2};
    std::vector<double> actual(times.size());
    auto* router = moasarc_router_create(&options, 1);
    if (router == nullptr || !moasarc_router_magnification(
            router, times.data(), times.size(), &params, actual.data())) return 1;

    auto mask = std::make_unique<bool[]>(times.size());
    if (!moasarc_router_mask(router, times.size(), mask.get())) return 2;
    for (std::size_t i = 0; i < times.size(); ++i) if (!mask[i]) return 3;

    std::vector<lcbi_geometry> geometry(times.size());
    if (lcbi_finite_source_geometry_array(times.data(), static_cast<int>(times.size()),
        &params, &options, geometry.data()) != LCBI_OK) return 4;
    auto* vbm = moasarc_vbm_create();
    for (std::size_t i = 0; i < times.size(); ++i) {
        const auto& item = geometry[i];
        const double expected = moasarc_vbm_binary_magnification(vbm,
            item.separation, item.mass_ratio, item.source_x, item.source_y,
            item.source_radius, item.limb_darkening_c, item.limb_darkening_d,
            item.absolute_tolerance, item.relative_tolerance);
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected) > 1.0e-10)
            return 5;
    }
    moasarc_vbm_destroy(vbm);
    moasarc_router_destroy(router);
    return 0;
}
