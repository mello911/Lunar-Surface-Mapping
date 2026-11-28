#ifndef LUNAR_SURFACE_MAPPING_TERRAIN_SLOPE_HPP
#define LUNAR_SURFACE_MAPPING_TERRAIN_SLOPE_HPP

#include "lunar_surface_mapping/grid_view.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace lunar_surface_mapping {

struct TerrainSlopeBuffers {
    double* slope;
    std::uint8_t* valid_mask;
};

// Compute slope in degrees [0, 90] from projected terrain gradients (dz/dx, dz/dy).
template <std::floating_point Tx, std::floating_point Ty>
void terrain_slope(
    GridView<Tx> dz_dx,
    GridView<Ty> dz_dy,
    GridView<std::uint8_t> valid_mask,
    TerrainSlopeBuffers output
) {
    if (dz_dx.shape != dz_dy.shape || dz_dx.shape != valid_mask.shape) {
        throw std::invalid_argument("dz_dx, dz_dy, and valid_mask must have the same shape");
    }
    const auto [rows, cols] = dz_dx.shape;
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("grid dimensions must be non-negative");
    }
    if (rows == 0 || cols == 0) {
        return;
    }
    if (!dz_dx.data || !dz_dy.data || !valid_mask.data) {
        throw std::invalid_argument("non-empty grids require all input data buffers");
    }
    if (!output.slope || !output.valid_mask) {
        throw std::invalid_argument("non-empty grids require output buffers");
    }

    constexpr double rad_to_deg = 180.0 / std::numbers::pi;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto stride = static_cast<std::size_t>(cols);

    for (std::ptrdiff_t row = 0; row < rows; ++row) {
        const std::size_t row_offset = static_cast<std::size_t>(row) * stride;
        for (std::ptrdiff_t col = 0; col < cols; ++col) {
            const std::size_t idx = row_offset + static_cast<std::size_t>(col);
            if (!valid_mask(row, col)) {
                output.slope[idx] = nan;
                output.valid_mask[idx] = 0;
                continue;
            }
            const double gx = static_cast<double>(dz_dx(row, col));
            const double gy = static_cast<double>(dz_dy(row, col));
            if (!std::isfinite(gx) || !std::isfinite(gy)) {
                output.slope[idx] = nan;
                output.valid_mask[idx] = 0;
                continue;
            }
            output.slope[idx] = std::min(90.0, std::atan(std::hypot(gx, gy)) * rad_to_deg);
            output.valid_mask[idx] = 1;
        }
    }
}

}  // namespace lunar_surface_mapping

#endif  // LUNAR_SURFACE_MAPPING_TERRAIN_SLOPE_HPP
