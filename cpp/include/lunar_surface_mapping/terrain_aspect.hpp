#ifndef LUNAR_SURFACE_MAPPING_TERRAIN_ASPECT_HPP
#define LUNAR_SURFACE_MAPPING_TERRAIN_ASPECT_HPP

#include "lunar_surface_mapping/grid_view.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace lunar_surface_mapping {

struct TerrainAspectBuffers {
    double* aspect;
    std::uint8_t* valid_mask;
};

// Compute downhill aspect in degrees [0, 360) in projected grid coordinates:
// 0 = +Y, 90 = +X, 180 = -Y, 270 = -X. Flat (0, 0), masked, and non-finite cells are invalid.
template <std::floating_point Tx, std::floating_point Ty>
void terrain_aspect(
    GridView<Tx> dz_dx,
    GridView<Ty> dz_dy,
    GridView<std::uint8_t> valid_mask,
    TerrainAspectBuffers output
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
    if (!output.aspect || !output.valid_mask) {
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
                output.aspect[idx] = nan;
                output.valid_mask[idx] = 0;
                continue;
            }
            const double gx = static_cast<double>(dz_dx(row, col));
            const double gy = static_cast<double>(dz_dy(row, col));
            if (!std::isfinite(gx) || !std::isfinite(gy) || (gx == 0.0 && gy == 0.0)) {
                output.aspect[idx] = nan;
                output.valid_mask[idx] = 0;
                continue;
            }
            double angle = std::atan2(-gx, -gy) * rad_to_deg;
            if (angle < 0.0) {
                angle += 360.0;
            }
            // Canonicalize -0.0 and tiny negative angles that round up to 360.0 into [0.0, 360.0).
            if (angle >= 360.0 || angle == 0.0) {
                angle = 0.0;
            }
            output.aspect[idx] = angle;
            output.valid_mask[idx] = 1;
        }
    }
}

}  // namespace lunar_surface_mapping

#endif  // LUNAR_SURFACE_MAPPING_TERRAIN_ASPECT_HPP
