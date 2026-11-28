#ifndef LUNAR_SURFACE_MAPPING_TERRAIN_GRADIENT_HPP
#define LUNAR_SURFACE_MAPPING_TERRAIN_GRADIENT_HPP

#include "lunar_surface_mapping/grid_view.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace lunar_surface_mapping {

namespace detail {

inline double central_difference(
    double positive, double negative, double spacing, double two_spacing, bool finite_two_spacing) {
    if (finite_two_spacing) [[likely]] {
        const double gradient = (positive - negative) / two_spacing;
        if (std::isfinite(gradient)) [[likely]] {
            return gradient;
        }
    }
    // Resolve cases where positive - negative or 2 * spacing overflows double even though the ratio is finite.
    const double scaled = (0.5 * positive - 0.5 * negative) / spacing;
    if (!std::isfinite(scaled)) {
        throw std::overflow_error("terrain gradient exceeds float64 range");
    }
    return scaled;
}

}  // namespace detail

struct TerrainGradientBuffers {
    double* dz_dx;
    double* dz_dy;
    std::uint8_t* valid_mask;
};

// Compute central-difference derivatives in projected coordinates (columns -> +X, rows -> -Y).
template <std::floating_point T>
void terrain_gradient(
    GridView<T> elevation,
    GridView<std::uint8_t> valid_mask,
    double dx,
    double dy,
    TerrainGradientBuffers output
) {
    if (elevation.shape != valid_mask.shape) {
        throw std::invalid_argument("elevation and valid_mask must have the same shape");
    }
    const auto [rows, cols] = elevation.shape;
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("grid dimensions must be non-negative");
    }
    if (!std::isfinite(dx) || dx <= 0.0 || !std::isfinite(dy) || dy <= 0.0) {
        throw std::invalid_argument("pixel spacing dx and dy must be finite and strictly positive");
    }
    if (rows == 0 || cols == 0) {
        return;
    }
    if (!elevation.data || !valid_mask.data) {
        throw std::invalid_argument("non-empty grids require both input data buffers");
    }
    if (!output.dz_dx || !output.dz_dy || !output.valid_mask) {
        throw std::invalid_argument("non-empty grids require output buffers");
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::size_t total_cells = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (rows < 3 || cols < 3) {
        std::fill_n(output.dz_dx, total_cells, nan);
        std::fill_n(output.dz_dy, total_cells, nan);
        std::fill_n(output.valid_mask, total_cells, std::uint8_t{0});
        return;
    }

    const auto stride = static_cast<std::size_t>(cols);
    std::fill_n(output.dz_dx, stride, nan);
    std::fill_n(output.dz_dy, stride, nan);
    std::fill_n(output.valid_mask, stride, std::uint8_t{0});

    const std::size_t last_row_offset = static_cast<std::size_t>(rows - 1) * stride;
    std::fill_n(output.dz_dx + last_row_offset, stride, nan);
    std::fill_n(output.dz_dy + last_row_offset, stride, nan);
    std::fill_n(output.valid_mask + last_row_offset, stride, std::uint8_t{0});

    const double two_dx = 2.0 * dx;
    const double two_dy = 2.0 * dy;
    const bool finite_two_dx = std::isfinite(two_dx);
    const bool finite_two_dy = std::isfinite(two_dy);

    for (std::ptrdiff_t row = 1; row < rows - 1; ++row) {
        const std::size_t row_offset = static_cast<std::size_t>(row) * stride;
        output.dz_dx[row_offset] = nan;
        output.dz_dy[row_offset] = nan;
        output.valid_mask[row_offset] = 0;

        for (std::ptrdiff_t col = 1; col < cols - 1; ++col) {
            const std::size_t idx = row_offset + static_cast<std::size_t>(col);
            if (!valid_mask(row, col) ||
                !valid_mask(row, col - 1) || !valid_mask(row, col + 1) ||
                !valid_mask(row - 1, col) || !valid_mask(row + 1, col)) {
                output.dz_dx[idx] = nan;
                output.dz_dy[idx] = nan;
                output.valid_mask[idx] = 0;
                continue;
            }
            const double z_c = static_cast<double>(elevation(row, col));
            const double z_w = static_cast<double>(elevation(row, col - 1));
            const double z_e = static_cast<double>(elevation(row, col + 1));
            const double z_n = static_cast<double>(elevation(row - 1, col));
            const double z_s = static_cast<double>(elevation(row + 1, col));
            if (!std::isfinite(z_c) || !std::isfinite(z_w) || !std::isfinite(z_e) ||
                !std::isfinite(z_n) || !std::isfinite(z_s)) {
                output.dz_dx[idx] = nan;
                output.dz_dy[idx] = nan;
                output.valid_mask[idx] = 0;
                continue;
            }

            output.dz_dx[idx] = detail::central_difference(z_e, z_w, dx, two_dx, finite_two_dx);
            output.dz_dy[idx] = detail::central_difference(z_n, z_s, dy, two_dy, finite_two_dy);
            output.valid_mask[idx] = 1;
        }

        const std::size_t right_idx = row_offset + stride - 1;
        output.dz_dx[right_idx] = nan;
        output.dz_dy[right_idx] = nan;
        output.valid_mask[right_idx] = 0;
    }
}

}  // namespace lunar_surface_mapping

#endif  // LUNAR_SURFACE_MAPPING_TERRAIN_GRADIENT_HPP
