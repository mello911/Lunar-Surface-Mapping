#ifndef LUNAR_SURFACE_MAPPING_SURFACE_ROUGHNESS_HPP
#define LUNAR_SURFACE_MAPPING_SURFACE_ROUGHNESS_HPP

#include "lunar_surface_mapping/grid_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace lunar_surface_mapping {

namespace detail {

// Evaluate 3x3 detrended RMS over local differences d = z - z_center (or scaled halves).
// Local horizontal coordinates on the regular grid are x_j = j * dx, y_i = -i * dy for i,j in {-1, 0, 1}.
// Because {1, x_j, y_i} are mutually orthogonal on the 3x3 grid, the least-squares plane fit
// decouples into d_bar, alpha_x = sum(z_{i,+1} - z_{i,-1}) / 6, and alpha_y = sum(z_{-1,j} - z_{+1,j}) / 6,
// leaving residuals independent of dx and dy for any positive finite spacings.
inline double detrended_rms_3x3_values(const std::array<double, 9>& d) noexcept {
    const double mean_d = (d[0] + d[1] + d[2] + d[3] + d[4] + d[5] + d[6] + d[7] + d[8]) / 9.0;
    const double alpha_x = ((d[2] - d[0]) + (d[5] - d[3]) + (d[8] - d[6])) / 6.0;
    const double alpha_y = ((d[0] - d[6]) + (d[1] - d[7]) + (d[2] - d[8])) / 6.0;

    double sum_sq = 0.0;
    for (int row_off = -1; row_off <= 1; ++row_off) {
        const std::size_t base = static_cast<std::size_t>((row_off + 1) * 3);
        const double y_term = static_cast<double>(row_off) * alpha_y;
        for (int col_off = -1; col_off <= 1; ++col_off) {
            const double residual =
                (d[base + static_cast<std::size_t>(col_off + 1)] - mean_d) -
                static_cast<double>(col_off) * alpha_x + y_term;
            sum_sq += residual * residual;
        }
    }
    return std::sqrt(sum_sq / 9.0);
}

inline double detrended_rms_3x3(const std::array<double, 9>& z) {
    const double z_center = z[4];
    std::array<double, 9> d{};
    bool all_finite = true;
    bool any_nonzero = false;
    for (std::size_t k = 0; k < 9; ++k) {
        d[k] = z[k] - z_center;
        all_finite = all_finite && std::isfinite(d[k]);
        any_nonzero = any_nonzero || (d[k] != 0.0);
    }
    if (!any_nonzero && all_finite) {
        return 0.0;
    }

    if (all_finite) [[likely]] {
        const double rms = detrended_rms_3x3_values(d);
        if (std::isfinite(rms) && rms > 0.0) [[likely]] {
            return rms;
        }
    }

    // Scaled fallback avoids intermediate overflow/underflow in residual squaring and z - z_center.
    std::array<double, 9> scaled{};
    double multiplier = 1.0;
    double max_abs = 0.0;
    if (all_finite) {
        for (std::size_t k = 0; k < 9; ++k) {
            max_abs = std::max(max_abs, std::abs(d[k]));
        }
        scaled = d;
    } else {
        multiplier = 2.0;
        for (std::size_t k = 0; k < 9; ++k) {
            scaled[k] = 0.5 * z[k] - 0.5 * z_center;
            max_abs = std::max(max_abs, std::abs(scaled[k]));
        }
    }
    if (max_abs == 0.0) {
        return 0.0;
    }
    for (double& value : scaled) {
        value /= max_abs;
    }
    // Multiply max_abs last so 2.0 * rms_scaled (< 1.0 when half-scaled) cannot prematurely overflow.
    const double rms = max_abs * (multiplier * detrended_rms_3x3_values(scaled));
    if (!std::isfinite(rms)) {
        throw std::overflow_error("surface roughness exceeds float64 range");
    }
    return rms;
}

}  // namespace detail

struct SurfaceRoughnessBuffers {
    double* roughness;
    std::uint8_t* valid_mask;
};

// Compute 3x3 detrended RMS surface roughness in metres on a regular rectangular grid.
template <std::floating_point T>
void surface_roughness(
    GridView<T> elevation,
    GridView<std::uint8_t> valid_mask,
    double dx,
    double dy,
    SurfaceRoughnessBuffers output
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
    if (!output.roughness || !output.valid_mask) {
        throw std::invalid_argument("non-empty grids require output buffers");
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::size_t total_cells = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    if (rows < 3 || cols < 3) {
        std::fill_n(output.roughness, total_cells, nan);
        std::fill_n(output.valid_mask, total_cells, std::uint8_t{0});
        return;
    }

    const auto stride = static_cast<std::size_t>(cols);
    std::fill_n(output.roughness, stride, nan);
    std::fill_n(output.valid_mask, stride, std::uint8_t{0});

    const std::size_t last_row_offset = static_cast<std::size_t>(rows - 1) * stride;
    std::fill_n(output.roughness + last_row_offset, stride, nan);
    std::fill_n(output.valid_mask + last_row_offset, stride, std::uint8_t{0});

    for (std::ptrdiff_t row = 1; row < rows - 1; ++row) {
        const std::size_t row_offset = static_cast<std::size_t>(row) * stride;
        output.roughness[row_offset] = nan;
        output.valid_mask[row_offset] = 0;

        for (std::ptrdiff_t col = 1; col < cols - 1; ++col) {
            const std::size_t idx = row_offset + static_cast<std::size_t>(col);
            std::array<double, 9> window{};
            bool valid = true;
            std::size_t k = 0;
            for (std::ptrdiff_t r_off = -1; r_off <= 1 && valid; ++r_off) {
                for (std::ptrdiff_t c_off = -1; c_off <= 1; ++c_off) {
                    if (!valid_mask(row + r_off, col + c_off)) {
                        valid = false;
                        break;
                    }
                    const double sample = static_cast<double>(elevation(row + r_off, col + c_off));
                    if (!std::isfinite(sample)) {
                        valid = false;
                        break;
                    }
                    window[k++] = sample;
                }
            }
            if (!valid) {
                output.roughness[idx] = nan;
                output.valid_mask[idx] = 0;
                continue;
            }
            output.roughness[idx] = detail::detrended_rms_3x3(window);
            output.valid_mask[idx] = 1;
        }

        const std::size_t right_idx = row_offset + stride - 1;
        output.roughness[right_idx] = nan;
        output.valid_mask[right_idx] = 0;
    }
}

}  // namespace lunar_surface_mapping

#endif  // LUNAR_SURFACE_MAPPING_SURFACE_ROUGHNESS_HPP
