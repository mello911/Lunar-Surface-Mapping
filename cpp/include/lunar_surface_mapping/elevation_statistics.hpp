#ifndef LUNAR_SURFACE_MAPPING_ELEVATION_STATISTICS_HPP
#define LUNAR_SURFACE_MAPPING_ELEVATION_STATISTICS_HPP

#include "lunar_surface_mapping/grid_view.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace lunar_surface_mapping {

struct ElevationStatistics {
    std::size_t valid_count;
    double minimum;
    double maximum;
    double mean;
    double variance;
    double standard_deviation;
    double range;
};

template <std::floating_point T>
ElevationStatistics elevation_statistics(GridView<T> elevation, GridView<std::uint8_t> valid_mask) {
    if (elevation.shape != valid_mask.shape) {
        throw std::invalid_argument("elevation and valid_mask must have the same shape");
    }
    const auto [rows, cols] = elevation.shape;
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("grid dimensions must be non-negative");
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const ElevationStatistics empty{0, nan, nan, nan, nan, nan, nan};
    if (rows == 0 || cols == 0) {
        return empty;
    }
    if (!elevation.data || !valid_mask.data) {
        throw std::invalid_argument("non-empty grids require both data buffers");
    }

    std::size_t count = 0;
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    double mean = 0.0;
    double residual = 0.0;
    double m2 = 0.0;
    for (std::ptrdiff_t row = 0; row < rows; ++row) {
        for (std::ptrdiff_t col = 0; col < cols; ++col) {
            if (!valid_mask(row, col)) {
                continue;
            }
            const double x = elevation(row, col);
            if (!std::isfinite(x)) {
                continue;
            }
            ++count;
            minimum = std::min(minimum, x);
            maximum = std::max(maximum, x);

            // Welford's update with the rounding residual carried into the next mean.
            const double delta = (x - mean) - residual;
            const double increment = residual + delta / static_cast<double>(count);
            const double next_mean = mean + increment;
            residual = increment - (next_mean - mean);
            mean = next_mean;
            m2 += delta * ((x - mean) - residual);
        }
    }
    if (count == 0) {
        return empty;
    }
    const double range = maximum - minimum;
    if (!std::isfinite(m2) || !std::isfinite(range)) {
        throw std::overflow_error("elevation statistics exceed float64 accumulation range");
    }
    const double variance = m2 / static_cast<double>(count);
    return {count, minimum, maximum, mean + residual, variance, std::sqrt(variance), range};
}

}  // namespace lunar_surface_mapping

#endif  // LUNAR_SURFACE_MAPPING_ELEVATION_STATISTICS_HPP
