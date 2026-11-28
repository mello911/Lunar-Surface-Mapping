#include "lunar_surface_mapping/numerics.hpp"

#include <stdexcept>

namespace lunar_surface_mapping {

double sum_array(const double* values, std::size_t count) {
    if (values == nullptr && count != 0) {
        throw std::invalid_argument("values must not be null when count is non-zero");
    }

    double sum = 0.0;
    for (std::size_t index = 0; index < count; ++index) {
        sum += values[index];
    }
    return sum;
}

}  // namespace lunar_surface_mapping
