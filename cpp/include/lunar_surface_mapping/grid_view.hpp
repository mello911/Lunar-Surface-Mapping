#ifndef LUNAR_SURFACE_MAPPING_GRID_VIEW_HPP
#define LUNAR_SURFACE_MAPPING_GRID_VIEW_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>

namespace lunar_surface_mapping {

// Non-owning view. data addresses logical cell (0, 0), including for reversed views.
template <typename T>
struct GridView {
    const std::byte* data;
    std::array<std::ptrdiff_t, 2> shape;
    std::array<std::ptrdiff_t, 2> byte_strides;
    bool swap_bytes = false;

    T operator()(std::ptrdiff_t row, std::ptrdiff_t col) const noexcept {
        std::array<std::byte, sizeof(T)> bytes;
        const auto offset = row * byte_strides[0] + col * byte_strides[1];
        std::memcpy(bytes.data(), data + offset, sizeof(T));  // May be unaligned.
        if (swap_bytes) {
            std::reverse(bytes.begin(), bytes.end());
        }
        return std::bit_cast<T>(bytes);
    }
};

}  // namespace lunar_surface_mapping

#endif  // LUNAR_SURFACE_MAPPING_GRID_VIEW_HPP
