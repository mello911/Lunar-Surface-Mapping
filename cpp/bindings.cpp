#include "lunar_surface_mapping/elevation_statistics.hpp"
#include "lunar_surface_mapping/numerics.hpp"
#include "lunar_surface_mapping/surface_roughness.hpp"
#include "lunar_surface_mapping/terrain_aspect.hpp"
#include "lunar_surface_mapping/terrain_gradient.hpp"
#include "lunar_surface_mapping/terrain_slope.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace py = pybind11;

namespace {

template <typename T>
lunar_surface_mapping::GridView<T> grid_view(const py::array& array) {
    return {
        static_cast<const std::byte*>(array.data()),
        {array.shape(0), array.shape(1)},
        {array.strides(0), array.strides(1)},
        !array.dtype().attr("isnative").cast<bool>(),
    };
}

bool is_supported_float_dtype(const py::array& array) {
    const int dtype = array.dtype().num();
    return dtype == py::dtype::of<float>().num() || dtype == py::dtype::of<double>().num();
}

void validate_grid_inputs(const py::array& elevation, const py::array& valid_mask) {
    if (elevation.ndim() != 2 || valid_mask.ndim() != 2) {
        throw py::value_error("elevation and valid_mask must both be two-dimensional");
    }
    if (valid_mask.dtype().num() != py::dtype::of<bool>().num()) {
        throw py::type_error("valid_mask must have boolean dtype");
    }
    if (!is_supported_float_dtype(elevation)) {
        throw py::type_error("elevation must have float32 or float64 dtype");
    }
}

template <typename T>
lunar_surface_mapping::ElevationStatistics compute_statistics(
    const py::array& elevation, const py::array& valid_mask) {
    const auto values = grid_view<T>(elevation);
    const auto mask = grid_view<std::uint8_t>(valid_mask);
    py::gil_scoped_release release;
    return lunar_surface_mapping::elevation_statistics(values, mask);
}

py::tuple elevation_statistics(const py::array& elevation, const py::array& valid_mask) {
    validate_grid_inputs(elevation, valid_mask);
    const int dtype = elevation.dtype().num();
    lunar_surface_mapping::ElevationStatistics stats;
    if (dtype == py::dtype::of<float>().num()) {
        stats = compute_statistics<float>(elevation, valid_mask);
    } else {
        stats = compute_statistics<double>(elevation, valid_mask);
    }
    return py::make_tuple(stats.valid_count, stats.minimum, stats.maximum, stats.mean,
                          stats.variance, stats.standard_deviation, stats.range);
}

template <typename T>
void compute_gradient(
    const py::array& elevation,
    const py::array& valid_mask,
    double dx,
    double dy,
    lunar_surface_mapping::TerrainGradientBuffers output) {
    const auto values = grid_view<T>(elevation);
    const auto mask = grid_view<std::uint8_t>(valid_mask);
    py::gil_scoped_release release;
    lunar_surface_mapping::terrain_gradient(values, mask, dx, dy, output);
}

py::tuple terrain_gradient(
    const py::array& elevation,
    const py::array& valid_mask,
    double dx,
    double dy) {
    validate_grid_inputs(elevation, valid_mask);
    if (elevation.shape(0) != valid_mask.shape(0) || elevation.shape(1) != valid_mask.shape(1)) {
        throw py::value_error("elevation and valid_mask must have the same shape");
    }
    if (!std::isfinite(dx) || dx <= 0.0 || !std::isfinite(dy) || dy <= 0.0) {
        throw py::value_error("pixel spacing dx and dy must be finite and strictly positive");
    }

    const py::ssize_t rows = elevation.shape(0);
    const py::ssize_t cols = elevation.shape(1);
    py::array_t<double> dz_dx({rows, cols});
    py::array_t<double> dz_dy({rows, cols});
    py::array_t<bool> out_valid({rows, cols});
    const lunar_surface_mapping::TerrainGradientBuffers output{
        static_cast<double*>(dz_dx.mutable_data()),
        static_cast<double*>(dz_dy.mutable_data()),
        static_cast<std::uint8_t*>(static_cast<void*>(out_valid.mutable_data())),
    };

    if (elevation.dtype().num() == py::dtype::of<float>().num()) {
        compute_gradient<float>(elevation, valid_mask, dx, dy, output);
    } else {
        compute_gradient<double>(elevation, valid_mask, dx, dy, output);
    }
    return py::make_tuple(std::move(dz_dx), std::move(dz_dy), std::move(out_valid));
}

template <typename T>
void compute_roughness(
    const py::array& elevation,
    const py::array& valid_mask,
    double dx,
    double dy,
    lunar_surface_mapping::SurfaceRoughnessBuffers output) {
    const auto values = grid_view<T>(elevation);
    const auto mask = grid_view<std::uint8_t>(valid_mask);
    py::gil_scoped_release release;
    lunar_surface_mapping::surface_roughness(values, mask, dx, dy, output);
}

py::tuple surface_roughness(
    const py::array& elevation,
    const py::array& valid_mask,
    double dx,
    double dy) {
    validate_grid_inputs(elevation, valid_mask);
    if (elevation.shape(0) != valid_mask.shape(0) || elevation.shape(1) != valid_mask.shape(1)) {
        throw py::value_error("elevation and valid_mask must have the same shape");
    }
    if (!std::isfinite(dx) || dx <= 0.0 || !std::isfinite(dy) || dy <= 0.0) {
        throw py::value_error("pixel spacing dx and dy must be finite and strictly positive");
    }

    const py::ssize_t rows = elevation.shape(0);
    const py::ssize_t cols = elevation.shape(1);
    py::array_t<double> roughness({rows, cols});
    py::array_t<bool> out_valid({rows, cols});
    const lunar_surface_mapping::SurfaceRoughnessBuffers output{
        static_cast<double*>(roughness.mutable_data()),
        static_cast<std::uint8_t*>(static_cast<void*>(out_valid.mutable_data())),
    };

    if (elevation.dtype().num() == py::dtype::of<float>().num()) {
        compute_roughness<float>(elevation, valid_mask, dx, dy, output);
    } else {
        compute_roughness<double>(elevation, valid_mask, dx, dy, output);
    }
    return py::make_tuple(std::move(roughness), std::move(out_valid));
}

template <typename Kernel>
py::tuple run_gradient_derived(
    const py::array& dz_dx,
    const py::array& dz_dy,
    const py::array& valid_mask,
    Kernel&& kernel) {
    if (dz_dx.ndim() != 2 || dz_dy.ndim() != 2 || valid_mask.ndim() != 2) {
        throw py::value_error("dz_dx, dz_dy, and valid_mask must all be two-dimensional");
    }
    if (valid_mask.dtype().num() != py::dtype::of<bool>().num()) {
        throw py::type_error("valid_mask must have boolean dtype");
    }
    if (!is_supported_float_dtype(dz_dx) || !is_supported_float_dtype(dz_dy)) {
        throw py::type_error("dz_dx and dz_dy must have float32 or float64 dtype");
    }
    const py::ssize_t rows = dz_dx.shape(0);
    const py::ssize_t cols = dz_dx.shape(1);
    if (dz_dy.shape(0) != rows || dz_dy.shape(1) != cols ||
        valid_mask.shape(0) != rows || valid_mask.shape(1) != cols) {
        throw py::value_error("dz_dx, dz_dy, and valid_mask must have the same shape");
    }

    py::array_t<double> out_values({rows, cols});
    py::array_t<bool> out_valid({rows, cols});
    auto* values_ptr = static_cast<double*>(out_values.mutable_data());
    auto* valid_ptr = static_cast<std::uint8_t*>(static_cast<void*>(out_valid.mutable_data()));

    const bool x_is_f32 = dz_dx.dtype().num() == py::dtype::of<float>().num();
    const bool y_is_f32 = dz_dy.dtype().num() == py::dtype::of<float>().num();
    auto dispatch = [&]<typename Tx, typename Ty>() {
        const auto gx = grid_view<Tx>(dz_dx);
        const auto gy = grid_view<Ty>(dz_dy);
        const auto mask = grid_view<std::uint8_t>(valid_mask);
        py::gil_scoped_release release;
        kernel(gx, gy, mask, values_ptr, valid_ptr);
    };
    if (x_is_f32 && y_is_f32) {
        dispatch.template operator()<float, float>();
    } else if (x_is_f32) {
        dispatch.template operator()<float, double>();
    } else if (y_is_f32) {
        dispatch.template operator()<double, float>();
    } else {
        dispatch.template operator()<double, double>();
    }
    return py::make_tuple(std::move(out_values), std::move(out_valid));
}

py::tuple terrain_slope(
    const py::array& dz_dx,
    const py::array& dz_dy,
    const py::array& valid_mask) {
    return run_gradient_derived(
        dz_dx, dz_dy, valid_mask,
        [](auto gx, auto gy, auto mask, double* values_ptr, std::uint8_t* valid_ptr) {
            lunar_surface_mapping::terrain_slope(gx, gy, mask, {values_ptr, valid_ptr});
        });
}

py::tuple terrain_aspect(
    const py::array& dz_dx,
    const py::array& dz_dy,
    const py::array& valid_mask) {
    return run_gradient_derived(
        dz_dx, dz_dy, valid_mask,
        [](auto gx, auto gy, auto mask, double* values_ptr, std::uint8_t* valid_ptr) {
            lunar_surface_mapping::terrain_aspect(gx, gy, mask, {values_ptr, valid_ptr});
        });
}

}  // namespace

PYBIND11_MODULE(_lunar_surface_mapping, module) {
    module.doc() = "C++ numerical functions for Lunar Surface Mapping";
    module.def("elevation_statistics", &elevation_statistics,
               py::arg("elevation").noconvert(), py::arg("valid_mask").noconvert(),
               "Compute population statistics over mask-valid, finite elevation cells.");
    module.def("terrain_gradient", &terrain_gradient,
               py::arg("elevation").noconvert(), py::arg("valid_mask").noconvert(),
               py::arg("dx"), py::arg("dy"),
               "Compute central-difference gradients (dz/dx, dz/dy, valid_mask) in projected coordinates.");
    module.def("terrain_slope", &terrain_slope,
               py::arg("dz_dx").noconvert(), py::arg("dz_dy").noconvert(),
               py::arg("valid_mask").noconvert(),
               "Compute slope in degrees [0, 90] from projected terrain gradients.");
    module.def("terrain_aspect", &terrain_aspect,
               py::arg("dz_dx").noconvert(), py::arg("dz_dy").noconvert(),
               py::arg("valid_mask").noconvert(),
               "Compute projected downhill aspect in degrees [0, 360) from terrain gradients.");
    module.def("surface_roughness", &surface_roughness,
               py::arg("elevation").noconvert(), py::arg("valid_mask").noconvert(),
               py::arg("dx"), py::arg("dy"),
               "Compute 3x3 detrended RMS surface roughness (metres) and validity mask.");

    module.def(
        "sum_array",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> values) {
            const py::buffer_info buffer = values.request();
            const auto* data = static_cast<const double*>(buffer.ptr);
            return lunar_surface_mapping::sum_array(
                data, static_cast<std::size_t>(buffer.size));
        },
        py::arg("values"),
        "Return the sum of all numeric elements in a NumPy-compatible array."
    );
}
