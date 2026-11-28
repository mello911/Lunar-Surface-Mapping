"""Tests for the C++23 elevation_statistics binding and Site04 verification."""

import json
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from lunar_surface_mapping import ElevationStatistics, elevation_statistics
from lunar_surface_mapping.raster import load_dem


def _numpy_reference(elevation: np.ndarray, valid_mask: np.ndarray) -> tuple[int, float, float, float, float, float, float]:
    """Independent double-precision NumPy reference over mask-valid, finite cells."""
    effective_mask = valid_mask & np.isfinite(elevation)
    valid = elevation[effective_mask].astype(np.float64, copy=False)
    count = int(valid.size)
    if count == 0:
        return (0, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan)
    minimum = float(valid.min())
    maximum = float(valid.max())
    mean = float(valid.mean(dtype=np.float64))
    variance = float(valid.var(dtype=np.float64, ddof=0))
    stddev = float(valid.std(dtype=np.float64, ddof=0))
    return (count, minimum, maximum, mean, variance, stddev, maximum - minimum)


def _assert_matches_reference(stats: ElevationStatistics, ref: tuple[int, float, float, float, float, float, float], *, rel: float = 1e-12, abs_tol: float = 1e-12) -> None:
    assert isinstance(stats, ElevationStatistics)
    assert isinstance(stats.valid_count, int)
    assert stats.valid_count == ref[0]
    if ref[0] == 0:
        assert all(math.isnan(v) for v in stats[1:])
        return
    assert stats.minimum == ref[1]
    assert stats.maximum == ref[2]
    assert stats.range == pytest.approx(ref[6], rel=rel, abs=abs_tol)
    assert stats.mean == pytest.approx(ref[3], rel=rel, abs=abs_tol)
    assert stats.variance == pytest.approx(ref[4], rel=rel, abs=abs_tol)
    assert stats.standard_deviation == pytest.approx(ref[5], rel=rel, abs=abs_tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("value", [0.0, -1500.25, 12345.5])
def test_constant_surfaces(dtype: type[np.floating], value: float) -> None:
    elevation = np.full((5, 7), value, dtype=dtype)
    mask = np.ones((5, 7), dtype=bool)
    stats = elevation_statistics(elevation, mask)
    expected = float(dtype(value))
    assert stats.valid_count == 35
    assert stats.minimum == expected
    assert stats.maximum == expected
    assert stats.mean == expected
    assert stats.variance == 0.0
    assert stats.standard_deviation == 0.0
    assert stats.range == 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_negative_elevations(dtype: type[np.floating]) -> None:
    elevation = np.array(
        [
            [-2847.5, -2100.25, -1500.0, -900.75],
            [-640.5, -320.0, -125.125, -0.25],
            [-2500.0, -1750.5, -800.0, -42.5],
        ],
        dtype=dtype,
    )
    mask = np.ones(elevation.shape, dtype=bool)
    stats = elevation_statistics(elevation, mask)
    ref = _numpy_reference(elevation, mask)
    assert stats.minimum < stats.maximum < 0.0
    assert stats.mean < 0.0
    assert stats.range > 0.0
    _assert_matches_reference(stats, ref)


def test_known_statistical_results() -> None:
    arr1 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    stats1 = elevation_statistics(arr1, np.ones((2, 2), dtype=bool))
    assert stats1.valid_count == 4
    assert stats1.minimum == 1.0
    assert stats1.maximum == 4.0
    assert stats1.mean == 2.5
    assert stats1.variance == pytest.approx(1.25, rel=1e-15, abs=0.0)
    assert stats1.standard_deviation == pytest.approx(math.sqrt(1.25), rel=1e-15, abs=0.0)
    assert stats1.range == 3.0

    arr2 = np.array([[0.0, 10.0, 20.0], [30.0, 40.0, 50.0]], dtype=np.float32)
    stats2 = elevation_statistics(arr2, np.ones((2, 3), dtype=bool))
    assert stats2.valid_count == 6
    assert stats2.minimum == 0.0
    assert stats2.maximum == 50.0
    assert stats2.mean == 25.0
    assert stats2.variance == pytest.approx(1750.0 / 6.0, rel=1e-14, abs=0.0)
    assert stats2.standard_deviation == pytest.approx(math.sqrt(1750.0 / 6.0), rel=1e-14, abs=0.0)
    assert stats2.range == 50.0

    single = np.full((3, 4), 999.0, dtype=np.float64)
    single[2, 1] = -42.25
    single_mask = np.zeros((3, 4), dtype=bool)
    single_mask[2, 1] = True
    stats_single = elevation_statistics(single, single_mask)
    assert stats_single == ElevationStatistics(1, -42.25, -42.25, -42.25, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("shape", [(1, 7), (7, 1), (3, 5), (17, 23)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rectangular_arrays(shape: tuple[int, int], dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(202607)
    elevation = rng.normal(loc=-250.0, scale=600.0, size=shape).astype(dtype)
    mask = rng.random(shape) > 0.15
    if not mask.any():
        mask[0, 0] = True
    stats = elevation_statistics(elevation, mask)
    ref = _numpy_reference(elevation, mask)
    _assert_matches_reference(stats, ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_non_contiguous_and_non_native_views(dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(707)
    base = rng.normal(loc=100.0, scale=400.0, size=(9, 11)).astype(dtype)
    base_mask = rng.random((9, 11)) > 0.2

    views = [
        (base[::2, ::3], base_mask[::2, ::3]),
        (base.T, base_mask.T),
        (np.asfortranarray(base), np.asfortranarray(base_mask)),
        (base[::-1, ::-1], base_mask[::-1, ::-1]),
        (base[::-2, 1::2], base_mask[::-2, 1::2]),
        (
            np.broadcast_to(np.array([[12.5]], dtype=dtype), (4, 5)),
            np.broadcast_to(np.array([[True]], dtype=bool), (4, 5)),
        ),
        (base.astype(np.dtype(dtype).newbyteorder(">")), base_mask),
    ]

    # Unaligned buffer view (byte offset +1 inside a raw byte buffer).
    raw = np.zeros(1 + 3 * 4 * np.dtype(dtype).itemsize, dtype=np.uint8)
    unaligned = np.ndarray((3, 4), dtype=dtype, buffer=raw, offset=1)
    unaligned[:] = base[:3, :4]
    views.append((unaligned, base_mask[:3, :4]))

    # Read-only buffers must also work without copying.
    ro_elev = base.copy()
    ro_mask = base_mask.copy()
    ro_elev.flags.writeable = False
    ro_mask.flags.writeable = False
    views.append((ro_elev, ro_mask))

    for elev_view, mask_view in views:
        stats = elevation_statistics(elev_view, mask_view)
        ref = _numpy_reference(elev_view, mask_view)
        _assert_matches_reference(stats, ref)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_partially_invalid_and_nonfinite_exclusion(dtype: type[np.floating]) -> None:
    elevation = np.array(
        [
            [10.0, np.nan, np.inf, -np.inf],
            [1e20, -20.0, 30.0, np.nan],
            [-1e20, 40.0, np.inf, 0.0],
        ],
        dtype=dtype,
    )
    mask = np.array(
        [
            [True, True, True, True],
            [False, True, True, False],
            [False, True, False, True],
        ],
        dtype=bool,
    )
    stats = elevation_statistics(elevation, mask)
    # Valid finite cells: 10, -20, 30, 40, 0 -> count=5, min=-20, max=40, mean=12, var=456, range=60
    assert stats.valid_count == 5
    assert stats.minimum == -20.0
    assert stats.maximum == 40.0
    assert stats.mean == pytest.approx(12.0, rel=1e-14, abs=0.0)
    assert stats.variance == pytest.approx(456.0, rel=1e-14, abs=0.0)
    assert stats.standard_deviation == pytest.approx(math.sqrt(456.0), rel=1e-14, abs=0.0)
    assert stats.range == 60.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_entirely_invalid_arrays(dtype: type[np.floating]) -> None:
    all_masked = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
    assert elevation_statistics(all_masked, np.zeros((2, 2), dtype=bool))[0] == 0

    all_nonfinite = np.array([[np.nan, np.inf], [-np.inf, np.nan]], dtype=dtype)
    stats_nf = elevation_statistics(all_nonfinite, np.ones((2, 2), dtype=bool))
    _assert_matches_reference(stats_nf, _numpy_reference(all_nonfinite, np.ones((2, 2), dtype=bool)))

    mixed = np.array([[100.0, np.nan], [np.inf, -50.0]], dtype=dtype)
    mixed_mask = np.array([[False, True], [True, False]], dtype=bool)
    stats_mixed = elevation_statistics(mixed, mixed_mask)
    _assert_matches_reference(stats_mixed, _numpy_reference(mixed, mixed_mask))


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_arrays(shape: tuple[int, int], dtype: type[np.floating]) -> None:
    elevation = np.empty(shape, dtype=dtype)
    mask = np.empty(shape, dtype=bool)
    stats = elevation_statistics(elevation, mask)
    assert stats.valid_count == 0
    assert all(math.isnan(v) for v in stats[1:])


def test_numerically_challenging_inputs() -> None:
    # 1. Large baseline offset + small perturbations (naive E[X^2]-E[X]^2 loses precision).
    offset_small = 1e12 + np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float64)
    stats = elevation_statistics(offset_small, np.ones((1, 4), dtype=bool))
    assert stats.valid_count == 4
    assert stats.minimum == 1e12
    assert stats.maximum == 1e12 + 3.0
    assert stats.mean == 1e12 + 1.5
    assert stats.variance == pytest.approx(1.25, rel=1e-14, abs=0.0)
    assert stats.standard_deviation == pytest.approx(math.sqrt(1.25), rel=1e-14, abs=0.0)
    assert stats.range == 3.0

    # 2. 10,000-element offset grid against shifted exact reference over stored samples.
    delta_grid = np.linspace(0.0, 1.0, 10_000, dtype=np.float64).reshape(100, 100)
    shifted_grid = 1e9 + delta_grid
    actual_deltas = shifted_grid - 1e9
    stats_grid = elevation_statistics(shifted_grid, np.ones((100, 100), dtype=bool))
    ref_mean = 1e9 + float(actual_deltas.mean(dtype=np.float64))
    ref_var = float(actual_deltas.var(dtype=np.float64, ddof=0))
    assert stats_grid.mean == pytest.approx(ref_mean, rel=1e-14, abs=0.0)
    assert stats_grid.variance == pytest.approx(ref_var, rel=1e-13, abs=0.0)
    assert stats_grid.standard_deviation == pytest.approx(math.sqrt(ref_var), rel=1e-13, abs=0.0)

    # 3. Large float32 grid where float32 accumulation stalls, while double Welford stays exact.
    f32_grid = np.full((400, 250), 10000.0, dtype=np.float32)
    f32_grid[::2, :] += np.float32(0.25)
    f32_grid[1::2, :] -= np.float32(0.25)
    stats_f32 = elevation_statistics(f32_grid, np.ones(f32_grid.shape, dtype=bool))
    assert stats_f32.mean == pytest.approx(10000.0, rel=1e-14, abs=0.0)
    assert stats_f32.variance == pytest.approx(0.0625, rel=1e-13, abs=0.0)
    assert stats_f32.standard_deviation == pytest.approx(0.25, rel=1e-13, abs=0.0)

    # 4. Subnormal float64 values.
    subnormals = np.array([[1e-310, 2e-310, 3e-310]], dtype=np.float64)
    stats_sub = elevation_statistics(subnormals, np.ones((1, 3), dtype=bool))
    assert stats_sub.valid_count == 3
    assert stats_sub.mean == pytest.approx(2e-310, rel=1e-12, abs=0.0)
    assert stats_sub.range == pytest.approx(2e-310, rel=1e-12, abs=0.0)

    # 5. Float64 range / squared-deviation overflow raises OverflowError.
    with pytest.raises(OverflowError):
        elevation_statistics(np.array([[1e308, -1e308]], dtype=np.float64), np.ones((1, 2), dtype=bool))
    with pytest.raises(OverflowError):
        elevation_statistics(np.array([[1e200, -1e200]], dtype=np.float64), np.ones((1, 2), dtype=bool))


def test_invalid_inputs_and_mismatched_dimensions() -> None:
    valid_elev = np.zeros((2, 3), dtype=np.float64)
    valid_mask = np.ones((2, 3), dtype=bool)

    with pytest.raises(ValueError, match="same shape"):
        elevation_statistics(valid_elev, np.ones((3, 2), dtype=bool))
    with pytest.raises(ValueError, match="same shape"):
        elevation_statistics(np.empty((0, 3), dtype=np.float32), np.empty((0, 4), dtype=bool))

    for bad_elev, bad_mask in [
        (np.array(1.0, dtype=np.float64), np.array(True, dtype=bool)),
        (np.zeros((6,), dtype=np.float64), np.ones((6,), dtype=bool)),
        (np.zeros((1, 2, 3), dtype=np.float64), np.ones((1, 2, 3), dtype=bool)),
        (valid_elev, np.ones((6,), dtype=bool)),
    ]:
        with pytest.raises(ValueError, match="two-dimensional"):
            elevation_statistics(bad_elev, bad_mask)

    for dtype in [np.int16, np.int32, np.uint32, np.float16, np.complex64, np.bool_]:
        with pytest.raises(TypeError, match="float32 or float64"):
            elevation_statistics(np.zeros((2, 3), dtype=dtype), valid_mask)

    for mask_dtype in [np.uint8, np.int32, np.float32]:
        with pytest.raises(TypeError, match="boolean dtype"):
            elevation_statistics(valid_elev, np.ones((2, 3), dtype=mask_dtype))

    with pytest.raises(TypeError):
        elevation_statistics([[1.0, 2.0]], [[True, True]])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        elevation_statistics(valid_elev, None)  # type: ignore[arg-type]


def test_float32_avoids_full_float64_conversion() -> None:
    elevation = np.linspace(-100.0, 500.0, 2000 * 2000, dtype=np.float32).reshape(2000, 2000)
    mask = np.ones((2000, 2000), dtype=bool)
    mask[::10, ::10] = False

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        stats = elevation_statistics(elevation, mask)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert elevation.dtype == np.float32
    assert stats.valid_count == 2000 * 2000 - 200 * 200
    # A full float64 copy of 4,000,000 cells would allocate 32,000,000 bytes (30.52 MiB).
    assert peak_bytes < 1_000_000


def test_load_dem_integration(tmp_path: Path) -> None:
    values = np.array([[10.5, -9999.0, np.nan], [np.inf, -4.25, 22.75]], dtype=np.float32)
    path = tmp_path / "synthetic_dem.tif"
    with rasterio.open(
        path, "w", driver="GTiff", width=3, height=2, count=1,
        dtype="float32", nodata=-9999.0, transform=from_origin(0, 10, 5, 5),
    ) as dst:
        dst.write(values, 1)
        dst.write_mask(np.array([[255, 255, 255], [255, 255, 0]], dtype=np.uint8))

    dem = load_dem(path)
    stats = elevation_statistics(elevation=dem.elevation, valid_mask=dem.valid_mask)
    ref = _numpy_reference(dem.elevation, dem.valid_mask)
    assert stats.valid_count == 2  # 10.5 and -4.25
    _assert_matches_reference(stats, ref)


def test_site04_elevation_statistics_if_acquired() -> None:
    root = Path(__file__).resolve().parents[1]
    record_path = root / "research/documentation/lola_site04_inspection.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    path = root / record["file"]
    if not path.exists():
        pytest.skip("Site04 GeoTIFF has not been acquired")

    dem = load_dem(path)
    assert dem.elevation.dtype == np.float32

    stats = elevation_statistics(dem.elevation, dem.valid_mask)
    expected = record["elevation"]
    assert stats.valid_count == expected["valid_cells"] == 10_240_000
    assert stats.minimum == expected["minimum_m"]
    assert stats.maximum == expected["maximum_m"]
    assert stats.range == expected["maximum_m"] - expected["minimum_m"]
    assert stats.mean == pytest.approx(expected["mean_m"], rel=1e-13, abs=0.0)
    assert stats.standard_deviation == pytest.approx(expected["population_stddev_m"], rel=1e-13, abs=0.0)
    assert stats.variance == pytest.approx(expected["population_stddev_m"] ** 2, rel=1e-12, abs=0.0)

    # Also verify against an independent float64 NumPy reduction over valid finite cells.
    _assert_matches_reference(stats, _numpy_reference(dem.elevation, dem.valid_mask), rel=1e-12, abs_tol=0.0)
