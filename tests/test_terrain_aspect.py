"""Tests for the C++23 terrain_aspect module, circular validation, and Site04."""

import json
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from lunar_surface_mapping import TerrainAspect, TerrainGradient, terrain_aspect, terrain_gradient
from lunar_surface_mapping.raster import RasterDEM, load_dem


def _circular_diff_deg(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    """Smallest angular separation in degrees in [0, 180] across the 0/360 wrap."""
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def _numpy_aspect_reference(
    dz_dx: np.ndarray, dz_dy: np.ndarray, valid_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy double-precision reference for projected downhill aspect in [0, 360)."""
    gx = dz_dx.astype(np.float64, copy=False)
    gy = dz_dy.astype(np.float64, copy=False)
    flat = (gx == 0.0) & (gy == 0.0)
    effective_valid = valid_mask & np.isfinite(gx) & np.isfinite(gy) & ~flat
    out_aspect = np.full(dz_dx.shape, np.nan, dtype=np.float64)
    if effective_valid.any():
        with np.errstate(invalid="ignore"):
            angles = np.degrees(np.arctan2(-gx[effective_valid], -gy[effective_valid]))
        angles = np.where(angles < 0.0, angles + 360.0, angles)
        angles = np.where((angles >= 360.0) | (angles == 0.0), 0.0, angles)
        out_aspect[effective_valid] = angles
    return out_aspect, effective_valid


def _assert_aspect_matches(
    result: TerrainAspect,
    ref_aspect: np.ndarray,
    ref_valid: np.ndarray,
    *,
    tol_deg: float = 1e-12,
) -> None:
    assert isinstance(result, TerrainAspect)
    assert result.aspect.dtype == np.float64
    assert result.valid_mask.dtype == np.bool_
    assert result.aspect.shape == ref_valid.shape
    assert result.valid_mask.shape == ref_valid.shape
    np.testing.assert_array_equal(result.valid_mask, ref_valid)
    np.testing.assert_array_equal(np.isnan(result.aspect), ~ref_valid)
    if ref_valid.any():
        valid_values = result.aspect[ref_valid]
        assert np.all(np.isfinite(valid_values))
        assert np.all((valid_values >= 0.0) & (valid_values < 360.0))
        # Ensure negative zero never occurs.
        assert not np.any((valid_values == 0.0) & np.signbit(valid_values))
        diffs = _circular_diff_deg(valid_values, ref_aspect[ref_valid])
        assert float(np.max(diffs)) <= tol_deg


def test_flat_terrain_undefined_aspect() -> None:
    gx = np.zeros((4, 5), dtype=np.float64)
    gy = np.zeros((4, 5), dtype=np.float64)
    mask = np.ones((4, 5), dtype=bool)
    res = terrain_aspect(gx, gy, mask)
    assert not res.valid_mask.any()
    assert np.all(np.isnan(res.aspect))

    # Constant surface through terrain_gradient -> terrain_aspect yields all-False, all-NaN.
    flat_elev = np.full((5, 7), -1500.25, dtype=np.float32)
    grad = terrain_gradient(flat_elev, np.ones((5, 7), dtype=bool), dx=5.0, dy=5.0)
    res_grad = terrain_aspect(grad)
    assert not res_grad.valid_mask.any()
    assert np.all(np.isnan(res_grad.aspect))


@pytest.mark.parametrize(
    ("gx", "gy", "expected_deg"),
    [
        # Four cardinal downhill directions: 0=+Y, 90=+X, 180=-Y, 270=-X
        (0.0, -1.0, 0.0),
        (-1.0, 0.0, 90.0),
        (0.0, 1.0, 180.0),
        (1.0, 0.0, 270.0),
        # Four intermediate downhill directions: 45, 135, 225, 315
        (-1.0, -1.0, 45.0),
        (-1.0, 1.0, 135.0),
        (1.0, 1.0, 225.0),
        (1.0, -1.0, 315.0),
    ],
)
def test_cardinal_and_intermediate_directions(gx: float, gy: float, expected_deg: float) -> None:
    res = terrain_aspect(
        np.array([[gx]], dtype=np.float64),
        np.array([[gy]], dtype=np.float64),
        np.array([[True]], dtype=bool),
    )
    assert res.valid_mask[0, 0]
    assert _circular_diff_deg(float(res.aspect[0, 0]), expected_deg) <= 1e-13


def test_analytical_inclined_surfaces_and_quadrants() -> None:
    rows, cols = 6, 8
    dx, dy = 4.0, 10.0
    transform = from_origin(100.0, 500.0, dx, dy)
    x = transform.c + (np.arange(cols) + 0.5) * transform.a
    y = transform.f + (np.arange(rows) + 0.5) * transform.e
    xg, yg = np.meshgrid(x, y)

    for slope_x, slope_y in [(0.3, -0.4), (-0.4, -0.3), (-0.5, 0.5), (0.6, 0.8), (0.0, 0.5)]:
        plane = slope_x * xg + slope_y * yg + 100.0
        dem = RasterDEM(
            elevation=plane,
            valid_mask=np.ones((rows, cols), dtype=bool),
            width=cols,
            height=rows,
            transform=transform,
            crs=CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m"),
            bounds=(100.0, 440.0, 132.0, 500.0),
            pixel_size=(dx, dy),
            nodata=None,
            unit=None,
            scale=1.0,
            offset=0.0,
            description=None,
            dataset_tags={},
            band_tags={},
            block_shape=(rows, cols),
            compression=None,
            mask_flags=("all_valid",),
            color_interpretation="gray",
            overviews=[],
        )
        grad = terrain_gradient(dem)
        res = terrain_aspect(grad)
        expected = math.degrees(math.atan2(-slope_x, -slope_y)) % 360.0
        assert res.valid_mask[1:-1, 1:-1].all()
        diffs = _circular_diff_deg(res.aspect[res.valid_mask], expected)
        assert float(np.max(diffs)) <= 1e-11


def test_signed_zero_and_boundary_normalization() -> None:
    # All signed zero combinations of (0, 0) are flat and invalid.
    flat_x = np.array([[0.0, -0.0], [0.0, -0.0]], dtype=np.float64)
    flat_y = np.array([[0.0, 0.0], [-0.0, -0.0]], dtype=np.float64)
    res_flat = terrain_aspect(flat_x, flat_y, np.ones((2, 2), dtype=bool))
    assert not res_flat.valid_mask.any()
    assert np.all(np.isnan(res_flat.aspect))

    # Signed zero on one axis must never yield -0.0 or 360.0, and must match cardinal directions.
    gx = np.array([[0.0, -0.0, 0.0, -0.0, -1.0, -1.0, 1.0, 1.0]], dtype=np.float64)
    gy = np.array([[-1.0, -1.0, 1.0, 1.0, 0.0, -0.0, 0.0, -0.0]], dtype=np.float64)
    res_card = terrain_aspect(gx, gy, np.ones((1, 8), dtype=bool))
    expected = np.array([[0.0, 0.0, 180.0, 180.0, 90.0, 90.0, 270.0, 270.0]])
    assert res_card.valid_mask.all()
    assert not np.any(np.signbit(res_card.aspect))
    np.testing.assert_array_equal(res_card.aspect, expected)

    # Near 0 / 360 wrap: tiny positive gx -> angle just below 360, or wrapped to 0.0 if rounding hits 360.0.
    near_x = np.array([[1e-20, 1e-12, -1e-12, -1e-20]], dtype=np.float64)
    near_y = np.array([[-1.0, -1.0, -1.0, -1.0]], dtype=np.float64)
    res_near = terrain_aspect(near_x, near_y, np.ones((1, 4), dtype=bool))
    assert res_near.valid_mask.all()
    assert np.all((res_near.aspect >= 0.0) & (res_near.aspect < 360.0))
    assert res_near.aspect[0, 0] == 0.0  # Would round to 360.0 without normalization guard.
    assert 359.999999999 < res_near.aspect[0, 1] < 360.0
    assert 0.0 < res_near.aspect[0, 2] < 1e-9
    assert float(np.max(_circular_diff_deg(res_near.aspect, 0.0))) < 1e-9


def test_extremely_small_and_large_finite_gradients() -> None:
    gx = np.array([[1e-308, 1e-320, 1e308, -1e308]], dtype=np.float64)
    gy = np.array([[1e-308, 0.0, 1e308, 1e308]], dtype=np.float64)
    res = terrain_aspect(gx, gy, np.ones((1, 4), dtype=bool))
    assert res.valid_mask.all()
    expected = np.array([[225.0, 270.0, 225.0, 135.0]])
    assert float(np.max(_circular_diff_deg(res.aspect, expected))) <= 1e-13


@pytest.mark.parametrize("shape", [(1, 7), (7, 1), (3, 7), (9, 4)])
@pytest.mark.parametrize("dtypes", [(np.float32, np.float32), (np.float64, np.float64), (np.float32, np.float64)])
def test_rectangular_and_float_dtypes(
    shape: tuple[int, int], dtypes: tuple[type[np.floating], type[np.floating]]
) -> None:
    rng = np.random.default_rng(202610)
    gx = rng.normal(0.0, 1.0, size=shape).astype(dtypes[0])
    gy = rng.normal(0.0, 1.0, size=shape).astype(dtypes[1])
    mask = rng.random(shape) > 0.15
    res = terrain_aspect(gx, gy, mask)
    ref_aspect, ref_valid = _numpy_aspect_reference(gx, gy, mask)
    _assert_aspect_matches(res, ref_aspect, ref_valid)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_non_contiguous_and_non_native_views(dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(1010)
    base_x = rng.normal(0.0, 1.0, size=(9, 11)).astype(dtype)
    base_y = rng.normal(0.0, 1.0, size=(9, 11)).astype(dtype)
    base_mask = rng.random((9, 11)) > 0.2

    views = [
        (base_x[::2, ::3], base_y[::2, ::3], base_mask[::2, ::3]),
        (base_x.T, base_y.T, base_mask.T),
        (np.asfortranarray(base_x), np.asfortranarray(base_y), np.asfortranarray(base_mask)),
        (base_x[::-1, ::-1], base_y[::-1, ::-1], base_mask[::-1, ::-1]),
        (
            np.broadcast_to(np.array([[0.25]], dtype=dtype), (4, 5)),
            np.broadcast_to(np.array([[-0.25]], dtype=dtype), (4, 5)),
            np.broadcast_to(np.array([[True]], dtype=bool), (4, 5)),
        ),
        (
            base_x.astype(np.dtype(dtype).newbyteorder(">")),
            base_y.astype(np.dtype(dtype).newbyteorder(">")),
            base_mask,
        ),
    ]

    itemsize = np.dtype(dtype).itemsize
    raw_x = np.zeros(1 + 4 * 5 * itemsize, dtype=np.uint8)
    raw_y = np.zeros(1 + 4 * 5 * itemsize, dtype=np.uint8)
    unaligned_x = np.ndarray((4, 5), dtype=dtype, buffer=raw_x, offset=1)
    unaligned_y = np.ndarray((4, 5), dtype=dtype, buffer=raw_y, offset=1)
    unaligned_x[:] = base_x[:4, :5]
    unaligned_y[:] = base_y[:4, :5]
    views.append((unaligned_x, unaligned_y, base_mask[:4, :5]))

    for vx, vy, vm in views:
        res = terrain_aspect(vx, vy, vm)
        ref_aspect, ref_valid = _numpy_aspect_reference(vx, vy, vm)
        _assert_aspect_matches(res, ref_aspect, ref_valid)


def test_invalid_and_nonfinite_cells() -> None:
    gx = np.array(
        [
            [0.5, np.nan, np.inf, -np.inf],
            [0.0, 0.0, -1.0, 1e308],
        ],
        dtype=np.float64,
    )
    gy = np.array(
        [
            [0.5, 0.0, 0.0, 0.0],
            [np.nan, 0.0, -1.0, -np.inf],
        ],
        dtype=np.float64,
    )
    mask = np.array(
        [
            [False, True, True, True],
            [True, True, True, False],
        ],
        dtype=bool,
    )
    res = terrain_aspect(gx, gy, mask)
    expected_valid = np.array([[False, False, False, False], [False, False, True, False]], dtype=bool)
    np.testing.assert_array_equal(res.valid_mask, expected_valid)
    assert np.all(np.isnan(res.aspect[~expected_valid]))
    assert _circular_diff_deg(float(res.aspect[1, 2]), 45.0) <= 1e-13


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_arrays_and_mismatched_dimensions(shape: tuple[int, int], dtype: type[np.floating]) -> None:
    gx = np.empty(shape, dtype=dtype)
    gy = np.empty(shape, dtype=dtype)
    mask = np.empty(shape, dtype=bool)
    res = terrain_aspect(gx, gy, mask)
    assert res.aspect.shape == shape and res.aspect.dtype == np.float64
    assert res.valid_mask.shape == shape and res.valid_mask.dtype == np.bool_


def test_invalid_inputs_and_dimensions() -> None:
    gx = np.zeros((3, 4), dtype=np.float64)
    gy = np.zeros((3, 4), dtype=np.float64)
    mask = np.ones((3, 4), dtype=bool)

    with pytest.raises(ValueError, match="same shape"):
        terrain_aspect(gx, np.zeros((4, 3), dtype=np.float64), mask)
    with pytest.raises(ValueError, match="same shape"):
        terrain_aspect(gx, gy, np.ones((3, 5), dtype=bool))

    for bad_x, bad_y, bad_m in [
        (np.array(1.0), np.array(1.0), np.array(True)),
        (np.zeros((4,)), np.zeros((4,)), np.ones((4,), dtype=bool)),
        (np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), np.ones((1, 2, 2), dtype=bool)),
    ]:
        with pytest.raises(ValueError, match="two-dimensional"):
            terrain_aspect(bad_x, bad_y, bad_m)

    for bad_dtype in [np.int16, np.int32, np.float16, np.complex64, np.bool_]:
        with pytest.raises(TypeError, match="float32 or float64"):
            terrain_aspect(np.zeros((3, 4), dtype=bad_dtype), gy, mask)

    with pytest.raises(TypeError, match="boolean dtype"):
        terrain_aspect(gx, gy, np.ones((3, 4), dtype=np.uint8))

    with pytest.raises(TypeError):
        terrain_aspect([[0.0, 0.0]], [[0.0, 0.0]], [[True, True]])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        terrain_aspect(gx, gy)  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        terrain_aspect(TerrainGradient(gx, gy, mask), gy)  # type: ignore[call-overload]


def test_input_preservation_and_no_unnecessary_copies() -> None:
    gx = np.linspace(-2.0, 2.0, 2000 * 2000, dtype=np.float32).reshape(2000, 2000)
    gy = np.linspace(2.0, -2.0, 2000 * 2000, dtype=np.float32).reshape(2000, 2000)
    mask = np.ones((2000, 2000), dtype=bool)
    mask[::10, ::10] = False
    gx.flags.writeable = False
    gy.flags.writeable = False
    mask.flags.writeable = False
    gx_snapshot = gx.copy()
    gy_snapshot = gy.copy()
    mask_snapshot = mask.copy()

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        res = terrain_aspect(gx, gy, mask)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert gx.dtype == np.float32 and gy.dtype == np.float32
    np.testing.assert_array_equal(gx, gx_snapshot)
    np.testing.assert_array_equal(gy, gy_snapshot)
    np.testing.assert_array_equal(mask, mask_snapshot)
    assert peak_bytes < 40_000_000
    assert res.valid_mask.sum() <= 2000 * 2000 - 200 * 200


def test_gradient_interface_integration() -> None:
    rows, cols = 6, 7
    transform = from_origin(0.0, 60.0, 5.0, 5.0)
    x = transform.c + (np.arange(cols) + 0.5) * transform.a
    y = transform.f + (np.arange(rows) + 0.5) * transform.e
    xg, yg = np.meshgrid(x, y)
    elev = (0.25 * xg**2 + 0.1 * yg).astype(np.float64)
    in_mask = np.ones((rows, cols), dtype=bool)
    in_mask[2, 3] = False

    grad = terrain_gradient(elev, in_mask, dx=5.0, dy=5.0)
    asp_nt = terrain_aspect(grad)
    asp_args = terrain_aspect(grad.dz_dx, grad.dz_dy, grad.valid_mask)
    asp_unpacked = terrain_aspect(*grad)

    np.testing.assert_array_equal(asp_nt.valid_mask, asp_args.valid_mask)
    np.testing.assert_array_equal(asp_nt.valid_mask, asp_unpacked.valid_mask)
    np.testing.assert_array_equal(asp_nt.aspect[asp_nt.valid_mask], asp_args.aspect[asp_nt.valid_mask])
    np.testing.assert_array_equal(asp_nt.aspect[asp_nt.valid_mask], asp_unpacked.aspect[asp_nt.valid_mask])


def test_site04_terrain_aspect_if_acquired() -> None:
    root = Path(__file__).resolve().parents[1]
    record_path = root / "research/documentation/lola_site04_inspection.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    path = root / record["file"]
    if not path.exists():
        pytest.skip("Site04 GeoTIFF has not been acquired")

    dem = load_dem(path)
    grad = terrain_gradient(dem)
    res = terrain_aspect(grad)

    assert res.aspect.shape == (3200, 3200) and res.aspect.dtype == np.float64
    assert res.valid_mask.shape == (3200, 3200) and res.valid_mask.dtype == np.bool_

    ref_aspect, ref_valid = _numpy_aspect_reference(grad.dz_dx, grad.dz_dy, grad.valid_mask)
    _assert_aspect_matches(res, ref_aspect, ref_valid, tol_deg=1e-12)
