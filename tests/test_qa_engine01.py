"""Independent QA regression, adversarial, fuzz, boundary, and concurrency tests."""

from __future__ import annotations

import concurrent.futures
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin

import lunar_surface_mapping as lsm
from lunar_surface_mapping import visualization as viz
from lunar_surface_mapping.raster import RasterDEM, load_dem

_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_POLAR_CRS = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")


def _make_dem(
    elevation: np.ndarray,
    valid_mask: np.ndarray,
    *,
    dx: float = 5.0,
    dy: float = 5.0,
) -> RasterDEM:
    rows, cols = elevation.shape
    return RasterDEM(
        elevation=elevation,
        valid_mask=valid_mask,
        width=cols,
        height=rows,
        transform=from_origin(-100.0, 200.0, dx, dy),
        crs=_POLAR_CRS,
        bounds=(-100.0, 200.0 - rows * dy, -100.0 + cols * dx, 200.0),
        pixel_size=(dx, dy),
        nodata=None,
        unit=None,
        scale=1.0,
        offset=0.0,
        description=None,
        dataset_tags={"": {"AREA_OR_POINT": "Area"}},
        band_tags={"": {}},
        block_shape=(rows, cols),
        compression=None,
        mask_flags=("all_valid",),
        color_interpretation="gray",
        overviews=[],
    )


def test_qa_def01_inf_sanitized_in_display_and_geotiff(tmp_path: Path) -> None:
    """DEF-01: +/-Inf masked cells must normalize to NaN in step=1 displays and GeoTIFFs."""
    arr = np.full((8, 8), 12.0, dtype=np.float32)
    arr[2, 3] = np.inf
    arr[5, 4] = -np.inf
    tif_path = tmp_path / "inf_pixels.tif"
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=1,
        dtype="float32",
        crs=_POLAR_CRS,
        transform=from_origin(-100.0, 200.0, 5.0, 5.0),
        nodata=np.nan,
    ) as dst:
        dst.write(arr, 1)

    dem = load_dem(tif_path)
    display, _, step = viz._display_view_and_extent_km(dem.elevation, dem.valid_mask, dem)
    assert step == 1
    assert not np.isinf(display).any()
    assert np.isnan(display[2, 3]) and np.isnan(display[5, 4])

    vals_f64 = arr.astype(np.float64)
    out_tif = tmp_path / "sanitized_inf.tif"
    viz.export_geotiff(
        vals_f64,
        dem.valid_mask,
        dem,
        out_tif,
        unit="metre",
        description="Inf sanitization check",
    )
    info = viz.verify_geotiff(
        out_tif,
        vals_f64,
        dem.valid_mask,
        dem,
        expected_unit="metre",
        expected_description="Inf sanitization check",
    )
    assert info["verified_exact"] is True


def test_qa_def02_circular_aspect_cancellation_is_undefined(tmp_path: Path) -> None:
    """DEF-02: Opposing aspect cancellation produces NaN/None instead of noise bearings."""
    asp = np.array(
        [
            [0.0, 180.0, 45.0, 45.0],
            [180.0, 0.0, 45.0, 45.0],
            [90.0, 270.0, 359.0, 1.0],
            [270.0, 90.0, 359.0, 1.0],
        ],
        dtype=np.float64,
    )
    mask = np.ones((4, 4), dtype=bool)
    dem = _make_dem(np.zeros((4, 4), dtype=np.float64), mask)

    disp_div, _, _ = viz._display_view_and_extent_km(
        asp, mask, dem, max_plot_dim=2, is_cyclic_aspect=True
    )
    assert np.isnan(disp_div[0, 0]) and np.isnan(disp_div[1, 0])
    assert disp_div[0, 1] == pytest.approx(45.0)
    assert disp_div[1, 1] == pytest.approx(0.0, abs=1e-12)

    # Non-divisible reduceat path (5 x 4 -> max_plot_dim=2) also rejects cancelling blocks.
    asp_odd = np.vstack([asp, np.array([[0.0, 180.0, 45.0, 45.0]])])
    mask_odd = np.ones((5, 4), dtype=bool)
    dem_odd = _make_dem(np.zeros((5, 4), dtype=np.float64), mask_odd)
    disp_odd, _, _ = viz._display_view_and_extent_km(
        asp_odd, mask_odd, dem_odd, max_plot_dim=2, is_cyclic_aspect=True
    )
    assert np.isnan(disp_odd[0, 0]) and np.isnan(disp_odd[1, 0])
    assert disp_odd[0, 1] == pytest.approx(45.0)

    # Balanced [0, 90, 180, 270] global distribution has undefined circular mean (None).
    sym = np.array([[0.0, 90.0], [180.0, 270.0]], dtype=np.float64)
    g_zero = lsm.terrain_gradient(
        np.zeros((2, 2), dtype=np.float64), np.ones((2, 2), dtype=bool), 5.0, 5.0
    )
    summary = viz._compute_aspect_summary(sym, np.ones((2, 2), dtype=bool), g_zero)
    assert summary["circular_mean_deg"] is None
    assert summary["mean_resultant_length"] < 1e-12

    rose = viz.render_circular_aspect_plot(
        sym, np.ones((2, 2), dtype=bool), summary, tmp_path / "sym_rose.png", title="Balanced"
    )
    assert rose.read_bytes().startswith(_PNG_SIG)


def test_qa_def03_numpy_bool_rejected_as_spacing() -> None:
    """DEF-03: np.bool_ must be rejected alongside Python bool for dx/dy."""
    z = np.zeros((5, 5), dtype=np.float64)
    m = np.ones((5, 5), dtype=bool)
    for bad_dx, bad_dy in [(np.bool_(True), 1.0), (1.0, np.bool_(False))]:
        with pytest.raises(TypeError, match="not bool"):
            lsm.terrain_gradient(z, m, bad_dx, bad_dy)
        with pytest.raises(TypeError, match="not bool"):
            lsm.surface_roughness(z, m, bad_dx, bad_dy)


def test_qa_def04_def05_shallow_path_and_max_plot_dim(tmp_path: Path) -> None:
    """DEF-04 & DEF-05: Shallow DEM path fallback avoids IndexError and max_plot_dim < 1 raises."""
    dem = _make_dem(np.zeros((6, 6), dtype=np.float64), np.ones((6, 6), dtype=bool))
    with pytest.raises(ValueError, match="max_plot_dim"):
        viz._display_view_and_extent_km(dem.elevation, dem.valid_mask, dem, max_plot_dim=0)

    shallow_dir = tmp_path / "d1"
    shallow_dir.mkdir()
    shallow_tif = shallow_dir / "mini.tif"
    rows, cols = 6, 6
    x = -100.0 + (np.arange(cols) + 0.5) * 5.0
    y = 200.0 - (np.arange(rows) + 0.5) * 5.0
    xg, yg = np.meshgrid(x, y)
    elev = (0.2 * xg - 0.1 * yg).astype(np.float32)
    with rasterio.open(
        shallow_tif,
        "w",
        driver="GTiff",
        width=cols,
        height=rows,
        count=1,
        dtype="float32",
        crs=_POLAR_CRS,
        transform=from_origin(-100.0, 200.0, 5.0, 5.0),
        nodata=np.nan,
    ) as dst:
        dst.write(elev, 1)

    products = viz.generate_terrain_outputs(shallow_tif, prefix="qa")
    assert products.report_path.exists()
    assert len(products.geotiff_paths) == 5

    fake_shallow = Path("C:/root_only_check.tif").resolve()
    assert len(fake_shallow.parents) < 3
    resolved = viz._default_base_dir(fake_shallow)
    assert resolved == fake_shallow.parent


def test_qa_adversarial_endianness_broadcast_readonly_and_fuzz() -> None:
    """Randomized adversarial arrays: big-endian, negative/transposed/0-strides, read-only, non-finite."""
    rng = np.random.default_rng(20261128)
    for trial in range(25):
        r, c = int(rng.integers(1, 20)), int(rng.integers(1, 20))
        base_dt = np.float32 if trial % 2 == 0 else np.float64
        arr = rng.normal(0.0, 400.0, size=(r * 2 + 1, c * 2 + 1)).astype(base_dt)
        mask = rng.random((r * 2 + 1, c * 2 + 1)) > 0.2
        if arr.shape[0] >= 3 and arr.shape[1] >= 3:
            arr[0, 0] = np.nan
            arr[1, 1] = np.inf
            arr[2, 2] = -np.inf

        view_a = arr[1::2, 1::2]
        view_m = mask[1::2, 1::2]
        if trial % 3 == 0:
            view_a = view_a[::-1, ::-1]
            view_m = view_m[::-1, ::-1]
        elif trial % 3 == 1:
            view_a = view_a.T
            view_m = view_m.T
        if trial % 4 == 0:
            view_a = view_a.astype(">f4" if base_dt is np.float32 else ">f8")
        view_a.flags.writeable = False
        view_m.flags.writeable = False

        _ = lsm.elevation_statistics(view_a, view_m)
        gr = lsm.terrain_gradient(view_a, view_m, 4.0, 7.5)
        sl = lsm.terrain_slope(gr)
        ap = lsm.terrain_aspect(gr)
        rg = lsm.surface_roughness(view_a, view_m, 4.0, 7.5)
        assert np.array_equal(sl.valid_mask, gr.valid_mask)
        if sl.valid_mask.any():
            assert np.all((sl.slope[sl.valid_mask] >= 0.0) & (sl.slope[sl.valid_mask] <= 90.0))
        if ap.valid_mask.any():
            assert np.all((ap.aspect[ap.valid_mask] >= 0.0) & (ap.aspect[ap.valid_mask] < 360.0))
        if rg.valid_mask.any():
            assert np.all(rg.roughness[rg.valid_mask] >= 0.0)

    # 0-stride broadcast grids & 1x1 / 2x5 / 5x2 edge shapes.
    b_z = np.broadcast_to(np.array([[100.0]], dtype=np.float64), (7, 9))
    b_m = np.broadcast_to(np.array([[True]], dtype=bool), (7, 9))
    g_b = lsm.terrain_gradient(b_z, b_m, 5.0, 5.0)
    assert lsm.terrain_slope(g_b).slope[3, 3] == 0.0
    assert not lsm.terrain_aspect(g_b).valid_mask.any()
    assert lsm.surface_roughness(b_z, b_m, 5.0, 5.0).roughness[3, 3] == 0.0

    for shape in [(1, 1), (2, 2), (1, 6), (6, 1), (2, 6), (6, 2)]:
        ez = np.ones(shape, dtype=np.float64)
        em = np.ones(shape, dtype=bool)
        eg = lsm.terrain_gradient(ez, em, 5.0, 5.0)
        es = lsm.terrain_slope(eg)
        ea = lsm.terrain_aspect(eg)
        er = lsm.surface_roughness(ez, em, 5.0, 5.0)
        assert not eg.valid_mask.any()
        assert not es.valid_mask.any()
        assert not ea.valid_mask.any()
        assert not er.valid_mask.any()


def test_qa_def06_concurrent_compute_and_load_dem(tmp_path: Path) -> None:
    """DEF-06 & concurrency: ThreadPoolExecutor execution of GIL-released C++ kernels & load_dem."""
    rng = np.random.default_rng(99)
    arr = rng.normal(0.0, 150.0, size=(128, 128)).astype(np.float32)
    tif_path = tmp_path / "concurrent.tif"
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        width=128,
        height=128,
        count=1,
        dtype="float32",
        crs=_POLAR_CRS,
        transform=Affine(5.0, 0.0, -320.0, 0.0, -5.0, 320.0),
        nodata=np.nan,
    ) as dst:
        dst.write(arr, 1)

    ref_dem = load_dem(tif_path)
    ref_grad = lsm.terrain_gradient(ref_dem)
    ref_slope = lsm.terrain_slope(ref_grad)
    ref_aspect = lsm.terrain_aspect(ref_grad)
    ref_rough = lsm.surface_roughness(ref_dem)

    def _run_worker(_idx: int) -> bool:
        d = load_dem(tif_path)
        g = lsm.terrain_gradient(d)
        s = lsm.terrain_slope(g)
        a = lsm.terrain_aspect(g)
        r = lsm.surface_roughness(d)
        return (
            np.array_equal(s.slope[s.valid_mask], ref_slope.slope[ref_slope.valid_mask])
            and np.array_equal(a.aspect[a.valid_mask], ref_aspect.aspect[ref_aspect.valid_mask])
            and np.array_equal(r.roughness[r.valid_mask], ref_rough.roughness[ref_rough.valid_mask])
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_run_worker, range(12)))
    assert all(results)


def test_qa_subnormal_and_overflow_guards() -> None:
    """Verify subnormal stability and overflow exception boundaries in C++ kernels."""
    tiny = np.finfo(np.float64).tiny
    z_sub = np.full((3, 3), tiny, dtype=np.float64)
    z_sub[1, 1] = tiny * 3.0
    m = np.ones((3, 3), dtype=bool)
    rg_sub = lsm.surface_roughness(z_sub, m, 1.0, 1.0)
    assert rg_sub.valid_mask[1, 1]
    assert rg_sub.roughness[1, 1] == pytest.approx(math.sqrt(8.0) / 9.0 * (2.0 * tiny), rel=1e-12)

    dmax = np.finfo(np.float64).max
    z_huge = np.zeros((3, 3), dtype=np.float64)
    z_huge[1, 0] = -0.5 * dmax
    z_huge[1, 2] = 0.5 * dmax
    g_huge = lsm.terrain_gradient(z_huge, m, dmax, 1.0)
    assert g_huge.valid_mask[1, 1]
    assert g_huge.dz_dx[1, 1] == pytest.approx(0.5, rel=1e-12)
