"""Tests for scientific visualization, GeoTIFF export/verification, and reporting."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from lunar_surface_mapping import (
    elevation_statistics,
    surface_roughness,
    terrain_aspect,
    terrain_gradient,
    terrain_slope,
)
from lunar_surface_mapping.raster import load_dem
from lunar_surface_mapping.visualization import (
    SCIENTIFIC_LIMITATIONS,
    _compute_aspect_summary,
    _display_view_and_extent_km,
    _format_stats_summary,
    export_geotiff,
    generate_terrain_outputs,
    render_circular_aspect_plot,
    render_histogram_plot,
    verify_geotiff,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _write_projected_dem(
    path: Path, values: np.ndarray, *, dx: float = 5.0, dy: float = 5.0, nodata: float | None = -9999.0
) -> Path:
    crs = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")
    transform = from_origin(-100.0, 200.0, dx, dy)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype=values.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(values, 1)
    return path


def test_full_pipeline_synthetic_outputs_and_geotiff_roundtrip(tmp_path: Path) -> None:
    rows, cols = 24, 30
    dx, dy = 4.0, 6.0
    x = -100.0 + (np.arange(cols) + 0.5) * dx
    y = 200.0 - (np.arange(rows) + 0.5) * dy
    xg, yg = np.meshgrid(x, y)
    elev = (0.2 * xg - 0.15 * yg + 12.0 * np.sin(xg / 25.0) * np.cos(yg / 25.0)).astype(np.float32)
    elev[5, 7] = -9999.0  # Declared NoData cell

    tif_path = _write_projected_dem(tmp_path / "synthetic_site.tif", elev, dx=dx, dy=dy, nodata=-9999.0)
    out_root = tmp_path / "outputs"
    proc_dir = tmp_path / "processed"

    products = generate_terrain_outputs(
        tif_path,
        output_root=out_root,
        processed_dir=proc_dir,
        prefix="syn",
        dataset_label="Synthetic Polar DEM",
    )

    # All 5 maps, 4 plots, 5 GeoTIFFs, and JSON report exist and are valid files.
    assert len(products.map_paths) == 5
    assert len(products.plot_paths) == 4
    assert len(products.geotiff_paths) == 5
    for path in [*products.map_paths.values(), *products.plot_paths.values()]:
        assert path.exists()
        data = path.read_bytes()
        assert data.startswith(PNG_SIGNATURE) and len(data) > 1000

    assert products.report_path.exists()
    report = json.loads(products.report_path.read_text(encoding="utf-8"))
    assert report["spatial_metadata"]["width"] == cols
    assert report["spatial_metadata"]["height"] == rows
    assert report["spatial_metadata"]["pixel_size_xy_m"] == [dx, dy]
    assert report["algorithm_parameters"]["slope"]["reused_gradients"] is True
    assert report["algorithm_parameters"]["aspect"]["reused_gradients"] is True
    assert report["scientific_limitations"] == list(SCIENTIFIC_LIMITATIONS)

    # Verify integration parity with core computational APIs.
    expected_elev_stats = elevation_statistics(products.dem.elevation, products.dem.valid_mask)
    expected_grad = terrain_gradient(products.dem)
    expected_slope = terrain_slope(expected_grad)
    expected_aspect = terrain_aspect(expected_grad)
    expected_rough = surface_roughness(products.dem)

    assert report["terrain_statistics"]["elevation_m"]["valid_cells"] == expected_elev_stats.valid_count
    np.testing.assert_array_equal(products.slope.valid_mask, expected_slope.valid_mask)
    np.testing.assert_array_equal(
        products.slope.slope[expected_slope.valid_mask],
        expected_slope.slope[expected_slope.valid_mask],
    )
    np.testing.assert_array_equal(products.aspect.valid_mask, expected_aspect.valid_mask)
    np.testing.assert_array_equal(products.roughness.valid_mask, expected_rough.valid_mask)

    # Read back every GeoTIFF independently and check metadata, values, masks, and NoData.
    layer_expectations = [
        ("dz_dx", products.gradient.dz_dx, products.gradient.valid_mask, "m/m"),
        ("dz_dy", products.gradient.dz_dy, products.gradient.valid_mask, "m/m"),
        ("slope", products.slope.slope, products.slope.valid_mask, "degree"),
        ("aspect", products.aspect.aspect, products.aspect.valid_mask, "degree"),
        ("roughness", products.roughness.roughness, products.roughness.valid_mask, "metre"),
    ]
    for key, arr, mask, unit in layer_expectations:
        readback = load_dem(products.geotiff_paths[key])
        assert readback.crs == products.dem.crs
        assert readback.transform == products.dem.transform
        assert readback.bounds == products.dem.bounds
        assert (readback.height, readback.width) == (rows, cols)
        assert readback.unit == unit
        assert np.isnan(readback.nodata)
        assert readback.elevation.dtype == np.float64
        np.testing.assert_array_equal(readback.valid_mask, mask)
        np.testing.assert_array_equal(readback.elevation[mask], arr[mask])
        assert np.all(np.isnan(readback.elevation[~mask]))
        assert readback.dataset_tags[""]["LUNAR_REFERENCE_FRAME"] == "MOON_ME"
        assert readback.dataset_tags[""]["AREA_OR_POINT"] == "Area"


def test_map_orientation_extent_and_geotiff_sanitization(tmp_path: Path) -> None:
    rows, cols = 10, 12
    dx, dy = 5.0, 10.0
    elev = np.arange(rows * cols, dtype=np.float64).reshape(rows, cols)
    tif_path = _write_projected_dem(tmp_path / "orient.tif", elev, dx=dx, dy=dy, nodata=None)
    dem = load_dem(tif_path)

    display, extent_km, step = _display_view_and_extent_km(dem.elevation, dem.valid_mask, dem)
    assert step == 1
    assert display.shape == (rows, cols)
    left_km, right_km, bottom_km, top_km = extent_km
    assert left_km < right_km and bottom_km < top_km
    assert (left_km, bottom_km, right_km, top_km) == pytest.approx(
        tuple(coord / 1000.0 for coord in dem.bounds)
    )

    # Export where values[~valid_mask] contains a finite sentinel; verify it becomes NaN on disk.
    custom_vals = np.ones((rows, cols), dtype=np.float64) * 12.5
    custom_mask = np.ones((rows, cols), dtype=bool)
    custom_mask[0, 0] = False
    out_tif = export_geotiff(
        custom_vals,
        custom_mask,
        dem,
        tmp_path / "sanitized.tif",
        unit="metre",
        description="Sanitized test grid",
    )
    info = verify_geotiff(
        out_tif,
        custom_vals,
        custom_mask,
        dem,
        expected_unit="metre",
        expected_description="Sanitized test grid",
    )
    assert info["verified_exact"] is True
    assert info["valid_cells"] == rows * cols - 1


def test_flat_entirely_invalid_and_empty_inputs(tmp_path: Path) -> None:
    # 1. Flat valid surface -> valid elevation/slope/roughness, zero valid aspect cells.
    flat = np.full((8, 10), 42.0, dtype=np.float32)
    flat_tif = _write_projected_dem(tmp_path / "flat.tif", flat, nodata=None)
    flat_products = generate_terrain_outputs(
        flat_tif,
        output_root=tmp_path / "flat_out",
        processed_dir=tmp_path / "flat_proc",
        prefix="flat",
        dataset_label="Flat DEM",
    )
    assert flat_products.report["terrain_statistics"]["aspect_deg"]["valid_cells"] == 0
    assert flat_products.report["terrain_statistics"]["aspect_deg"]["flat_valid_gradient_cells"] == 6 * 8
    assert flat_products.report["terrain_statistics"]["slope_deg"]["maximum"] == 0.0
    assert flat_products.report["terrain_statistics"]["roughness_m"]["maximum"] == 0.0

    # 2. Entirely invalid non-empty raster (all NaN) produces valid JSON and PNGs without crashing.
    all_nan = np.full((6, 8), np.nan, dtype=np.float32)
    nan_tif = _write_projected_dem(tmp_path / "all_nan.tif", all_nan, nodata=np.nan)
    nan_products = generate_terrain_outputs(
        nan_tif,
        output_root=tmp_path / "nan_out",
        processed_dir=tmp_path / "nan_proc",
        prefix="nan",
        dataset_label="All-Invalid DEM",
    )
    for layer_key in ("elevation_m", "slope_deg", "roughness_m"):
        assert nan_products.report["terrain_statistics"][layer_key]["valid_cells"] == 0
        assert nan_products.report["terrain_statistics"][layer_key]["mean"] is None
    assert nan_products.report["terrain_statistics"]["aspect_deg"]["circular_mean_deg"] is None
    for path in [*nan_products.map_paths.values(), *nan_products.plot_paths.values()]:
        assert path.read_bytes().startswith(PNG_SIGNATURE)

    # 3. Empty (0, 0) arrays: summary/plot helpers succeed cleanly; GeoTIFF/map export rejects empty.
    empty_vals = np.empty((0, 0), dtype=np.float64)
    empty_mask = np.empty((0, 0), dtype=bool)
    empty_summary = _format_stats_summary(empty_vals, empty_mask)
    assert empty_summary["total_cells"] == 0 and empty_summary["mean"] is None
    empty_grad = terrain_gradient(empty_vals, empty_mask, dx=5.0, dy=5.0)
    empty_asp_summary = _compute_aspect_summary(empty_vals, empty_mask, empty_grad)
    assert empty_asp_summary["valid_cells"] == 0

    hist_path = render_histogram_plot(
        empty_vals, empty_mask, empty_summary, tmp_path / "empty_hist.png", title="Empty", xlabel="x", color="blue"
    )
    rose_path = render_circular_aspect_plot(
        empty_vals, empty_mask, empty_asp_summary, tmp_path / "empty_rose.png", title="Empty"
    )
    assert hist_path.read_bytes().startswith(PNG_SIGNATURE)
    assert rose_path.read_bytes().startswith(PNG_SIGNATURE)

    with pytest.raises(ValueError, match="empty"):
        export_geotiff(
            empty_vals,
            empty_mask,
            flat_products.dem,
            tmp_path / "empty.tif",
            unit="metre",
            description="empty",
        )


def test_site04_generated_outputs_if_present() -> None:
    root = Path(__file__).resolve().parents[1]
    report_path = root / "outputs/statistics/site04_terrain_analysis.json"
    if not report_path.exists():
        pytest.skip("Site04 outputs have not been generated yet")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    for path_str in [
        *report["outputs"]["maps"].values(),
        *report["outputs"]["plots"].values(),
        *report["outputs"]["geotiffs"].values(),
    ]:
        p = Path(path_str)
        assert p.exists() and p.stat().st_size > 0
    for info in report["geotiff_verification"].values():
        assert info["verified_exact"] is True
