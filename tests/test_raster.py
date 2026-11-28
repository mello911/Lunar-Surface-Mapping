"""Small synthetic GeoTIFFs exercise loading. Site04 is optional on a fresh checkout."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning, RasterioIOError
from rasterio.transform import Affine, from_origin

from lunar_surface_mapping.raster import load_dem


def write_tiff(path, values, *, transform=from_origin(10, 20, 2, 3), **metadata):
    with rasterio.open(
        path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0],
        count=1, dtype=values.dtype, transform=transform, **metadata,
    ) as dst:
        dst.write(values, 1)
    return path


@pytest.mark.parametrize("dtype", ["int16", "uint32", "float32", "float64"])
def test_rectangular_native_samples(tmp_path, dtype):
    values = np.arange(6, dtype=dtype).reshape(2, 3)
    if dtype == "float64":
        values[0, 1] = np.nextafter(1.0, 2.0)
    dem = load_dem(write_tiff(tmp_path / "grid.tif", values))
    assert (dem.height, dem.width) == (2, 3)
    assert dem.elevation.dtype == values.dtype
    np.testing.assert_array_equal(dem.elevation, values)
    assert dem.valid_mask.dtype == np.bool_
    np.testing.assert_array_equal(dem.valid_mask, np.ones((2, 3), dtype=bool))
    assert dem.bounds == (10, 14, 16, 20)
    assert dem.pixel_size == (2, 3)
    assert dem.nodata is None and dem.crs is None and dem.unit is None


def test_spatial_and_band_metadata(tmp_path):
    crs = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")
    transform = Affine(3, -2, 120, 4, 1.5, 18)
    values = np.arange(6, dtype="int16").reshape(2, 3)
    path = write_tiff(tmp_path / "metadata.tif", values, crs=crs, transform=transform)
    with rasterio.open(path, "r+") as dst:
        dst.set_band_unit(1, "m")
        dst.set_band_description(1, "synthetic elevation")
        dst.scales = (0.25,)
        dst.offsets = (-1,)
        dst.update_tags(source="test")
        dst.update_tags(ns="experiment", label="example")
        dst.update_tags(1, quantity="height")
        dst.update_tags(1, ns="quality", flag="test-only")
    dem = load_dem(str(path))
    with rasterio.open(path) as src:
        assert dem.crs.to_wkt() == src.crs.to_wkt()
    assert dem.transform == transform
    assert dem.pixel_size == (5, 2.5) and dem.bounds == (116, 18, 129, 33)
    assert (dem.unit, dem.scale, dem.offset) == ("m", 0.25, -1)
    assert dem.description == "synthetic elevation"
    assert dem.dataset_tags[""]["source"] == "test"
    assert dem.dataset_tags["experiment"]["label"] == "example"
    assert dem.band_tags[""]["quantity"] == "height"
    assert dem.band_tags["quality"]["flag"] == "test-only"
    np.testing.assert_array_equal(dem.elevation, values)


def test_flipped_axes_keep_sample_order_and_outer_bounds(tmp_path):
    values = np.arange(6, dtype="int16").reshape(2, 3)
    transform = Affine(-2, 0, 10, 0, 3, 20)
    dem = load_dem(write_tiff(tmp_path / "flipped.tif", values, transform=transform))
    assert dem.bounds == (4, 20, 10, 26) and dem.pixel_size == (2, 3)
    assert dem.transform == transform
    np.testing.assert_array_equal(dem.elevation, values)


def test_explicit_mask_and_nodata_and_nonfinite(tmp_path):
    values = np.array([[1, -9999, np.nan, np.inf], [-np.inf, 2, -3, 0]], dtype="float32")
    path = write_tiff(tmp_path / "masked.tif", values, nodata=-9999)
    with rasterio.open(path, "r+") as dst:
        dst.write_mask(np.array([[0, 255, 255, 255], [255, 255, 255, 255]], dtype="uint8"))
    dem = load_dem(path)
    assert dem.nodata == -9999
    np.testing.assert_array_equal(dem.elevation, values)
    np.testing.assert_array_equal(dem.valid_mask, [[False] * 4, [False, True, True, True]])


def test_integer_nodata(tmp_path):
    values = np.array([[1, 0, 2]], dtype="uint16")
    dem = load_dem(write_tiff(tmp_path / "integer.tif", values, nodata=0))
    assert dem.nodata == 0
    np.testing.assert_array_equal(dem.valid_mask, [[True, False, True]])


def test_wide_integer_sentinel_with_explicit_mask(tmp_path):
    sentinel = 2**55
    values = np.array([[sentinel - 1, sentinel, sentinel + 1]], dtype="int64")
    path = write_tiff(tmp_path / "wide.tif", values, nodata=sentinel)
    with rasterio.open(path, "r+") as dst:
        dst.write_mask(np.full(values.shape, 255, dtype="uint8"))
    dem = load_dem(path)
    np.testing.assert_array_equal(dem.elevation, values)
    np.testing.assert_array_equal(dem.valid_mask, [[True, False, True]])


@pytest.mark.parametrize("nodata", [None, np.nan])
def test_nonfinite_samples(tmp_path, nodata):
    values = np.array([[np.nan, np.inf, -np.inf, 0.5]], dtype="float64")
    dem = load_dem(write_tiff(tmp_path / "float.tif", values, nodata=nodata))
    np.testing.assert_array_equal(dem.valid_mask, [[False, False, False, True]])
    np.testing.assert_array_equal(dem.elevation, values)
    if nodata is not None:
        assert np.isnan(dem.nodata)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dem(tmp_path / "missing.tif")


@pytest.mark.parametrize("contents", [
    b"truncated or corrupt TIFF",
    b"ncols 2\nnrows 1\nxllcorner 0\nyllcorner 0\ncellsize 5\n1 2\n",
])
def test_invalid_or_unsupported_driver(tmp_path, contents):
    path = tmp_path / "wrong.tif"
    path.write_bytes(contents)
    with pytest.raises(RasterioIOError):
        load_dem(path)


@pytest.mark.parametrize(("count", "dtype"), [(2, "int16"), (1, "complex64")])
def test_unsupported_bands(tmp_path, count, dtype):
    path = tmp_path / "unsupported.tif"
    with rasterio.open(path, "w", driver="GTiff", width=2, height=1, count=count,
                       dtype=dtype, transform=from_origin(1, 2, 3, 4)) as dst:
        dst.write(np.zeros((count, 1, 2), dtype=dtype))
    with pytest.raises(ValueError, match="single real-valued"):
        load_dem(path)


def test_unreferenced_tiff(tmp_path):
    with pytest.warns(NotGeoreferencedWarning):
        path = write_tiff(tmp_path / "plain.tif", np.zeros((1, 2), dtype="uint8"), transform=None)
    with pytest.raises(ValueError, match="geotransform"):
        load_dem(path)


def test_gcps_without_affine(tmp_path):
    with pytest.warns(NotGeoreferencedWarning):
        path = write_tiff(tmp_path / "gcps.tif", np.zeros((2, 3), dtype="uint8"), transform=None)
    with pytest.warns(NotGeoreferencedWarning), rasterio.open(path, "r+") as dst:
        dst.gcps = (
            [GroundControlPoint(row=0, col=0, x=10, y=20)],
            CRS.from_string("+proj=longlat +R=1737400"),
        )
    with pytest.raises(ValueError, match="GCP/RPC"):
        load_dem(path)


def test_site04_if_acquired():
    root = Path(__file__).resolve().parents[1]
    record_path = root / "research/documentation/lola_site04_inspection.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    path = root / record["file"]
    if not path.exists():
        pytest.skip("Site04 GeoTIFF has not been acquired")
    dem = load_dem(path)
    assert dem.elevation.shape == (3200, 3200) and dem.elevation.dtype == np.float32
    assert dem.pixel_size == (5, 5) and np.isnan(dem.nodata)
    assert dem.valid_mask.sum() == record["elevation"]["valid_cells"]
    assert dem.elevation.min() == record["elevation"]["minimum_m"]
    assert dem.elevation.max() == record["elevation"]["maximum_m"]
    assert dem.transform == Affine(*record["spatial"]["affine_a_b_c_d_e_f"])
    assert dem.crs == CRS.from_wkt(record["spatial"]["crs_wkt"])
    assert list(dem.bounds) == record["spatial"]["bounds_left_bottom_right_top_m"]
    assert dem.unit is None and dem.dataset_tags[""]["AREA_OR_POINT"] == "Area"
