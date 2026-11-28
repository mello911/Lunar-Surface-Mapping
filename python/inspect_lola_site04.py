"""Inspect the verified Site04 elevation grid and record the results as JSON."""

import json
import platform

import numpy as np
import rasterio
from rasterio.transform import xy
from rasterio.warp import transform_bounds

from acquire_lola_site04 import RECORD, ROOT, verify
from lunar_surface_mapping.raster import load_dem


def main() -> None:
    acquisition = json.loads(RECORD.read_text(encoding="utf-8"))
    path = ROOT / "data/raw/lola" / acquisition["filename"]
    verify(path, acquisition["size_bytes"], acquisition["sha256"])
    relative_path = path.relative_to(ROOT).as_posix()

    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        dem = load_dem(path)
    band = dem.elevation
    values = band if dem.valid_mask.all() else band[dem.valid_mask]
    geographic = transform_bounds(dem.crs, dem.crs.geodetic_crs, *dem.bounds)
    # Keep GDAL's virtual subdataset descriptions portable in the saved report.
    domains = {
        name: {key: value.replace(str(path), relative_path) for key, value in tags.items()}
        for name, tags in dem.dataset_tags.items() if name
    }

    report = {
        "file": relative_path,
        "sha256": acquisition["sha256"],
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__,
            "proj": rasterio.__proj_version__,
        },
        "raster": {
            "driver": "GTiff",
            "width": dem.width,
            "height": dem.height,
            "band_count": 1,
            "dtypes": [band.dtype.name],
            "block_shapes_rows_columns": [dem.block_shape],
            "compression": dem.compression or "none",
            "band_1": {
                "description": dem.description,
                "unit_tag": dem.unit,
                "scale": dem.scale, "offset": dem.offset,
                "nodata": str(dem.nodata),
                "mask_flags": dem.mask_flags,
                "color_interpretation": dem.color_interpretation,
                "overviews": dem.overviews,
            },
        },
        "spatial": {
            "crs_wkt": dem.crs.to_wkt(), "epsg_code": dem.crs.to_epsg(),
            "projection_parameters": dem.crs.to_dict(),
            "affine_a_b_c_d_e_f": list(dem.transform)[:6],
            "pixel_size_xy": dem.pixel_size, "horizontal_unit": dem.crs.linear_units,
            "bounds_left_bottom_right_top_m": list(dem.bounds),
            "upper_left_pixel_center_xy_m": xy(dem.transform, 0, 0),
            "lower_right_pixel_center_xy_m": xy(dem.transform, dem.height - 1, dem.width - 1),
            "geographic_bounds_west_south_east_north_deg": geographic,
            "orientation": "Columns increase toward +X, rows toward -Y, with zero rotation.",
            "coverage_note": (
                "The outer edges enclose the lunar south pole and span all longitudes. "
                "Longitude is undefined at the pole."
            ),
        },
        "elevation": {
            "validity_rule": "Band mask is valid and stored value is finite.",
            "total_cells": band.size, "valid_cells": values.size,
            "invalid_cells": band.size - values.size,
            "minimum_m": float(values.min()), "maximum_m": float(values.max()),
            "mean_m": float(values.mean(dtype=np.float64)),
            "population_stddev_m": float(values.std(dtype=np.float64, ddof=0)),
        },
        "single_band_array_bytes": {
            dtype: band.size * np.dtype(dtype).itemsize for dtype in ("float32", "float64")
        },
        "tags": {"dataset": dem.dataset_tags[""], "domains": domains, "band_1": dem.band_tags[""]},
        "documented_interpretation": {
            "reference_frame": acquisition["official_metadata"]["reference_frame"],
            "ephemeris": acquisition["official_metadata"]["ephemeris"],
            "vertical_reference": "Radial height in metres relative to a 1737.4 km lunar sphere.",
            "metadata_comparison": (
                "The projection and 5 m grid agree with NASA. The TIFF uses area pixels. "
                "Their centres are half a cell inward from the edges, consistent with GMT "
                "pixel registration. The TIFF labels its datum unknown and omits the "
                "vertical CRS and band unit."
            ),
            "sampling_limitation": (
                "A valid cell may be interpolated. This band alone cannot identify "
                "laser-return cells or their individual uncertainties."
            ),
            "product_page": acquisition["source_url"],
            "product_readme": acquisition["documentation_url"],
            "study": acquisition["citation_url"],
            "lro_reference_sphere": "https://svs.gsfc.nasa.gov/4720/",
        },
    }

    output = RECORD.with_name("lola_site04_inspection.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
