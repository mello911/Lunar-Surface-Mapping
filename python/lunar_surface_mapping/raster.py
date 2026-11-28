"""Read a local, affine-georeferenced, single-band elevation GeoTIFF."""

import threading
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import rasterio
from rasterio.coords import BoundingBox
from rasterio.crs import CRS
from rasterio.enums import MaskFlags
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import DatasetReader
from rasterio.transform import Affine

# Serialize catch_warnings() mutation of global Python warning filters across threads.
_RASTERIO_OPEN_LOCK = threading.Lock()


@dataclass(eq=False, slots=True)
class RasterDEM:
    """Stored samples and their validity, with metadata detached from the file."""

    elevation: npt.NDArray[np.number]
    valid_mask: npt.NDArray[np.bool_]
    width: int
    height: int
    transform: Affine
    crs: CRS | None
    bounds: BoundingBox
    pixel_size: tuple[float, float]
    nodata: float | None
    unit: str | None
    scale: float
    offset: float
    description: str | None
    dataset_tags: dict[str, dict[str, str]]
    band_tags: dict[str, dict[str, str]]
    block_shape: tuple[int, int]
    compression: str | None
    mask_flags: tuple[str, ...]
    color_interpretation: str
    overviews: list[int]


def _tags(src: DatasetReader, band: int) -> dict[str, dict[str, str]]:
    """Use the empty string for the default GDAL metadata domain."""
    tags = {"": src.tags(band)}
    for domain in src.tag_namespaces(band):
        tags[domain] = src.tags(band, ns=domain)
    return tags


def load_dem(path: str | Path) -> RasterDEM:
    """Read one real-valued band in source dtype, indexed by [row, column].

    True mask cells are finite, mask-valid and distinct from declared NoData.
    Scale and offset are returned as metadata. Time and space are O(rows * columns)
    for a fixed amount of metadata.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        raise IsADirectoryError(path)

    # Rasterio otherwise substitutes an identity transform for an unreferenced TIFF.
    # Lock around catch_warnings so concurrent load_dem calls remain thread-safe on Python 3.12.
    with _RASTERIO_OPEN_LOCK, warnings.catch_warnings():
        warnings.simplefilter("error", NotGeoreferencedWarning)
        try:
            reader = rasterio.open(path, "r", driver="GTiff")
        except NotGeoreferencedWarning as error:
            raise ValueError(f"{path}: an affine geotransform is required") from error

    with reader as src:
        if src.count != 1 or src.dtypes[0].startswith("complex"):
            raise ValueError(f"{path}: expected a single real-valued elevation band")
        if src.transform.is_identity and (src.gcps[0] or src.rpcs):
            raise ValueError(f"{path}: GCP/RPC-only georeferencing is unsupported")

        elevation = src.read(1)
        valid = np.isfinite(elevation)
        flags = src.mask_flag_enums[0]
        nodata = src.nodata
        # GDAL derives a NoData-only mask from the samples. A non-finite
        # sentinel has already been excluded by isfinite().
        finite_nodata = nodata is not None and np.isfinite(nodata)
        nodata_only = flags == [MaskFlags.nodata]
        if flags != [MaskFlags.all_valid] and (finite_nodata or not nodata_only):
            np.logical_and(valid, src.read_masks(1), out=valid)
        # A separate GDAL mask can override the declared NoData mask.
        if finite_nodata and not nodata_only:
            # Keep adjacent 64-bit integer elevations distinct during comparison.
            sentinel = nodata
            if elevation.dtype.kind in "iu" and nodata.is_integer():
                sentinel = int(nodata)
            np.not_equal(elevation, sentinel, out=valid, where=valid)

        # For flipped unrotated grids, GDAL's corner order can reverse an axis.
        left, bottom, right, top = src.bounds
        xmin, xmax = sorted((left, right))
        ymin, ymax = sorted((bottom, top))
        return RasterDEM(
            elevation=elevation, valid_mask=valid,
            width=src.width, height=src.height, transform=src.transform,
            crs=src.crs, bounds=BoundingBox(xmin, ymin, xmax, ymax),
            pixel_size=src.res, nodata=nodata,
            unit=src.units[0], scale=src.scales[0], offset=src.offsets[0],
            description=src.descriptions[0],
            dataset_tags=_tags(src, 0), band_tags=_tags(src, 1),
            block_shape=src.block_shapes[0],
            compression=src.compression.name if src.compression else None,
            mask_flags=tuple(flag.name for flag in flags),
            color_interpretation=src.colorinterp[0].name, overviews=src.overviews(1),
        )
