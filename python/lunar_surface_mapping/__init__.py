"""Python interface to the Lunar Surface Mapping computational engine."""

from __future__ import annotations

import math
from typing import NamedTuple, overload

import numpy as np
import numpy.typing as npt

from .raster import RasterDEM


def sum_array(values: npt.NDArray[np.number]) -> float:
    """Return the sum of all elements in a numeric NumPy array.

    The C++ binding accepts numeric arrays of any shape and converts their
    values to contiguous double-precision storage before summing.
    """
    from ._lunar_surface_mapping import sum_array as _sum_array

    return float(_sum_array(values))


class ElevationStatistics(NamedTuple):
    """Summary of valid finite cells. Variance and deviation use the population divisor."""

    valid_count: int
    minimum: float
    maximum: float
    mean: float
    variance: float
    standard_deviation: float
    range: float


def elevation_statistics(
    elevation: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
) -> ElevationStatistics:
    """Read matching 2D arrays in place. Zero valid cells yield NaN statistics."""
    from ._lunar_surface_mapping import elevation_statistics as _elevation_statistics

    return ElevationStatistics(*_elevation_statistics(elevation, valid_mask))


class TerrainGradient(NamedTuple):
    """First-order terrain derivatives in projected coordinates and output validity.

    Gradients ``dz_dx`` and ``dz_dy`` are relative to projected horizontal coordinates
    (metres), where columns increase toward +X (east) and rows increase toward -Y (south).
    """

    dz_dx: npt.NDArray[np.float64]
    dz_dy: npt.NDArray[np.float64]
    valid_mask: npt.NDArray[np.bool_]


def _validate_dem_for_gradient(dem: RasterDEM, caller: str = "terrain_gradient") -> tuple[float, float]:
    """Validate projected CRS, unrotated north-up orientation, and identity elevation scaling."""
    if dem.crs is None or not dem.crs.is_projected:
        raise ValueError(f"{caller} requires a projected coordinate reference system")
    unit_name, meters_per_unit = dem.crs.linear_units_factor
    if not math.isfinite(meters_per_unit) or not math.isclose(
        meters_per_unit, 1.0, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(
            f"{caller} requires projected horizontal units in metres, got {unit_name!r}"
        )

    a, b, _, d, e, _ = dem.transform[:6]
    if not all(math.isfinite(value) for value in (a, b, d, e)):
        raise ValueError(f"{caller} requires a finite affine transform")
    if b != 0.0 or d != 0.0:
        raise ValueError(f"{caller} does not support rotated or sheared rasters")
    if a <= 0.0 or e >= 0.0:
        raise ValueError(
            f"{caller} requires an unrotated north-up orientation (columns +X, rows -Y)"
        )

    if not math.isfinite(dem.scale) or dem.scale != 1.0:
        raise ValueError(
            f"{caller} requires identity elevation scaling (scale=1.0), got {dem.scale!r}"
        )
    if not math.isfinite(dem.offset):
        raise ValueError(f"{caller} requires a finite elevation offset, got {dem.offset!r}")
    return float(a), float(-e)


@overload
def terrain_gradient(elevation: RasterDEM) -> TerrainGradient: ...


@overload
def terrain_gradient(
    elevation: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    dx: float,
    dy: float | None = None,
) -> TerrainGradient: ...


def terrain_gradient(
    elevation: RasterDEM | npt.NDArray[np.float32] | npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_] | None = None,
    dx: float | None = None,
    dy: float | None = None,
) -> TerrainGradient:
    """Compute central-difference terrain gradients relative to projected X and Y coordinates.

    Accepts either a validated unrotated north-up ``RasterDEM`` in projected metres or
    explicit ``(elevation, valid_mask, dx[, dy])`` inputs. Boundary cells and cells with
    invalid or non-finite center or cardinal neighbors are marked ``False`` with ``NaN``.
    """
    from ._lunar_surface_mapping import terrain_gradient as _terrain_gradient

    if isinstance(elevation, RasterDEM):
        if valid_mask is not None or dx is not None or dy is not None:
            raise TypeError("pass either a RasterDEM alone or (elevation, valid_mask, dx[, dy])")
        spacing_x, spacing_y = _validate_dem_for_gradient(elevation)
        return TerrainGradient(
            *_terrain_gradient(elevation.elevation, elevation.valid_mask, spacing_x, spacing_y)
        )

    if valid_mask is None or dx is None:
        raise TypeError("terrain_gradient() requires (elevation, valid_mask, dx[, dy]) or a RasterDEM")
    if isinstance(dx, (bool, np.bool_)) or (dy is not None and isinstance(dy, (bool, np.bool_))):
        raise TypeError("pixel spacing dx and dy must be real numbers, not bool")
    spacing_y = dx if dy is None else dy
    return TerrainGradient(*_terrain_gradient(elevation, valid_mask, dx, spacing_y))


class TerrainSlope(NamedTuple):
    """Terrain slope angle in degrees [0, 90] and output validity mask.

    Slope is derived from projected-coordinate gradients ``dz_dx`` and ``dz_dy`` via
    ``atan(hypot(dz_dx, dz_dy)) * 180 / pi``.
    """

    slope: npt.NDArray[np.float64]
    valid_mask: npt.NDArray[np.bool_]


@overload
def terrain_slope(dz_dx: TerrainGradient) -> TerrainSlope: ...


@overload
def terrain_slope(
    dz_dx: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    dz_dy: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
) -> TerrainSlope: ...


def terrain_slope(
    dz_dx: TerrainGradient | npt.NDArray[np.float32] | npt.NDArray[np.float64],
    dz_dy: npt.NDArray[np.float32] | npt.NDArray[np.float64] | None = None,
    valid_mask: npt.NDArray[np.bool_] | None = None,
) -> TerrainSlope:
    """Compute slope angle in degrees from previously computed projected terrain gradients.

    Accepts either a ``TerrainGradient`` result or explicit ``(dz_dx, dz_dy, valid_mask)``
    arrays. Invalid or non-finite gradient cells propagate as ``False`` with ``NaN`` slope.
    """
    from ._lunar_surface_mapping import terrain_slope as _terrain_slope

    if isinstance(dz_dx, TerrainGradient):
        if dz_dy is not None or valid_mask is not None:
            raise TypeError("pass either a TerrainGradient alone or (dz_dx, dz_dy, valid_mask)")
        return TerrainSlope(*_terrain_slope(dz_dx.dz_dx, dz_dx.dz_dy, dz_dx.valid_mask))

    if dz_dy is None or valid_mask is None:
        raise TypeError("terrain_slope() requires a TerrainGradient or (dz_dx, dz_dy, valid_mask)")
    return TerrainSlope(*_terrain_slope(dz_dx, dz_dy, valid_mask))


class TerrainAspect(NamedTuple):
    """Terrain aspect (downhill direction) in degrees [0, 360) and output validity mask.

    Aspect is measured relative to projected grid axes (0 deg = +Y, 90 deg = +X,
    180 deg = -Y, 270 deg = -X), not true geographic north. Flat terrain (both gradients
    zero), invalid gradient cells, and non-finite inputs yield False and NaN.
    """

    aspect: npt.NDArray[np.float64]
    valid_mask: npt.NDArray[np.bool_]


@overload
def terrain_aspect(dz_dx: TerrainGradient) -> TerrainAspect: ...


@overload
def terrain_aspect(
    dz_dx: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    dz_dy: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
) -> TerrainAspect: ...


def terrain_aspect(
    dz_dx: TerrainGradient | npt.NDArray[np.float32] | npt.NDArray[np.float64],
    dz_dy: npt.NDArray[np.float32] | npt.NDArray[np.float64] | None = None,
    valid_mask: npt.NDArray[np.bool_] | None = None,
) -> TerrainAspect:
    """Compute projected downhill aspect in degrees [0, 360) from terrain gradients.

    Accepts either a ``TerrainGradient`` result or explicit ``(dz_dx, dz_dy, valid_mask)``
    arrays. Flat terrain, invalid gradient cells, and non-finite gradients yield
    ``valid_mask == False`` and ``NaN``.
    """
    from ._lunar_surface_mapping import terrain_aspect as _terrain_aspect

    if isinstance(dz_dx, TerrainGradient):
        if dz_dy is not None or valid_mask is not None:
            raise TypeError("pass either a TerrainGradient alone or (dz_dx, dz_dy, valid_mask)")
        return TerrainAspect(*_terrain_aspect(dz_dx.dz_dx, dz_dx.dz_dy, dz_dx.valid_mask))

    if dz_dy is None or valid_mask is None:
        raise TypeError("terrain_aspect() requires a TerrainGradient or (dz_dx, dz_dy, valid_mask)")
    return TerrainAspect(*_terrain_aspect(dz_dx, dz_dy, valid_mask))


class SurfaceRoughness(NamedTuple):
    """Detrended 3x3 RMS surface roughness in metres and output validity mask."""

    roughness: npt.NDArray[np.float64]
    valid_mask: npt.NDArray[np.bool_]


@overload
def surface_roughness(elevation: RasterDEM) -> SurfaceRoughness: ...


@overload
def surface_roughness(
    elevation: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    dx: float,
    dy: float | None = None,
) -> SurfaceRoughness: ...


def surface_roughness(
    elevation: RasterDEM | npt.NDArray[np.float32] | npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_] | None = None,
    dx: float | None = None,
    dy: float | None = None,
) -> SurfaceRoughness:
    """Compute detrended 3x3 RMS surface roughness in metres relative to a local plane.

    Accepts either a validated unrotated north-up ``RasterDEM`` in projected metres or
    explicit ``(elevation, valid_mask, dx[, dy])`` inputs. Boundary cells and 3x3
    neighbourhoods containing invalid or non-finite samples yield ``False`` and ``NaN``.
    """
    from ._lunar_surface_mapping import surface_roughness as _surface_roughness

    if isinstance(elevation, RasterDEM):
        if valid_mask is not None or dx is not None or dy is not None:
            raise TypeError("pass either a RasterDEM alone or (elevation, valid_mask, dx[, dy])")
        spacing_x, spacing_y = _validate_dem_for_gradient(elevation, caller="surface_roughness")
        return SurfaceRoughness(
            *_surface_roughness(elevation.elevation, elevation.valid_mask, spacing_x, spacing_y)
        )

    if valid_mask is None or dx is None:
        raise TypeError("surface_roughness() requires (elevation, valid_mask, dx[, dy]) or a RasterDEM")
    if isinstance(dx, (bool, np.bool_)) or (dy is not None and isinstance(dy, (bool, np.bool_))):
        raise TypeError("pixel spacing dx and dy must be real numbers, not bool")
    spacing_y = dx if dy is None else dy
    return SurfaceRoughness(*_surface_roughness(elevation, valid_mask, dx, spacing_y))


__all__ = [
    "ElevationStatistics",
    "SurfaceRoughness",
    "TerrainAspect",
    "TerrainGradient",
    "TerrainSlope",
    "elevation_statistics",
    "sum_array",
    "surface_roughness",
    "terrain_aspect",
    "terrain_gradient",
    "terrain_slope",
]
