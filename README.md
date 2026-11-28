# Lunar Surface Mapping

Research framework for **Lunar Surface Mapping for Hazard Assessment, Resource
Mapping and Navigation**. The project will combine planetary remote sensing,
geospatial processing, numerical terrain analysis and terrain-aware route
planning to support lunar surface exploration studies.

The initial area of interest is the rim of Shackleton Crater near the lunar
south pole (LOLA Site04).

## Development status

**Engine 01 — QA and bug-testing checkpoint complete (Verdict: PASS).**
Steps 01–13 and the independent Engine 01 QA checkpoint are complete across the
C++23 computational library, pybind11 bindings, raster loader, scientific
visualization/GeoTIFF export pipeline, integrated validation/benchmarking suite
([engine01_validation_and_benchmarks.md](research/documentation/engine01_validation_and_benchmarks.md)),
and full audit/defect register
([engine01_qa_report.md](research/documentation/engine01_qa_report.md)).

Both Release builds compiled with `/std:c++23` under Visual Studio 18 2026
(`MSVC 19.52.37029.0`, `/W4 /analyze` zero project C++ warnings, `/fsanitize=address`
and multi-threaded C++/Python stress checks clean), and all **268 pytest cases**
plus both CTest `python_cpp_integration` suites pass (`1/1`) under both Python
3.15.2 (`.venv-lunar-315`) and Python 3.12.10 (`.venv`).

## Planned architecture

- `cpp/` — C++23 computational library and pybind11 bindings.
- `python/` — Python package for scientific and geospatial workflows.
- `data/raw/` — user-provided LOLA, LROC and M³ source data.
- `data/processed/` — derived data products.
- `experiments/`, `notebooks/` — reproducible studies and interactive
  exploration.
- `outputs/` — generated maps, plots, statistics and navigation results.
- `tests/` — automated tests, including Python–C++ integration.
- `research/` — references, documentation and presentation materials.
- `assets/` — project assets.

The planned Python stack includes NumPy, SciPy, Pandas, Rasterio, PyProj,
Spectral Python, Matplotlib, Plotly, Streamlit, Pytest and Jupyter. C++ will
provide terrain-analysis and path-planning computations; Python will manage
data preparation, scientific workflows, visualization and integration. QGIS
will be used externally for geospatial inspection and verification.

## Scientific scope and limitations

Planned experiments include DEM-resolution comparisons, hazard-threshold
sensitivity, distance-only versus terrain-aware routing, A* versus Dijkstra
performance, C++ versus Python performance, and preliminary spectral
indicator analysis when appropriate data are available.

All future results must be reproducible and preserve spatial reference,
coordinate-system, resolution, unit and NoData information. Experimental
hazard thresholds are not certified rover mobility limits. Spectral indicators
must not be presented as confirmed mineral deposits or economically extractable
resources. Only authentic scientific observations may be used for research;
synthetic data are limited to explicitly labelled software tests.

## Prerequisites

- Python 3.11 or newer (Python 3.11 is the target development version).
- CMake 3.20 or newer, with support for the chosen generator. The verified
  build used CMake 4.4.4 with the Visual Studio 18 2026 generator.
- A C++23-capable compiler. For MSVC, the project checks for the dedicated
  `/std:c++23` switch during configuration.
- Git.

`requirements.txt` lists the packages used by the C++23–Python bindings,
geospatial raster loader, computational validation, visualization pipeline, and
automated tests (`numpy`, `rasterio`, `pybind11`, `pytest`, `matplotlib`). The
verified Python 3.15.2 environment uses NumPy 2.5.5, Rasterio 1.5.2,
Matplotlib 3.11.2, pybind11 3.1.0, and pytest 8.4.2.

## Install and build (Windows PowerShell)

For a fresh checkout, create and activate a virtual environment using Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install CMake and a C++23 compiler if they are not already available. From a
PowerShell session where the compiler is configured (for example, a Visual
Studio Developer PowerShell), configure and build:

```powershell
$python = (Get-Command python).Source
$bindingDir = & $python -c "import pybind11; print(pybind11.get_cmake_dir())"
cmake -S . -B build "-DPython3_EXECUTABLE=$python" "-Dpybind11_DIR=$bindingDir"
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The CMake test configuration sets `PYTHONPATH` for the test run. To run the
Python tests directly after a successful build:

```powershell
$env:PYTHONPATH = "$PWD\python"
python -m pytest -q tests
```

### Separate Python 3.15.2 build

From the repository root, target the existing 3.15 environment explicitly.
The package output and CTest import path both use `cmake-build-py315/python`.
CMake copies the package modules (`__init__.py`, `raster.py`, and
`visualization.py`) there and tracks them for changes.
The default build continues to use the source-tree `python/` package.

```powershell
$python315 = (Resolve-Path '.venv-lunar-315/Scripts/python.exe').Path
uv pip install --python $python315 -r requirements.txt
$bindingDir = & $python315 -c "import pybind11; print(pybind11.get_cmake_dir())"
cmake -S . -B cmake-build-py315 -G "Visual Studio 18 2026" -A x64 `
    "-DPython3_EXECUTABLE=$python315" "-Dpybind11_DIR=$bindingDir" -DLUNAR_BUILD_TREE_PACKAGE=ON
cmake --build cmake-build-py315 --config Release
ctest --test-dir cmake-build-py315 -C Release --output-on-failure

$env:PYTHONPATH = (Resolve-Path 'cmake-build-py315/python').Path
& $python315 -m pytest -v tests
& $python315 -c "import numpy as np; from lunar_surface_mapping import sum_array; print(sum_array(np.array([[1, 2], [3, 4]], dtype=np.int16)))"
ctest --test-dir build -C Release --output-on-failure
```

The last command checks the existing 3.12 build. Its registered test supplies
its own interpreter and `PYTHONPATH`.

## Data sources

### Acquire the Site04 LOLA elevation model

The Site04 LDEM covers the Shackleton rim at 5 metres per pixel. Pixel values
give surface height in metres. NASA interpolated cells between laser returns.
The grid uses south polar stereographic coordinates in metres in the
MOON_ME frame of the DE421 ephemeris. [NASA product page](https://pgda.gsfc.nasa.gov/products/78) · [NASA product README](https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/README)

From the repository root, run the acquisition script with the verified
Python 3.15.2 environment. It uses only the standard library.

```powershell
& '.\.venv-lunar-315\Scripts\python.exe' '.\python\acquire_lola_site04.py'
```

Allow 40,980,806 bytes (39.08 MiB) of free space. The script checks NASA's
reported size before transfer, then verifies the saved byte count and SHA-256
before moving the temporary file to
`data/raw/lola/Site04_final_adj_5mpp_surf.tif`. Running the same command
again verifies the local file offline. If verification fails, move the suspect
file aside and rerun the command to fetch a fresh copy.

The acquisition record contains the direct URL, UTC download time, checksum,
and scientific metadata. Cite Barker et al. (2021) when using this model.
[Acquisition record](research/documentation/lola_site04.json) · [Barker et al.](https://doi.org/10.1016/j.pss.2020.105119)

Other intended sources include LOLA uncertainty products, LROC imagery and
Chandrayaan-1 Moon Mineralogy Mapper (M³) Level 2 reflectance products.

### Inspect the Site04 elevation model

From the repository root, use the existing Python 3.15.2 environment with
Rasterio 1.5.2 and NumPy 2.5.5. The script verifies the acquisition checksum,
opens the GeoTIFF read-only, and regenerates the inspection record.

```powershell
& '.\.venv-lunar-315\Scripts\python.exe' '.\python\inspect_lola_site04.py'
```

All 10,240,000 cells are valid and finite. Heights range from −2,847.877 to
1,805.073 m, with a cell mean of 245.344 m and population standard deviation
of 1,246.316 m. The 16 × 16 km footprint includes the lunar south pole and
reaches 89.423127°S at its northmost corner. The record includes the affine
transform, cell centres, bounding coordinates, array sizes, and dataset and
band tags. [Full inspection results](research/documentation/lola_site04_inspection.json)

The projected grid and pixel centres agree with NASA's documentation. The
file labels its datum `unknown` and leaves the elevation band unit unset.
NASA identifies the frame as MOON_ME (DE421) and gives heights in metres
relative to the 1,737.4 km lunar reference sphere. The authors interpolated
gaps between laser returns. A valid cell can therefore represent an estimated
height, and its 5 m spacing alone does not establish 5 m resolving power.
[NASA product documentation](https://pgda.gsfc.nasa.gov/products/78) ·
[Barker et al.](https://doi.org/10.1016/j.pss.2020.105119) ·
[NASA lunar reference sphere](https://svs.gsfc.nasa.gov/4720/)

## Load a DEM in Python

From the repository root, use the `PYTHONPATH` and interpreter from the
separate Python 3.15.2 build above. The following Python example reads Site04.

```python
from lunar_surface_mapping.raster import load_dem

dem = load_dem("data/raw/lola/Site04_final_adj_5mpp_surf.tif")
row, col = 100, 200
if dem.valid_mask[row, col]:
    elevation = dem.elevation[row, col]
    x, y = dem.transform * (col + 0.5, row + 0.5)
```

`load_dem(path: str | Path) -> RasterDEM` reads a local file and closes it
before returning. The caller selects a DEM with the appropriate scientific
provenance. All returned spatial coordinates use the source CRS.

| Fields | Meaning |
|---|---|
| `elevation`, `valid_mask` | Two arrays of shape `(height, width)`. Elevation retains the stored dtype and sample values, including invalid samples. A `True` mask cell is finite, passes the raster mask and differs from declared NoData. |
| `width`, `height`, `transform`, `crs`, `bounds`, `pixel_size` | Grid dimensions, Rasterio affine and CRS, outer bounds in left/bottom/right/top order, and pixel width and height in source coordinate units. The affine maps column/row corners and preserves rotation. |
| `nodata`, `unit`, `scale`, `offset`, `description` | Source band metadata. Missing CRS, NoData, unit or description remains `None`. Callers can explicitly apply `stored * scale + offset` when a physical-unit conversion is required. |
| `dataset_tags`, `band_tags` | Tag dictionaries keyed by metadata domain. Use `""` for the default domain. Site04's frame name and vertical units come from the separate acquisition record. |
| `block_shape`, `compression`, `mask_flags`, `color_interpretation`, `overviews` | Storage and band metadata reported by Rasterio. |

The reader accepts one real-valued band and requires an affine geotransform.
A missing file raises `FileNotFoundError`. A corrupt file or another format
raises `rasterio.errors.RasterioIOError`. Unsupported band counts, complex
samples and missing or GCP/RPC-only affine georeferencing raise `ValueError`.
The validity mask also checks a declared finite sentinel when a separate GDAL
mask overrides the NoData mask. [Rasterio mask conventions](https://rasterio.readthedocs.io/en/stable/topics/masks.html)

For **N = width × height** cells and fixed metadata size, loading takes
**O(N) time and O(N) space**. The returned arrays use exactly
`N × (source item size + 1)` bytes of sample and mask storage. For Site04 this
is 51,200,000 bytes (48.83 MiB). Where needed, reading the GDAL mask uses a
temporary byte per cell. These figures exclude metadata and GDAL's I/O cache.

To run the tests from PowerShell after configuring the separate build:

```powershell
$env:PYTHONPATH = (Resolve-Path 'cmake-build-py315/python').Path
& '.\.venv-lunar-315\Scripts\python.exe' -m pytest -q tests
ctest --test-dir cmake-build-py315 -C Release --output-on-failure
ctest --test-dir build -C Release --output-on-failure
```

## Compute elevation statistics

Pass the 2D `elevation` (`float32` or `float64`) and `valid_mask` (`bool`)
arrays from `load_dem()` directly to `elevation_statistics()`:

```python
from lunar_surface_mapping import elevation_statistics
from lunar_surface_mapping.raster import load_dem

dem = load_dem("data/raw/lola/Site04_final_adj_5mpp_surf.tif")
stats = elevation_statistics(dem.elevation, dem.valid_mask)
```

`elevation_statistics(elevation, valid_mask) -> ElevationStatistics` reads
strided, Fortran-ordered, reversed, unaligned, read-only, and non-native
endian buffers in place without copying `float32` samples into `float64`. Cells
where `valid_mask` is `False` or the sample is non-finite (`NaN`, `±inf`) are
excluded.

| Field | Meaning |
|---|---|
| `valid_count` | Count of mask-valid, finite cells (`int`). |
| `minimum`, `maximum`, `range` | Minimum, maximum, and `maximum - minimum` over valid finite cells. |
| `mean` | Mean computed with a double-precision compensated Welford accumulator. |
| `variance`, `standard_deviation` | Population variance (`m2 / valid_count`) and standard deviation. |

Empty 2D arrays and arrays with zero valid finite cells return
`valid_count == 0` and `NaN` for all six floating-point fields. Mismatched
shapes or non-2D arrays raise `ValueError`; unsupported dtypes or non-array
inputs raise `TypeError`; float64 accumulation overflow raises `OverflowError`.

For **N = height × width** cells, the C++23 kernel runs in **O(N) time and
O(1) auxiliary space** (releasing the GIL during the grid scan). On Site04
(`3200 × 3200` `float32`, `10,240,000` valid cells):

| Metric | C++23 `elevation_statistics` | Inspection record / NumPy `float64` |
|---|---:|---:|
| Valid cells | 10,240,000 | 10,240,000 |
| Minimum elevation | −2,847.877197 m | −2,847.877197 m |
| Maximum elevation | 1,805.072632 m | 1,805.072632 m |
| Mean elevation | 245.343792 m | 245.343792 m |
| Population variance | 1,553,304.240250 m² | 1,553,304.240250 m² (rel. diff. `4.20e-14`) |
| Population std. dev. | 1,246.316268 m | 1,246.316268 m (rel. diff. `2.10e-14`) |
| Elevation range | 4,652.949829 m | 4,652.949829 m |
| Median execution time (5 runs, Python 3.15.2) | 172.46 ms | 254.91 ms |
| Python traced peak memory | 298 B (0.29 KiB) | 78.19 MiB (117.25 MiB when masking; 78.13 MiB for `sum_array`) |

Step 07 verification passed all 57 pytest cases on both Python 3.15.2 and
Python 3.12.10 (34 elevation statistics cases, 19 raster cases, and 4
`sum_array` cases) and passed both CTest builds (1/1 each). The Site04 cases
run when the GeoTIFF is present and skip when it is absent.

## Compute terrain gradients

Compute first-order elevation derivatives **relative to projected coordinates**
(metres) from an unrotated, north-up `RasterDEM` or matching 2D arrays:

```python
from lunar_surface_mapping import terrain_gradient
from lunar_surface_mapping.raster import load_dem

dem = load_dem("data/raw/lola/Site04_final_adj_5mpp_surf.tif")
grad = terrain_gradient(dem)
# Or directly from arrays and spacings (dx, dy) in metres:
grad = terrain_gradient(dem.elevation, dem.valid_mask, dx=5.0, dy=5.0)
```

For interior cells on north-up grids where columns increase toward `+X` (east)
and rows increase toward `-Y` (south), `terrain_gradient()` evaluates central
finite differences in `float64` arithmetic without converting `float32` input
buffers to `float64`:

```text
dz/dx = (z_E - z_W) / (2 * dx) = (z[row, col + 1] - z[row, col - 1]) / (2 * dx)
dz/dy = (z_N - z_S) / (2 * dy) = (z[row - 1, col] - z[row + 1, col]) / (2 * dy)
```

| Field | Meaning |
|---|---|
| `dz_dx` | Projected X-derivative (`float64`, dimensionless m/m; `NaN` where invalid). |
| `dz_dy` | Projected Y-derivative (`float64`, dimensionless m/m; `NaN` where invalid). |
| `valid_mask` | Boolean output mask (`True` only when center and all 4 cardinal neighbors are mask-valid and finite). |

Boundary cells, grids smaller than `3 × 3` (including empty 2D grids), and
cells whose center or any cardinal neighbor is masked out or non-finite are
marked `False` with `NaN` gradients. When passed a `RasterDEM`,
`terrain_gradient()` explicitly rejects missing or non-projected coordinate
reference systems, non-metre horizontal CRS units, rotated/sheared/south-up/west-flipped
transforms, and non-identity elevation scaling (`scale != 1.0`). Mismatched or
non-2D shapes and non-positive or non-finite pixel spacings raise `ValueError`;
unsupported dtypes or invalid arguments raise `TypeError`; genuine `float64`
overflow raises `OverflowError`.

For **N = height × width** cells, the native kernel runs in **O(N) time and
O(1) auxiliary space** (excluding the three allocated output arrays totaling
`17 × N` bytes, or `166.02 MiB` for Site04). On Site04 (`3200 × 3200` `float32`,
`dx = dy = 5.0` m):

| Metric | Value |
|---|---|
| Valid interior cells | 10,227,204 (`3,198 × 3,198`) |
| Invalid boundary cells | 12,796 |
| `dz/dx` min / max / mean / pop. std. dev. | −2.633717 / 2.174103 / −0.177927 / 0.294018 (m/m) |
| `dz/dy` min / max / mean / pop. std. dev. | −2.483463 / 2.344836 / −0.042732 / 0.274599 (m/m) |
| Max abs. diff. vs `float64` NumPy central differences | `0.000e+00` (`dz/dx`), `0.000e+00` (`dz/dy`) |
| Median execution time (5 runs, Python 3.15.2) | 315.10 ms (NumPy reference: 591.14 ms) |
| Python traced peak memory (`tracemalloc`) | 166.02 MiB (`174,080,490` B; NumPy reference: 497.74 MiB) |

Note that `terrain_gradient()` yields projected coordinate derivatives `dz/dx`
and `dz/dy` only (not slope angle, aspect, or roughness) and assumes valid
Site04 surface samples have no separate uncertainty mask separating direct LOLA
laser returns from interpolated grid cells.

Step 08 verification passed all 123 pytest cases on both Python 3.15.2 and
Python 3.12.10 (66 terrain gradient cases, 34 elevation statistics cases, 19
raster cases, and 4 `sum_array` cases) and passed both CTest builds (1/1 each).

## Compute terrain slope

Compute slope angle in degrees (`[0, 90]`) by reusing previously computed
projected-coordinate gradients from `terrain_gradient()`:

```python
from lunar_surface_mapping import terrain_gradient, terrain_slope
from lunar_surface_mapping.raster import load_dem

dem = load_dem("data/raw/lola/Site04_final_adj_5mpp_surf.tif")
grad = terrain_gradient(dem)
slope_result = terrain_slope(grad)
# Or directly from matching 2D float32/float64 gradient arrays and bool mask:
slope_result = terrain_slope(grad.dz_dx, grad.dz_dy, grad.valid_mask)
```

For each cell where `valid_mask` is `True` and both `dz_dx` and `dz_dy` are
finite, `terrain_slope()` evaluates the double-precision angle in degrees:

```text
slope = min(90.0, atan(hypot(dz_dx, dz_dy)) * 180 / pi)
```

| Field | Meaning |
|---|---|
| `slope` | Terrain slope angle in degrees (`float64`, `[0, 90]`; `NaN` where invalid). |
| `valid_mask` | Boolean output mask (`True` only when input `valid_mask` is `True` and both gradients are finite). |

**Algorithm and numerical decisions.** The C++23 kernel reads `dz_dx` and
`dz_dy` (`float32` or `float64`, including mixed dtypes and non-contiguous,
unaligned, read-only, or non-native endian views) directly through `GridView`
and `.noconvert()` pybind11 parameters without copying input buffers, releasing
the GIL during the grid scan. Using `std::hypot` avoids intermediate `dx^2 + dy^2`
overflow on extreme finite gradients and prevents false underflow to `0.0` on
sub-`1e-160` gradients, while `std::min(90.0, ...)` preserves `[0, 90]` bounds
against floating-point rounding near `90°`. Invalid or non-finite gradient cells
propagate as `valid_mask == False` with `NaN` output. Mismatched or non-2D
shapes raise `ValueError`; unsupported dtypes or invalid call signatures raise
`TypeError`.

**Complexity analysis.** For **N = height × width** cells, the kernel executes
in **O(N) time and O(1) auxiliary space** (excluding the two returned output
arrays totaling `9 × N` bytes, or `92,160,000` bytes / `87.89 MiB` for Site04).

**Site04 slope results and benchmarks** (`3200 × 3200`, `10,227,204` valid
interior cells, `12,796` invalid boundary cells, Python 3.15.2):

| Metric | Value |
|---|---|
| Valid / invalid slope cells | 10,227,204 / 12,796 |
| Minimum / maximum slope | 0.005935° / 69.647223° |
| Mean / population std. dev. | 20.671006° / 10.101631° |
| Percentiles (P5 / P25 / P50 / P75 / P90 / P95 / P99) | 5.1774° / 11.6352° / 20.5684° / 30.2929° / 33.1644° / 34.5608° / 37.3553° |
| Max abs. / rel. diff. vs `float64` NumPy | `0.000e+00` deg / `0.000e+00` |
| Median execution time (5 runs) | 476.47 ms (NumPy reference: 596.81 ms) |
| Python traced allocations (`tracemalloc`) | 87.89 MiB peak (`92,160,475` B; NumPy peak: 322.07 MiB) |
| Process memory delta (`WorkingSet` / `PeakWS` / `Private`) | +87.93 / +87.93 / +88.07 MiB (NumPy: +166.19 / +322.24 / +166.35 MiB) |

**Scientific limitations.** Slope is derived from first-order central-difference
gradients computed in projected coordinates (`dz_dx`, `dz_dy` in metres) and
from the interpolated LOLA Site04 DEM surface; it excludes boundary/neighbor-invalid
cells, omits aspect and surface roughness, does not separate interpolated DEM
pixels from direct laser returns, and does not incorporate map-projection scale
distortion (negligible near the south pole across the `16 × 16 km` Site04 grid,
but non-zero for arbitrary projected extents).

Step 09 verification passed all 154 pytest cases on both Python 3.15.2 and
Python 3.12.10 (31 terrain slope cases, 66 terrain gradient cases, 34 elevation
statistics cases, 19 raster cases, and 4 `sum_array` cases) and passed both
CTest builds (1/1 each).

## Compute terrain aspect

Compute downhill terrain direction in degrees (`[0, 360)`) relative to
projected grid axes by reusing previously computed `terrain_gradient()` results:

```python
from lunar_surface_mapping import terrain_aspect, terrain_gradient
from lunar_surface_mapping.raster import load_dem

dem = load_dem("data/raw/lola/Site04_final_adj_5mpp_surf.tif")
grad = terrain_gradient(dem)
aspect_result = terrain_aspect(grad)
# Or directly from matching 2D float32/float64 gradient arrays and bool mask:
aspect_result = terrain_aspect(grad.dz_dx, grad.dz_dy, grad.valid_mask)
```

**Mathematical formulation and coordinate convention.** Aspect follows the
projected grid bearing convention **`0° = +Y`, `90° = +X`, `180° = −Y`,
`270° = −X`**, representing the downhill direction **relative to projected grid
axes, not true geographic north**:

```text
aspect = (atan2(-dz_dx, -dz_dy) * 180 / pi) mod 360  in  [0, 360)
```

| Field | Meaning |
|---|---|
| `aspect` | Projected downhill bearing in degrees (`float64`, `[0, 360)`; `NaN` where flat or invalid). |
| `valid_mask` | Boolean output mask (`True` only when input `valid_mask` is `True`, both gradients are finite, and terrain is non-flat). |

**Flat-cell treatment and numerical details.** Exactly flat cells
(`dz_dx == 0.0` and `dz_dy == 0.0`, including any `±0.0` combinations), invalid
input cells, and non-finite gradients (`NaN`, `±inf`) yield `valid_mask == False`
and `NaN` aspect. Signed `-0.0` angles and tiny negative angles whose `+ 360.0`
wrap rounds to `360.0` in IEEE-754 `float64` are canonicalized to `+0.0` so
every valid angle satisfies `0.0 <= aspect < 360.0` without negative zero. The
kernel supports `float32`, `float64`, and mixed-dtype inputs and arbitrary
non-contiguous views in place via `GridView` and `.noconvert()`, releasing the
GIL during the scan. Mismatched or non-2D shapes raise `ValueError`; unsupported
dtypes or invalid call signatures raise `TypeError`.

**Complexity analysis.** For **N = height × width** cells, the native kernel
runs in **O(N) time and O(1) auxiliary space** (excluding the two returned
output arrays totaling `9 × N` bytes, or `92,160,000` bytes / `87.89 MiB` for
Site04).

**Site04 aspect results and benchmarks** (`3200 × 3200`, `10,227,204` valid
interior cells, `12,796` invalid boundary cells, `0` flat cells, Python 3.15.2):

| Projected sector (center) | Valid cell count | Share |
|---|---:|---:|
| `+Y` (`0°`, `[337.5°, 22.5°)`) | 1,191,406 | 11.649% |
| `+X,+Y` (`45°`, `[22.5°, 67.5°)`) | 2,067,782 | 20.218% |
| `+X` (`90°`, `[67.5°, 112.5°)`) | 2,145,593 | 20.979% |
| `+X,−Y` (`135°`, `[112.5°, 157.5°)`) | 1,643,358 | 16.068% |
| `−Y` (`180°`, `[157.5°, 202.5°)`) | 725,217 | 7.091% |
| `−X,−Y` (`225°`, `[202.5°, 247.5°)`) | 350,452 | 3.427% |
| `−X` (`270°`, `[247.5°, 292.5°)`) | 655,223 | 6.407% |
| `−X,+Y` (`315°`, `[292.5°, 337.5°)`) | 1,448,173 | 14.160% |

- **Circular mean direction (projected grid bearing)**: `62.4841°` (mean
  resultant length `R_bar = 0.319897`, indicating moderate concentration toward
  the `+X` / `+X,+Y` grid quadrant with broad dispersion across the rim).
- **Numerical accuracy vs independent `float64` NumPy**: `0.000e+00°` maximum
  circular angular difference across all `10,227,204` valid cells.
- **Execution time (5 runs)**: median `616.87 ms` (`533.32–664.50 ms`) vs NumPy
  `1,344.28 ms` (`1,162.01–1,671.91 ms`).
- **Memory consumption**: Python-traced (`tracemalloc`) `87.89 MiB` peak
  (`92,160,475` B) vs NumPy `341.49 MiB` peak (`358,083,028` B); Windows process
  deltas `+87.94 / +87.94 / +88.07 MiB` (`WorkingSet` / `PeakWS` / `Private`) vs
  NumPy `+175.87 / +341.68 / +176.05 MiB`.

**Scientific limitations.** Aspect gives downhill direction strictly **relative
to projected grid axes, not true geographic north**, and is unsuitable for
solar illumination modeling or direct geographic compass bearings without
spherical/polar convergence transformation (especially at Site04, which encloses
the lunar south pole where all meridians meet). Aspect values also inherit
interpolation and central-difference smoothing from the gridded LOLA DEM and omit
surface roughness.

Step 10 verification passed all 191 pytest cases on both Python 3.15.2 and
Python 3.12.10 (37 terrain aspect cases, 31 terrain slope cases, 66 terrain
gradient cases, 34 elevation statistics cases, 19 raster cases, and 4
`sum_array` cases) and passed both CTest builds (1/1 each).

## Compute surface roughness

Compute local detrended root-mean-square roughness in metres over a fixed
`3 × 3` neighbourhood from an unrotated, north-up projected `RasterDEM` or
matching 2D arrays:

```python
from lunar_surface_mapping import surface_roughness
from lunar_surface_mapping.raster import load_dem

dem = load_dem("data/raw/lola/Site04_final_adj_5mpp_surf.tif")
rough = surface_roughness(dem)
# Or directly from 2D float32/float64 elevation, bool mask, and spacings (dx, dy) in metres:
rough = surface_roughness(dem.elevation, dem.valid_mask, dx=5.0, dy=5.0)
```

| Field | Meaning |
|---|---|
| `roughness` | Detrended `3 × 3` RMS roughness in metres (`float64`, `>= 0`; `NaN` where invalid). |
| `valid_mask` | Boolean output mask (`True` only when all 9 cells in the `3 × 3` window are mask-valid and finite). |

**Mathematical derivation and assumptions.** On a regular rectangular `3 × 3`
grid with local horizontal coordinates `x_j = j * dx` and `y_i = -i * dy` for
`i, j in {-1, 0, 1}` around the center cell, the plane basis `{1, x_j, y_i}`
is mutually orthogonal (`sum(x_j) = sum(y_i) = sum(x_j * y_i) = 0`). The
least-squares plane fit `z_hat = c0 + a*x + b*y` therefore decouples analytically
into the window mean and independent row/column slope projections, and `dx` and
`dy` cancel out of the fitted elevation offsets:

```text
d_{i,j} = z_{i,j} - z_{0,0}
alpha_x = sum_{i=-1}^{1} (d_{i,+1} - d_{i,-1}) / 6
alpha_y = sum_{j=-1}^{1} (d_{-1,j} - d_{+1,j}) / 6
r_{i,j} = (d_{i,j} - mean(d)) - j * alpha_x + i * alpha_y
roughness = sqrt(sum(r_{i,j}^2) / 9)
```

Subtracting the center sample `z_{0,0}` first preserves precision under large
constant elevation offsets (such as `1e12` m), while a scaled fallback avoids
intermediate squaring overflow or underflow on extreme finite inputs. Boundary
cells, grids smaller than `3 × 3` (including empty 2D grids), and windows with
any masked or non-finite cell are marked `False` with `NaN`. `RasterDEM` calls
reject missing/non-projected CRSes, non-metre horizontal CRS units, rotated or
non-north-up affine transforms, and non-identity elevation scaling (`scale != 1.0`).

**Complexity analysis.** For **N = height × width** cells, the fixed `3 × 3`
kernel runs in **O(N) time and O(1) auxiliary space** (excluding the two
returned output arrays totaling `9 × N` bytes, or `92,160,000` bytes /
`87.89 MiB` for Site04).

**Site04 roughness results and benchmarks** (`3200 × 3200`, `10,227,204` valid
interior cells, `12,796` invalid boundary cells, `5 m` grid spacing, Python 3.15.2):

| Metric | Value |
|---|---|
| Valid / invalid roughness cells | 10,227,204 / 12,796 |
| Minimum / maximum roughness | 0.000250 m / 4.873306 m |
| Mean / population std. dev. | 0.095322 m / 0.104074 m |
| Percentiles (P5 / P25 / P50 / P75 / P90 / P95 / P99) | 0.011990 / 0.033022 / 0.064470 / 0.121150 / 0.206726 / 0.279531 / 0.479418 m |
| Max abs. / rel. diff. vs `float64` NumPy | `0.000e+00` m / `0.000e+00` |
| Median execution time (5 runs) | 1,631.78 ms (vectorized NumPy: 5,099.13 ms) |
| Python traced allocations (`tracemalloc`) | 87.90 MiB peak (`92,172,134` B; NumPy peak: 1,433.98 MiB) |
| Process memory delta (`WorkingSet` / `PeakWS` / `Private`) | +88.30 / +47.22 / +88.12 MiB (NumPy: +1,216.14 / +1,383.61 / +1,358.69 MiB) |

**Scale interpretation and scientific limitations.** A `3 × 3` neighbourhood on a
`5 m` DEM measures elevation irregularity relative to a planar trend across a
`10 m` center-to-center baseline (`15 m × 15 m` footprint). It therefore
captures gridded surface curvature/undulation at `~10–15 m` wavelengths only.
Because the Site04 LOLA DEM omits meter-scale rocks and interpolates gaps
between laser altimetry returns, DEM-derived roughness **must not** be
interpreted as direct detection of individual boulders or small-scale rover
surface hazards.

Step 11 verification passed all 252 pytest cases on both Python 3.15.2 and
Python 3.12.10 (61 surface roughness cases, 37 terrain aspect cases, 31 terrain
slope cases, 66 terrain gradient cases, 34 elevation statistics cases, 19 raster
cases, and 4 `sum_array` cases) and passed both CTest builds (1/1 each).

## Generate scientific outputs and visualizations

Run the reproducible headless pipeline (Agg Matplotlib backend; no interactive
display required) to compute all terrain products for Site04, export and verify
georeferenced GeoTIFFs, render maps and plots, and write the JSON statistical
report:

```powershell
$env:PYTHONPATH = (Resolve-Path 'cmake-build-py315/python').Path
& '.\.venv-lunar-315\Scripts\python.exe' '.\python\generate_site04_outputs.py'
```

Or programmatically via `lunar_surface_mapping.visualization.generate_terrain_outputs()`:

```python
from lunar_surface_mapping.visualization import generate_terrain_outputs

products = generate_terrain_outputs("data/raw/lola/Site04_final_adj_5mpp_surf.tif")
```

### Generated outputs (gitignored)

- **Maps (`outputs/maps/`)**:
  - `site04_elevation_map.png` (`viridis`, metres)
  - `site04_slope_map.png` (`inferno`, degrees `[0, 90]`)
  - `site04_aspect_map.png` (cyclic `hsv`, projected grid bearing `[0, 360)`, undefined/invalid cells in `#525252`)
  - `site04_roughness_map.png` (`magma`, detrended `3 × 3` RMS in metres, clipped at P99 for visual contrast)
  - `site04_terrain_overview.png` (combined four-panel figure)
- **Statistical plots (`outputs/plots/`)**:
  - `site04_elevation_histogram.png`
  - `site04_slope_histogram.png`
  - `site04_roughness_histogram.png` (log-count Y axis)
  - `site04_aspect_circular_plot.png` (polar rose diagram aligned to projected `+Y = 0°`, `+X = 90°`)
- **Georeferenced GeoTIFFs (`data/processed/`)** (`float64`, `NaN` NoData, `DEFLATE` tiled `256 × 256`, verified byte-for-byte via `load_dem()` read-back):
  - `site04_dz_dx.tif` (`m/m`), `site04_dz_dy.tif` (`m/m`), `site04_slope_deg.tif` (`degree`), `site04_aspect_deg.tif` (`degree`), `site04_roughness_m.tif` (`metre`)
- **Machine-readable report (`outputs/statistics/`)**:
  - `site04_terrain_analysis.json` (provenance, spatial metadata, algorithm parameters, layer statistics and percentiles, circular aspect summary, GeoTIFF read-back checks, timings, limitations, and software versions)

To inspect the generated outputs from PowerShell:

```powershell
Start-Process .\outputs\maps\site04_terrain_overview.png
Start-Process .\outputs\plots\site04_aspect_circular_plot.png
Get-Content .\outputs\statistics\site04_terrain_analysis.json
Get-ChildItem .\outputs\maps, .\outputs\plots, .\outputs\statistics, .\data\processed
```

### Runtime, memory, and limitations

On Site04 (`3200 × 3200`, Python 3.15.2), `generate_site04_outputs.py`
completed end-to-end in **98.39 s** (load and native compute stages totaled `3.61 s`:
load `0.36 s`, statistics `0.17 s`, gradient `0.32 s`, slope `0.46 s`, aspect
`0.79 s`, roughness `1.52 s`; statistics aggregation `4.15 s`, 5 maps `28.63 s`,
4 plots `11.28 s`, and exporting + reading back 5 compressed `float64` GeoTIFFs
`50.63 s`). Python-traced allocations (`tracemalloc`) measured `677.48 MiB`
current / `931.18 MiB` peak across all retained arrays and GeoTIFF I/O buffers.

In the reproducible benchmark suite (`python/benchmark_engine01.py`, `1` warm-up +
`5` repetitions):

- **Compute-only `Site04` pipeline (`site04_compute_pipeline`):** `3.234 s`
  median (`3.167 Mcells/s`), `478.52 MiB` traced peak.
- **C++23 vs NumPy on `Site04` (`3200 × 3200`):** `elevation_statistics` `0.159 s`
  vs `0.292 s` (`1.84x`), `terrain_gradient` `0.283 s` vs `0.391 s` (`1.38x`),
  `terrain_slope` `0.437 s` vs `0.503 s` (`1.15x`), `terrain_aspect` `0.503 s`
  vs `0.903 s` (`1.80x`), and `surface_roughness` `1.392 s` vs `4.327 s`
  (`3.11x`, reducing peak Python-traced buffer allocations from `1,433.98 MiB`
  to `87.89 MiB`).
- **Isolated full output pipeline (`site04_output_pipeline`):** `89.352 s`,
  `931.19 MiB` traced peak, process `WorkingSet` `27.94 -> 790.82 MiB` and
  `PrivateUsage` `430.56 -> 1,200.66 MiB`.

See
[engine01_validation_and_benchmarks.md](research/documentation/engine01_validation_and_benchmarks.md)
for the full analytical error tables, geospatial and downsampling audit,
`256 × 256` to `3200 × 3200` scalability results, and all nine recorded
scientific and technical limitations.

Scientific limitations recorded in the report and visualizations:

- The elevation dataset contains interpolated LOLA observations that cannot be separated from direct laser returns in the single elevation band.
- Slope and aspect are relative to projected horizontal coordinates (`MOON_ME` South Polar Stereographic in metres).
- Aspect does not represent true geographic bearings.
- Roughness represents detrended RMS residuals within a fixed `3 × 3` neighbourhood (`10 m` center-to-center baseline / `15 m × 15 m` footprint).
- None of these outputs independently establishes landing safety or detects individual boulders.

Step 13 verification passed all 261 pytest cases on both Python 3.15.2 and
Python 3.12.10 (5 integrated validation cases plus all 256 existing engine,
raster, and visualization cases).

## Integrated validation and benchmarking

Run the reproducible validation and performance benchmark suite (writes
gitignored `outputs/statistics/engine01_benchmark_results.json`):

```powershell
$env:PYTHONPATH = (Resolve-Path 'cmake-build-py315/python').Path
& '.\.venv-lunar-315\Scripts\python.exe' '.\python\benchmark_engine01.py'
```

## Quality assurance checkpoint

The independent Engine 01 QA and bug-testing audit resolved 6 confirmed
defects (`DEF-01`–`DEF-06` across `visualization.py`, `__init__.py`, and
`raster.py`), passed MSVC `/W4 /analyze` (`0` project C++ warnings) and
`/fsanitize=address` concurrency stress checks (`CPP_ASAN_STRESS_OK`), passed
`ruff` (`All checks passed!` on `python/lunar_surface_mapping` and
`tests/test_qa_engine01.py`), and verified **268 pytest cases** plus **1/1 CTest**
on both Python 3.15.2 and Python 3.12.10 with release verdict **PASS**. See
[engine01_qa_report.md](research/documentation/engine01_qa_report.md) and
[release_notes_v0.1.0.md](research/documentation/release_notes_v0.1.0.md).

## Interactive Engine Viewer (Step 01 — Application Foundation)

Start the locally hosted browser workstation (bound exclusively to
`127.0.0.1`, powered by Python's standard-library HTTP server, `lunar_surface_mapping`,
and HTML5/CSS/Vanilla JS without external CDN or framework dependencies):

```powershell
$env:PYTHONPATH = (Resolve-Path 'cmake-build-py315/python').Path
& '.\.venv-lunar-315\Scripts\python.exe' '.\python\launch_viewer.py'
```

Or on the Python 3.12 compatibility build:

```powershell
$env:PYTHONPATH = (Resolve-Path 'python').Path
& '.\.venv\Scripts\python.exe' '.\python\launch_viewer.py'
```

Then open in your local browser:

```text
http://127.0.0.1:8765/
```

Pass `--port <PORT>` to bind an alternate local port on `127.0.0.1`. Press
`Ctrl+C` in PowerShell to stop the server.

### Implemented Step 01 endpoints and scope

- `GET /`, `GET /static/styles.css`, `GET /static/app.js` — dark-neutral workstation frontend.
- `GET /api/health` — local server health check (`127.0.0.1`).
- `GET /api/engine-status` — live C++23 native extension import and `3 × 3` verification probe (`503` with diagnostic recovery payload when unavailable).
- `GET /api/dataset-info` — live `Site04` metadata loaded via `load_dem()`, NASA acquisition provenance, and live C++23 `elevation_statistics()` summary (`404`/`500` when missing or unreadable).
- `GET /api/preview/site04-elevation` — serves the previously generated static preview PNG (`outputs/maps/site04_elevation_preview.png`, `404` when absent). Arbitrary filesystem paths and repository listings are blocked.

In Step 01, the viewport shows only the previously generated static elevation preview; interactive map pan/zoom controls, live layer switching, live slope/aspect/roughness computation, 3D rendering, and Engine 02–04 capabilities are disabled until subsequent steps.
