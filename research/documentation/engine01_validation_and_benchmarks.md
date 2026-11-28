# Engine 01 — Integrated Scientific Validation and Benchmarking Report

**Scope:** Step 13 validation, geospatial audit, system integration checks, and performance/scalability benchmarking of **Engine 01 (Lunar Terrain Processing Engine)**.  
**Machine-readable artifacts (gitignored):**
- `outputs/statistics/engine01_benchmark_results.json`
- `outputs/statistics/site04_terrain_analysis.json`

---

## 1. Environment, Hardware, and Build Configuration

| Component | Observed Value |
| --- | --- |
| Operating system | `Windows-11-10.0.26300-SP0` (`AMD64`) |
| Processor | `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` (`12` logical CPUs) |
| Physical RAM | `7.34 GiB` |
| C++ compiler / ABI | MSVC `19.52.37029.0` (Visual Studio 18 2026 Build Tools, `x64`) |
| C++ standard & Release flags | `/std:c++23` (`/O2 /Ob2 /DNDEBUG`), CMake `4.4.4`, `pybind11 3.1.0` |
| Primary Python environment | Python `3.15.2` (`.venv-lunar-315`) |
| Compatibility Python environment | Python `3.12.10` (`.venv`) |
| Core Python/geospatial stack | `NumPy 2.5.5`, `Rasterio 1.5.2`, `GDAL 3.12.2`, `PROJ 9.7.1`, `Matplotlib 3.11.2`, `pytest 8.4.2` |
| Execution model | Single-threaded C++23 kernels over strided `GridView<T>` with GIL released (`py::gil_scoped_release`), `double`-precision accumulation |

> **Hardware query note:** `Get-CimInstance Win32_Processor` is blocked by sandbox CIM access controls, so `benchmark_engine01.py` records the fallback processor identifier from `platform.processor()`.

---

## 2. Computational Validation Methodology and Accuracy

### Numerical Accuracy vs Physical DEM Accuracy

Validation separates two distinct concepts:
1. **Numerical implementation accuracy:** How closely `elevation_statistics`, `terrain_gradient`, `terrain_slope`, `terrain_aspect`, and `surface_roughness` reproduce exact analytical formulas on discrete digital grids for both `float32` (32-bit storage precision) and `float64` (full 64-bit IEEE precision).
2. **Physical DEM accuracy:** How faithfully the `Site04` LOLA dataset represents true lunar microtopography given laser altimetry measurement uncertainty, cross-track gap interpolation, discrete `5 m` pixel sampling (`10 m` central-difference baseline), and South Polar Stereographic projection geometry.

### Analytical and Synthetic Test Cases

Verified automatically in `tests/test_validation_engine01.py` and measured quantitatively in `python/benchmark_engine01.py` (`25 × 31` grid, unequal pixel spacing `dx = 4.0 m`, `dy = 6.0 m`, projected bounds `x ∈ [-100, 24] m`, `y ∈ [14, 200] m`):

| Surface Case | Module / Quantity | `float32` Input Error | `float64` Input Error | Reference Expectation |
| --- | --- | --- | --- | --- |
| **Constant surface** (`z = -850.5 m`, `20 × 24`) | Stats (`mean`, `var`), `dz/dx`, `dz/dy`, `slope`, `roughness`, `aspect` mask | Exact (`0` diff; `aspect` `valid_mask = False`) | Exact (`0` diff; `aspect` `valid_mask = False`) | `mean=-850.5`, `var=0`, gradients/slope/roughness `=0`, aspect undefined |
| **Inclined plane** (`z = 0.35x - 0.25y + 120`) | `dz/dx` max abs err | `5.722e-7 m/m` | `1.443e-15 m/m` | `0.35 m/m` |
| **Inclined plane** | `dz/dy` max abs err | `3.179e-7 m/m` | `6.106e-16 m/m` | `-0.25 m/m` |
| **Inclined plane** | `slope` max abs err | `3.145e-5°` | `5.684e-14°` | `atan(hypot(0.35, -0.25)) * 180 / pi` |
| **Inclined plane** | `aspect` max circular err | `7.876e-5°` | `1.137e-13°` | `(atan2(-0.35, 0.25) * 180 / pi) mod 360` |
| **Inclined plane** | `roughness` max abs err | `1.798e-6 m` | `3.327e-15 m` | `0.0 m` (zero residual to planar fit) |
| **Parabolic surface** (`0.004x^2 - 0.002y^2 + 0.001xy`) | `dz/dx` max abs err | `7.629e-7 m/m` | `2.720e-15 m/m` | `0.008x + 0.001y` |
| **Parabolic surface** | `dz/dy` max abs err | `5.798e-7 m/m` | `1.443e-15 m/m` | `-0.004y + 0.001x` |
| **Parabolic surface** | `slope` max abs err | `2.033e-5°` | `7.816e-14°` | Exact analytical slope on interior |
| **Parabolic surface** | `aspect` max circular err | `5.608e-5°` | `1.705e-13°` | Exact projected downhill bearing |
| **Parabolic surface** | `roughness` max abs err | `2.144e-6 m` | `4.240e-15 m` | Analytical constant `3 × 3` OLS residual RMS (`~0.16575 m` for `dx=4, dy=6`) |
| **Centre peak spike** (`+15.0 m` on `7 × 7` zero grid) | `surface_roughness[3, 3]` | `0.0 m` abs (`0.0` rel) | `0.0 m` abs (`0.0` rel) | `sqrt(8) / 9 * 15.0 m` (`4.714045207910317 m`) |
| **Peak + depression + invalid cell** (`+12 m`, `-9 m`, mask `(5,1)=False`) | `surface_roughness` & validity | Passes (`1e-6` rel tol; `(4,2)` masked `False`) | Passes (`1e-13` rel tol; `(4,2)` masked `False`) | Analytical spike RMS; invalid `3 × 3` neighbor excluded |

Additional irregular synthetic terrain validation covers:
- **Multi-frequency undulating surface with missing-data mask** (`0.15x - 0.08y + 40 sin(x/120) cos(y/120)`, `mask[::128, ::128] = False`) across `256 × 256` to `3200 × 3200`.
- **Reproducible GeoTIFF round-trip surface** (`0.3x - 0.2y + 5 sin(x/15)`, `tests/test_validation_engine01.py`) verifying bit-exact repeatability across independent `generate_terrain_outputs()` runs.

`float64` errors stay at `10^-16` to `10^-13` (double-precision machine epsilon), while `float32` errors reflect only the 24-bit mantissa quantization of input elevation values prior to `double` kernel evaluation.

---

## 3. Geospatial, Metadata, and Downsampling Validation

### Dataset Provenance and Integrity (`Site04`)

- **File:** `data/raw/lola/Site04_final_adj_5mpp_surf.tif`
- **Byte count:** `40,980,806` bytes (matches NASA HTTP `Content-Length`)
- **SHA-256 checksum:** `38ff70dbdf2f066c2cfa94a646c3a59d653ce7f6b4528b15fc1b43ee397ce758` (verified unmodified before and after all validation and benchmark runs; tested by `test_declared_dependencies_and_site04_raw_integrity`)

### GeoTIFF-Encoded Metadata vs NASA Documentation

| Property | GeoTIFF Header / `RasterDEM` | NASA PGDA Product 78 Documentation |
| --- | --- | --- |
| Grid dimensions | `3200 × 3200` pixels (`10,240,000` cells), `1` band | `3200 × 3200`, `5 m` spacing |
| Elevation sample type & scaling | `float32`, `nodata = nan`, `scale = 1.0`, `offset = 0.0` | Adjusted height in metres, empty pixels interpolated |
| Spatial projection | WKT `Polar_Stereographic` (`lat_0 = -90`, `lon_0 = 0`, `FE = 0`, `FN = 0`, `UNIT["metre",1]`) | South Polar Stereographic, horizontal units metres |
| Reference body / frame | Sphere radius `1,737,400 m` (CRS datum/ellipse named `"unnamed"` in WKT) | `MOON_ME` reference frame, `DE421` ephemeris |
| Affine transform `(a, b, c, d, e, f)` | `(5.0, 0.0, -9000.0, 0.0, -5.0, 1000.0)` (north-up, unrotated, `5 m × 5 m`) | `5 m` grid (`16 km × 16 km`) |
| Projected bounds | `left = -9000.0`, `bottom = -15000.0`, `right = 7000.0`, `top = 1000.0` m | Rim of Shackleton Crater, lunar south pole |
| Pixel registration tag | `AREA_OR_POINT = Area` | README documents GMT pixel registration (pixel centres) |

> **Important distinction:** GeoTIFF tags alone do not carry `MOON_ME` or `DE421` identifiers in the WKT string; those datum semantics come from the NASA PGDA documentation (`research/documentation/lola_site04.json`). Likewise, the raw raster tag states `AREA_OR_POINT=Area` even though the NASA README describes GMT pixel-centre registration. Engine 01 keeps `dem.bounds` (`[-9.0, 7.0] km × [-15.0, 1.0] km`) consistent with the GeoTIFF affine transform throughout all exports and plots.

### Full-Resolution Derived Outputs vs Downsampled Visualizations

| Aspect | Full-Resolution Analytical GeoTIFFs (`data/processed/`) | Downsampled Display Figures (`outputs/maps/`) |
| --- | --- | --- |
| Resolution & geometry | Native `3200 × 3200` (`5.0 m` pixel spacing) | `1600 × 1600` (`2 × 2` block display at `10.0 m`) |
| Numeric dtype & valid cells | `float64`, `NaN` NoData, `DEFLATE` tiled `256 × 256`; `10,227,204` valid / `12,796` invalid (`3200*3200 - 3198*3198`) | Pooled display array with invalid `NaN` rendered in `#525252` (`Site04` overview & maps) |
| Downsampling rule | None (exact full-resolution data, verified bit-for-bit on read-back) | Conservative `all` validity mask (`False` if any sub-pixel is invalid); arithmetic block mean for scalar fields; circular `atan2(mean sin, mean cos)` block mean for cyclic `aspect`; `reduceat` fallback when shape is non-divisible |
| Alignment & extent | `[-9.0, 7.0] × [-15.0, 1.0] km` | Identical outer extent `[-9.0, 7.0] × [-15.0, 1.0] km`; all four perimeter invalid border blocks (`row 0`, `row -1`, `col 0`, `col -1`) remain visible |

### Site04 Terrain Product Summary (`outputs/statistics/site04_terrain_analysis.json`)

- **Elevation (`m`):** `10,240,000` valid (`0` invalid), min `-2,847.877`, max `+1,805.073`, mean `+245.344`, pop std `1,246.316`, P50 `+668.188`.
- **Slope (`deg`):** `10,227,204` valid (`12,796` border invalid), min `0.0059`, max `69.6472`, mean `20.6710`, pop std `10.1016`, P50 `20.5684`, P95 `34.5608`.
- **Aspect (projected grid `deg`):** `10,227,204` valid (`0` flat valid-gradient cells), circular mean `62.484°` (`mean resultant length = 0.3199`), dominant sectors `+X (90°): 20.98%` and `+X,+Y (45°): 20.22%`.
- **Roughness (`3 × 3` detrended RMS, `m`):** `10,227,204` valid, min `0.000250`, max `4.8733`, mean `0.0953`, pop std `0.1041`, P50 `0.0645`, P99 `0.4794`.
- **GeoTIFF read-back check:** All 5 `float64` outputs (`dz_dx`, `dz_dy`, `slope`, `aspect`, `roughness`) passed exact cell-by-cell and metadata verification (`verified_exact: true`).

---

## 4. Integrated System Checks

- **Single gradient evaluation:** `test_single_gradient_invocation_and_reproducibility` monkeypatched `visualization.terrain_gradient` and verified it is called exactly **once** per `generate_terrain_outputs()` execution and shared across slope, aspect, `dz_dx`, and `dz_dy` exports.
- **Cross-run reproducibility:** Independent `generate_terrain_outputs()` invocations produce identical `terrain_statistics` JSON dictionaries and bit-identical valid masks and array values upon `load_dem()` read-back.
- **Invalid-data and non-finite consistency:** `terrain_gradient`, `terrain_slope`, `terrain_aspect`, and `surface_roughness` uniformly emit `False` validity with `NaN` values for boundary cells, invalid neighbors, non-finite inputs, and (for aspect) flat zero-gradient cells.
- **Declared dependencies & dual environments:** `requirements.txt` declares `numpy`, `rasterio`, `pybind11`, `pytest`, and `matplotlib`. All `261` automated pytest cases pass on both Python `3.15.2` (`.venv-lunar-315`) and Python `3.12.10` (`.venv`).

---

## 5. Performance and Scalability Benchmarks

All benchmarks were executed with `python/benchmark_engine01.py` using `1` warm-up pass followed by `5` timed repetitions (`time.perf_counter()`, reporting median / min / max) plus `1` separate `tracemalloc` pass. `tracemalloc` measures Python-allocated output/NumPy buffers only, whereas `GetProcessMemoryInfo` measures total Windows process memory (`WorkingSetSize`, `PeakWorkingSetSize`, `PrivateUsage`).

### Individual Algorithms vs NumPy on Real `Site04` (`3200 × 3200 = 10.24 Mcells`, `float32`)

| Module | C++23 Median (Min–Max) | NumPy Median (Min–Max) | Speedup | C++23 Throughput | NumPy Throughput | C++23 Peak `tracemalloc` | NumPy Peak `tracemalloc` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `elevation_statistics` | `0.1586 s` (`0.1556–0.1595 s`) | `0.2923 s` (`0.2531–0.3280 s`) | `1.84x` | `64.55 Mcells/s` | `35.04 Mcells/s` | `274 B` (`0` buffer allocs) | `156.25 MiB` |
| `terrain_gradient` | `0.2826 s` (`0.2649–0.2859 s`) | `0.3907 s` (`0.3595–0.4252 s`) | `1.38x` | `36.23 Mcells/s` | `26.21 Mcells/s` | `166.02 MiB` (output only) | `497.74 MiB` (`3.0x` output) |
| `terrain_slope` | `0.4373 s` (`0.4198–0.4400 s`) | `0.5029 s` (`0.4832–0.5618 s`) | `1.15x` | `23.42 Mcells/s` | `20.36 Mcells/s` | `87.89 MiB` (output only) | `322.07 MiB` (`3.7x` output) |
| `terrain_aspect` | `0.5025 s` (`0.4809–0.5618 s`) | `0.9031 s` (`0.8599–0.9664 s`) | `1.80x` | `20.38 Mcells/s` | `11.34 Mcells/s` | `87.89 MiB` (output only) | `331.73 MiB` (`3.8x` output) |
| `surface_roughness` | `1.3918 s` (`1.3438–1.4178 s`) | `4.3274 s` (`4.0314–5.0382 s`) | `3.11x` | `7.36 Mcells/s` | `2.37 Mcells/s` | `87.89 MiB` (output only) | `1,433.98 MiB` (`16.3x` output) |

> Because C++23 kernels allocate only their returned NumPy output buffers and hold `O(1)` working state on the stack, `tracemalloc` peak matches retained output size (`87.89 MiB` for 1 `float64` + 1 `bool` `3200 × 3200` grid, `166.02 MiB` for gradient's 2 `float64` + 1 `bool`, and `274 B` for scalar statistics), avoiding NumPy's `3x–16x` temporary array peaks (`1.43 GiB` for NumPy `surface_roughness`).

### Synthetic Grid Scalability (`float32`, C++23 vs NumPy Median Seconds & Peak Traced Memory)

| Grid (`Cells`) | Stats C++ / NumPy | Gradient C++ / NumPy | Slope C++ / NumPy | Aspect C++ / NumPy | Roughness C++ / NumPy | Roughness Peak `tracemalloc` C++ vs NumPy |
| --- | --- | --- | --- | --- | --- | --- |
| `256 × 256` (`65,536`) | `1.07 ms` / `0.48 ms` | `1.38 ms` / `1.99 ms` | `2.54 ms` / `3.78 ms` | `2.64 ms` / `3.60 ms` | `7.74 ms` / `8.58 ms` | `0.56 MiB` vs `9.07 MiB` |
| `512 × 512` (`262,144`) | `4.16 ms` / `4.25 ms` | `6.09 ms` / `8.94 ms` | `9.30 ms` / `12.47 ms` | `12.27 ms` / `24.69 ms` | `36.85 ms` / `111.29 ms` | `2.25 MiB` vs `36.50 MiB` |
| `1024 × 1024` (`1,048,576`) | `16.05 ms` / `21.55 ms` | `26.63 ms` / `45.85 ms` | `38.97 ms` / `54.74 ms` | `54.24 ms` / `90.43 ms` | `144.78 ms` / `455.24 ms` | `9.00 MiB` vs `146.50 MiB` |
| `2048 × 2048` (`4,194,304`) | `64.70 ms` / `101.88 ms` | `116.13 ms` / `154.72 ms` | `152.94 ms` / `206.91 ms` | `202.93 ms` / `372.21 ms` | `565.30 ms` / `1,599.25 ms` | `36.00 MiB` vs `587.00 MiB` |
| `3200 × 3200` (`10,240,000`) | `158.44 ms` / `290.68 ms` | `300.67 ms` / `410.85 ms` | `375.96 ms` / `483.42 ms` | `540.79 ms` / `937.77 ms` | `1,378.27 ms` / `4,441.00 ms` | `87.89 MiB` vs `1,433.98 MiB` |

Every kernel exhibits linear `O(N)` scaling across the `156.25x` cell-count span from `256 × 256` to `3200 × 3200` (e.g., C++ `terrain_slope` holds `25.85–28.19 Mcells/s`, C++ `surface_roughness` holds `7.11–8.47 Mcells/s`, and C++ `elevation_statistics` holds `61.00–65.35 Mcells/s`). At `256 × 256`, NumPy `elevation_statistics` runs faster (`0.48 ms` vs `1.07 ms`) due to boolean indexing overhead vs Python/pybind11 call + Welford compensated summation on tiny arrays, while C++ leads on every grid from `512 × 512` upward.

### Separately Measured End-to-End Pipeline Runtime, Memory, and Output Sizes (`Site04`)

> Individual algorithm benchmark medians are **not** summed to estimate pipeline cost; both pipelines below were measured directly end-to-end.

1. **Compute-only pipeline (`site04_compute_pipeline` in `benchmark_engine01.py`: `load_dem` + stats + gradient + slope + aspect + roughness + slope/roughness stats):**
   - **Median runtime:** `3.234 s` (`min 3.198 s`, `max 3.297 s`; throughput `3.167 Mcells/s`)
   - **`tracemalloc`:** `478.52 MiB` retained (`501,767,587 B`) and `478.52 MiB` peak (`501,767,651 B`) across all returned arrays (`d, g, sl, asp, rg`), showing virtually zero extra temporary allocation.
   - **Process memory note:** `WorkingSetSize` went `16.06 -> 23.68 MiB` (`PrivateUsage` `429.80 -> 430.56 MiB`) across measurement cleanup; `PeakWorkingSetSize` (`1,664.95 MiB`) reflects the process-lifetime watermark reached earlier during the `3200 × 3200` NumPy `surface_roughness` benchmark inside the same interpreter session.

2. **Full scientific output pipeline (`site04_output_pipeline` in `benchmark_engine01.py`, plus `generate_site04_outputs.py` stage breakdown):**
   - **Total runtime:** `89.352 s` in `benchmark_engine01.py` isolated temp-dir run (`98.39 s` in standalone `generate_site04_outputs.py`: `load_dem` `0.356 s`, `elevation_statistics` `0.169 s`, `terrain_gradient` `0.321 s`, `terrain_slope` `0.462 s`, `terrain_aspect` `0.786 s`, `surface_roughness` `1.517 s`, `statistics_aggregation` `4.150 s`, `maps` `28.627 s`, `plots` `11.283 s`, `geotiffs_export_and_verify` `50.633 s`).
   - **Compute vs I/O split:** Native DEM loading and all terrain compute stages together take `~3.61 s` (`~3.7%` of standalone runtime), whereas GeoTIFF `float64` DEFLATE export/readback (`50.63 s`), Matplotlib raster maps (`28.63 s`), plots (`11.28 s`), and NumPy percentile sorting (`4.15 s`) dominate wall-clock time (`~96.3%`).
   - **`tracemalloc` & Process Memory:** `677.49 MiB` current / `931.19 MiB` peak traced (`benchmark_engine01.py`); `WorkingSetSize` `27.94 -> 790.82 MiB` (`+762.88 MiB`) and `PrivateUsage` `430.56 -> 1,200.66 MiB` (`+770.10 MiB`).

3. **Disk Footprint of Generated `Site04` Outputs (`288.84 MiB` / `302,867,833 B` across analytical + visual outputs):**
   - **Georeferenced `float64` `DEFLATE` GeoTIFFs (`data/processed/`, `289,708,750 B` = `276.29 MiB`):** `site04_dz_dx.tif` (`30,267,702 B`), `site04_dz_dy.tif` (`30,038,916 B`), `site04_slope_deg.tif` (`76,289,162 B`), `site04_aspect_deg.tif` (`75,737,750 B`), `site04_roughness_m.tif` (`77,375,220 B`).
   - **Scientific maps (`outputs/maps/`, `12,625,318 B` = `12.04 MiB`):** `site04_elevation_map.png` (`263,208 B`), `site04_slope_map.png` (`2,035,339 B`), `site04_aspect_map.png` (`1,356,684 B`), `site04_roughness_map.png` (`2,759,269 B`), `site04_terrain_overview.png` (`6,210,818 B`).
   - **Statistical plots (`outputs/plots/`, `519,958 B` = `507.77 KiB`):** `site04_elevation_histogram.png` (`74,355 B`), `site04_slope_histogram.png` (`78,924 B`), `site04_roughness_histogram.png` (`85,140 B`), `site04_aspect_circular_plot.png` (`281,539 B`).
   - **Report (`outputs/statistics/site04_terrain_analysis.json`):** `13,807 B` (`benchmark_engine01.py` benchmark JSON: `21,699 B`).

---

## 6. Scientific and Technical Limitations of Engine 01

1. **Interpolated source pixels:** `Site04` contains interpolated values between LOLA laser tracks; single-band elevation alone cannot distinguish direct track measurements from interpolated pixels.
2. **Projected horizontal distances:** Slope and aspect use projected planar metres (`MOON_ME` South Polar Stereographic), not geodesic distances on a curved spherical surface.
3. **Projected grid aspect convention:** Aspect gives downhill bearing relative to grid axes (`0° = +Y`, `90° = +X`, `180° = -Y`, `270° = -X`) rather than true geographic north/azimuth.
4. **Central-difference smoothing scale:** `3 × 3` central finite differences span a `10 m` center-to-center baseline across a `15 m × 15 m` 3-cell interval at `5 m` grid spacing, attenuating higher-frequency topography.
5. **Single-scale local roughness:** Detrended `3 × 3` OLS RMS roughness characterizes only `15 m × 15 m` local planar residuals, not scale-dependent roughness spectra or metre-scale rock abundance.
6. **Conservative border & invalid-neighbor exclusion:** Outer 1-pixel borders and any cell with missing/non-finite `4`-neighbors (gradient/slope/aspect) or `8`-neighbors (roughness) are flagged invalid (`12,796` cells on `Site04`) rather than extrapolated.
7. **`float64` derived storage expansion:** Storing full double-precision GeoTIFFs expands total derived disk usage to `289.7 MB` (`276.29 MiB`) vs `41.0 MB` (`39.08 MiB`) for the `float32` source DEM.
8. **Visualization block display vs full resolution:** Oversized maps (`> 1600 px`) render conservative `2 × 2` block aggregates (`10 m` display resolution) while GeoTIFFs and JSON reports remain at full `5 m` resolution.
9. **Not a standalone hazard assessment:** Engine 01 quantifies terrain geometry only; landing safety, trafficability, illumination/shadowing, and sub-pixel boulder hazards belong to later engines (Engine 02+).

---

## 7. Defects Discovered, Fixes Applied, and Open Items

### Resolved during Step 13

1. **Missing `matplotlib` declaration in `requirements.txt`:** Added `matplotlib>=3.8,<4` after Step 12 visualization used Matplotlib without declaring it. Verified automatically by `test_declared_dependencies_and_site04_raw_integrity`.
2. **Visualization point-strided downsampling (`visualization.py`):** `_display_view_and_extent_km()` previously used `[::step, ::step]`, shifting pixel centres by `2.5 m`, dropping odd-indexed bottom/right invalid edges (`row 3199`, `col 3199`), and aliasing scalar/aspect layers. Replaced with exact `step × step` block pooling (`all` validity, scalar arithmetic mean, circular aspect mean, `reduceat` fallback for non-divisible dimensions) and updated map/overview titles to distinguish `2x2 block display (10 m)` from `5 m` analysis/GeoTIFF outputs. Verified by `test_downsampling_alignment_bounds_and_invalid_boundary_preservation` and visual inspection of regenerated maps.

### Open / Non-blocking Observations

- **CPU model string in sandboxed runs:** Windows WMI/CIM queries (`Get-CimInstance Win32_Processor`) fail inside the restricted sandbox, leaving only `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` in automated JSON metadata.
- **Process watermark coupling in `benchmark_engine01.py`:** Running NumPy `3200 × 3200` `surface_roughness` (`1.43 GiB` traced peak) before `site04_compute_pipeline` in the same Python process saturates process-lifetime `PeakWorkingSetSize` (`1,664.95 MiB`); `WorkingSetSize`, `PrivateUsage`, and per-stage `tracemalloc` isolate individual stage footprints cleanly.
- **Standalone I/O & visualization share (~96%):** GeoTIFF `DEFLATE` export/verification (`~51 s`) and Matplotlib rendering (`~40 s`) dominate end-to-end report generation while all C++ compute kernels finish in `~3.2 s`; left unoptimized per Step 13 non-optimization rule.

---

## 8. Reproducing Validation, Tests, and Benchmarks

From the repository root in PowerShell:

```powershell
# 1. Build Release C++23 extensions
cmake --build cmake-build-py315 --config Release
cmake --build build --config Release

# 2. Run automated tests (Python 3.15.2 and Python 3.12.10)
$env:PYTHONPATH = (Resolve-Path 'cmake-build-py315/python').Path
& '.\.venv-lunar-315\Scripts\python.exe' -m pytest -q tests

$env:PYTHONPATH = (Resolve-Path 'python').Path
& '.\.venv\Scripts\python.exe' -m pytest -q tests

# 3. Run CTest suites
ctest --test-dir cmake-build-py315 -C Release --output-on-failure
ctest --test-dir build -C Release --output-on-failure

# 4. Run reproducible benchmarks (writes outputs/statistics/engine01_benchmark_results.json)
$env:PYTHONPATH = (Resolve-Path 'cmake-build-py315/python').Path
& '.\.venv-lunar-315\Scripts\python.exe' '.\python\benchmark_engine01.py'
```
