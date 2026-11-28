# Release Notes — `v0.1.0` (Engine 01: Lunar Terrain Processing Engine)

**Release Date:** 2026-11-28  
**Tag:** `v0.1.0`  
**QA Verdict:** **PASS** ([engine01_qa_report.md](engine01_qa_report.md))

This local milestone completes **Engine 01 (Lunar Terrain Processing Engine)** through Step 13 validation/benchmarking and the independent QA checkpoint. Future engines (Hazard Assessment Engine 02, Navigation Engine 03, Resource Mapping Engine 04, and Interactive Engine Viewer) remain out of scope for `v0.1.0`.

---

## Completed Capabilities

1. **C++23 Numerical Core & `pybind11` Extension (`cpp/`):**
   - Header-only `GridView<T>` (`grid_view.hpp`) supporting zero-copy strided, Fortran-ordered, reversed (negative-stride), read-only, 1-byte misaligned (`std::memcpy` + `std::bit_cast`), and byte-swapped (`swap_bytes`) 2D NumPy views.
   - `elevation_statistics`: compensated `double`-precision Welford accumulator (`O(N)` time, `O(1)` stack space, GIL released) computing `valid_count`, `minimum`, `maximum`, `mean`, population `variance`, population `standard_deviation`, and `range`.
   - `terrain_gradient`: projected-coordinate central finite differences (`dz/dx`, `dz/dy`, validity mask) handling rectangular grids and unequal pixel spacings (`dx`, `dy`), conservative 1-cell borders, non-finite exclusion, and scaled overflow fallback.
   - `terrain_slope`: slope angle in degrees `[0, 90]` (`min(90, atan(hypot(dz_dx, dz_dy)) * 180 / pi)`) reusing gradient outputs without intermediate allocations or recomputation.
   - `terrain_aspect`: projected downhill bearing in degrees `[0, 360)` (`0 = +Y`, `90 = +X`, `180 = -Y`, `270 = -X`), canonicalizing `-0.0` / `360.0` to `0.0` and flagging flat `(0, 0)` gradients and invalid/non-finite inputs (`False`, `NaN`).
   - `surface_roughness`: fixed `3 × 3` orthogonal least-squares detrended RMS surface roughness in metres (`O(N)` time, `O(1)` auxiliary space) with center-offset subtraction and scaled/half-scaled overflow & subnormal protection.

2. **Python Geospatial Ingestion, Visualization & Pipeline (`python/`):**
   - `raster.py`: `load_dem()` single-band GeoTIFF reader preserving source dtype (`float32`/`float64`/integer), CRS, affine transform, pixel bounds, explicit/GDAL masks, NoData sentinels, and thread-safe warning filtering (`_RASTERIO_OPEN_LOCK`).
   - `__init__.py`: typed Python interface enforcing projected CRS in metres, unrotated north-up affine orientation, identity elevation scaling (`scale == 1.0`), and numeric pixel spacing rejection of Python `bool` and NumPy `np.bool_`.
   - `visualization.py`: headless Agg Matplotlib map suite (`elevation`, `slope`, `aspect`, P99-clipped `roughness`, four-panel overview), statistical histograms and polar aspect rose plots, conservative `step × step` block display downsampling with circular cancellation detection (`hypot(s, c) <= 1e-12 -> NaN`), `float64` DEFLATE-tiled GeoTIFF export with bit-for-bit `load_dem()` verification, and structured JSON analysis reports.
   - Reproducible acquisition, inspection, Site04 product generation, and scalability benchmarking scripts (`acquire_lola_site04.py`, `inspect_lola_site04.py`, `generate_site04_outputs.py`, `benchmark_engine01.py`).

3. **Validation, Benchmarking & Quality Assurance (`tests/`, `research/documentation/`):**
   - Verified analytical error bounds (`10^-16`–`10^-13` on `float64`, single-precision input floor `10^-7`–`10^-5` on `float32`), Site04 `5 m` end-to-end throughput (`3.234 s` compute pipeline, `3.11x` C++23 speedup vs NumPy `surface_roughness` with `16.3x` lower traced memory peak), and linear `O(N)` scaling from `256 × 256` to `3200 × 3200` ([engine01_validation_and_benchmarks.md](engine01_validation_and_benchmarks.md)).
   - Independent QA audit verified MSVC `/W4 /analyze` (`0` project C++ warnings), MSVC AddressSanitizer (`/fsanitize=address`) multi-threaded stress (`CPP_ASAN_STRESS_OK`), `ruff` cleanliness on core package/QA tests, and **268 passing pytest cases + 1/1 passing CTest** on both Python `3.15.2` and Python `3.12.10`.

---

## Release Contents vs Excluded Artifacts

- **Included in Git release `v0.1.0`:** `.gitignore`, `CMakeLists.txt`, `README.md`, `requirements.txt`, `cpp/`, `python/` Python sources and scripts, `tests/` (`10` test modules), `research/documentation/` (Site04 provenance, inspection, validation/benchmarking report, QA report, release notes), and directory structure `.gitkeep` placeholders.
- **Excluded via `.gitignore`:** raw datasets (`data/raw/**`), derived GeoTIFF outputs (`data/processed/**`), generated plots/maps/benchmark JSONs (`outputs/**`), CMake build trees (`build/`, `cmake-build-*/`), compiled binaries (`*.pyd`, `*.dll`, `*.obj`, `*.lib`), Python virtual environments (`.venv/`, `.venv*/`, `venv/`, `env/`), bytecode/lint/test caches (`__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.mypy_cache/`), and temporary analysis files (`*.nativecodeanalysis.xml`, `*.tmp`, `tmp/`).

---

## Known Limitations

1. **Projected north-up metres only:** `terrain_gradient()` and `surface_roughness()` require an unrotated, north-up (`a > 0, e < 0, b == 0, d == 0`) projected CRS in linear metres with identity elevation scaling (`scale == 1.0`). Non-projected CRSes, rotated rasters, and non-identity scaling are rejected explicitly.
2. **Projected grid coordinate conventions:** Slope and aspect use planar projected distances (`MOON_ME` South Polar Stereographic on Site04), not curved spherical geodesics. Downhill aspect is measured relative to projected grid axes (`0° = +Y`, `90° = +X`, `180° = -Y`, `270° = -X`) rather than true geographic north.
3. **Fixed local window scales:** Central-difference gradients sample a `10 m` baseline (`2 × 5 m`) across a `15 m × 15 m` 3-cell span on Site04; detrended `3 × 3` RMS roughness captures deviation from a local plane strictly over a `15 m × 15 m` footprint rather than multi-scale roughness spectra or sub-pixel boulders.
4. **Source DEM interpolation uncertainty:** Single-band `Site04` elevations combine adjusted LOLA tracks with interpolated gap-fill pixels that cannot be distinguished using the elevation band alone.
5. **Conservative boundary masking:** Outer 1-cell edges and any neighborhood containing missing or non-finite samples (`12,796` cells on `3200 × 3200` Site04) emit `valid_mask = False` and `NaN` rather than extrapolating.
6. **Derived storage & I/O dominance:** Double-precision `float64` DEFLATE-compressed GeoTIFFs require `289.7 MB` (`276.29 MiB`) on Site04 vs `41.0 MB` (`39.08 MiB`) for `float32` source data; GeoTIFF I/O and Matplotlib figure rendering account for `~96%` of `generate_site04_outputs.py` wall-clock runtime (`~3.6 s` load+compute vs `~90.5 s` render/export).
7. **Downsampled map displays & lunar display default:** Figures exceeding `1600 px` display conservative `2 × 2` block aggregates (`10 m` display resolution) while GeoTIFFs and JSON reports remain full `5 m` resolution; `render_four_panel_overview` and `export_geotiff` include default `MOON_ME` / `DE421` identifiers appropriate for lunar workflows unless overridden.
8. **Not a standalone hazard assessment:** Engine 01 provides terrain geometry only; spacecraft landing safety, trafficability, illumination/shadowing, and boulder hazard scoring are deferred to Engine 02+.
9. **Static tool availability:** `clang-tidy`, `cppcheck`, `mypy`/`pyright`, `pip`, and MSVC UBSan were unavailable in this environment; C++/Python static and dynamic verification relied on MSVC `/W4 /analyze`, MSVC `/fsanitize=address`, `ruff 0.17.6`, `compileall`, and `268` automated tests across Python `3.15.2` and `3.12.10`.
