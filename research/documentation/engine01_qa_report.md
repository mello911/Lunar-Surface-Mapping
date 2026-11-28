# Engine 01 — Comprehensive Quality Assurance and Bug-Testing Report

**Audit date:** 2026-11-28  
**Scope:** Independent source audit, static analysis, memory-safety and concurrency stress testing, adversarial/fuzz/boundary testing, geospatial and visualization review, repository/build verification, and defect remediation for **Engine 01 (Lunar Terrain Processing Engine)**.  
**Overall Release-Readiness Verdict:** **PASS**

---

## 1. Release-Readiness Assessment: **PASS**

Engine 01 passes its QA checkpoint for release within its documented Engine 01 scope (projected north-up metres raster processing, geometry derivatives, `3 × 3` detrended RMS roughness, GeoTIFF export/read-back, and scientific plotting):

- **Zero Critical or High open defects** remain after fixes.
- **Zero compiler warnings or static analysis diagnostics** on project C++23 source and headers under MSVC `19.52.37029.0` (`/W4 /WX /permissive- /std:c++23 /analyze`).
- **Clean runtime memory & thread safety** confirmed via MSVC AddressSanitizer (`/fsanitize=address`) across edge geometries, misaligned byte-swapped negative-stride views, subnormals, `DBL_MAX` spacing fallbacks, non-finite injections, and 8 concurrent worker threads (`CPP_ASAN_STRESS_OK`), plus Python `ThreadPoolExecutor` concurrency verification across GIL-released kernels and `load_dem()`.
- **Clean Python static lint** on the `lunar_surface_mapping` package and new QA suite via `ruff 0.17.6` (`All checks passed!`), and clean bytecode compilation (`compileall`).
- **Dual-environment regression parity:** All **268** automated `pytest` cases (including 7 dedicated QA regression, adversarial, fuzz, boundary, and concurrency tests) and both `ctest` `python_cpp_integration` suites (`1/1`) pass on **both** Python `3.15.2` (`.venv-lunar-315`) and Python `3.12.10` (`.venv`).
- **Raw dataset immutability:** [Site04_final_adj_5mpp_surf.tif](../../data/raw/lola/Site04_final_adj_5mpp_surf.tif) (`40,980,806` bytes) retains its verified SHA-256 `38ff70dbdf2f066c2cfa94a646c3a59d653ce7f6b4528b15fc1b43ee397ce758`.

---

## 2. Audit Coverage and Static / Dynamic Analysis Summary

### Codebase Reviewed
- **C++23 native engine (`cpp/`):** `bindings.cpp` (262 lines), `CMakeLists.txt` (49 lines), `src/numerics.cpp` (19 lines), `include/lunar_surface_mapping/grid_view.hpp` (33 lines), `numerics.hpp` (12 lines), `elevation_statistics.hpp` (85 lines), `terrain_gradient.hpp` (138 lines), `terrain_slope.hpp` (75 lines), `terrain_aspect.hpp` (83 lines), `surface_roughness.hpp` (187 lines).
- **Python package & scripts (`python/`):** `lunar_surface_mapping/__init__.py` (287 lines), `raster.py` (113 lines), `visualization.py` (1,059+ lines post-fix), `acquire_lola_site04.py` (59 lines), `inspect_lola_site04.py` (114 lines), `generate_site04_outputs.py` (50 lines), `benchmark_engine01.py` (478 lines).
- **Build & project configuration:** `CMakeLists.txt` (33 lines), `requirements.txt` (5 lines), `.gitignore` (49 lines), and all existing `tests/` files (`261` pre-QA tests).

### Checks Performed
| Check / Tool | Scope & Flags | Result |
| --- | --- | --- |
| MSVC C++23 static analyzer | `cl.exe /nologo /Zs /W4 /analyze /EHsc /std:c++23 /permissive-` on `cpp/bindings.cpp` & `cpp/src/numerics.cpp` | **0 warnings** in project C++ headers/sources (`39` external `C6326` constant-comparison warnings inside third-party `pybind11` headers) |
| MSVC AddressSanitizer + strict build | Standalone stress harness compiled with `/W4 /WX /O2 /EHsc /std:c++23 /permissive- /fsanitize=address` testing empty/small shapes, unaligned big-endian negative strides, subnormals, `sNaN`/`inf`, `DBL_MAX`, `sum_array` error guards, and 8 C++ threads | **Passed (`CPP_ASAN_STRESS_OK`)**; zero leaks, zero OOB reads/writes, zero races |
| `ruff 0.17.6` | Targeted rules (`E,F,B,W,UP,SIM,BLE`, ignoring `E501`) on `python/lunar_surface_mapping` and `tests/test_qa_engine01.py` | **Passed (`All checks passed!`)** after fixes (`6` initial style/minor findings in `visualization.py` resolved) |
| `python -m compileall -q python tests` | Syntax & bytecode compilation check across all Python files | **Passed (0 errors)** |
| CMake dual Release rebuilds | `cmake-build-py315` (`LUNAR_BUILD_TREE_PACKAGE=ON`) and `build` (`OFF`) with `/std:c++23 /O2 /Ob2 /DNDEBUG` | **Passed (0 warnings, 0 errors)** |
| Python `pytest` & `ctest` suites | All 10 test modules under `.venv-lunar-315` (Python 3.15.2) and `.venv` (Python 3.12.10) + `ctest` `python_cpp_integration` | **268 passed** & **1/1 CTest Passed** in both Python environments |

### Checks That Could Not Be Performed (Explicit Limitations)
- **`clang-tidy` and `cppcheck`:** Neither binary is installed in the system `PATH` or Visual Studio 18 BuildTools (`NOT_FOUND`). Mitigated by running MSVC `/W4 /analyze` and `/fsanitize=address`.
- **UndefinedBehaviorSanitizer (`-fsanitize=undefined`):** Not supported by MSVC `cl.exe`; integer/alignment/type-punning safety was audited manually (`std::memcpy` + `std::bit_cast` in `GridView<T>`, 64-bit `std::size_t` extent products) and stressed under `/W4 /WX /permissive-`.
- **Static Python type checker (`mypy` / `pyright`):** Not installed in either `.venv-lunar-315` or `.venv` (verified via `importlib.metadata`). Runtime type/dtype enforcement in `bindings.cpp` (`.noconvert()`) and `__init__.py` was exercised instead.
- **`pip check`:** `pip` module is not installed in either `.venv-lunar-315` or `.venv` (`No module named pip`); package versions were audited via `importlib.metadata`.
- **Windows CIM CPU model query (`Get-CimInstance Win32_Processor`):** Blocked by sandbox CIM access restrictions (non-blocking; benchmark fallback uses `platform.processor()`).

---

## 3. Memory Safety, Concurrency, Numerical Stability, and Exception Audit

- **Memory safety & undefined behaviour:** `GridView<T>` reads element bytes via `std::memcpy` into `std::array<std::byte, sizeof(T)>`, performs optional byte reversal in registers, and reconstructs `T` via `std::bit_cast<T>`, eliminating strict-aliasing UB and misaligned-pointer dereferences for unaligned, negative, transposed, or `0`-stride NumPy views. Non-empty output arrays are freshly allocated via `py::array_t<T>` before `py::gil_scoped_release`, preventing output aliasing and keeping C++ stack-only (`O(1)` auxiliary space).
- **Concurrency:** All 5 computational C++ kernels release Python's GIL via `py::gil_scoped_release` with zero static or shared mutable state. Confirmed race-free under MSVC ASan (8 C++ threads) and Python `ThreadPoolExecutor` (6 workers × 12 tasks). Added `_RASTERIO_OPEN_LOCK` in `raster.py` (`load_dem()`) so `warnings.catch_warnings()` does not race on global Python warning filters under Python 3.12 threads.
- **Numerical stability:**
  - `elevation_statistics`: compensated Welford double-precision accumulation with `std::overflow_error` on non-finite `m2` or `range`.
  - `terrain_gradient`: `double` central differences with `0.5 * positive - 0.5 * negative` overflow fallback when `z_E - z_W` or `2 * dx` exceeds `DBL_MAX`.
  - `terrain_slope`: `std::min(90.0, std::atan(std::hypot(gx, gy)) * 180 / pi)` handles arbitrarily large gradients smoothly up to `90.0°`.
  - `terrain_aspect`: canonicalizes `-0.0` and `360.0` wrap-around to `0.0`, guaranteeing `[0.0, 360.0)` and marking flat `(0.0, 0.0)` or non-finite inputs invalid.
  - `surface_roughness`: orthogonal `3 × 3` OLS detrending centered on `z_center` with scaled and half-scaled fallbacks; preserves subnormal accuracy down to `DBL_TRUE_MIN`.
- **Exception handling:** Shape, dimensionality (`ndim != 2`), dtype (`bool`, `int`, non-`bool` mask), unsupported CRS (missing/geographic/non-metre), rotated/sheared/flipped affine transforms, non-identity `dem.scale`, invalid `dx`/`dy` (including Python `bool` and `np.bool_`), invalid `max_plot_dim`, missing/corrupt/multi-band/unreferenced TIFFs, and directories raise deterministic `TypeError`, `ValueError`, `OverflowError`, `FileNotFoundError`, `IsADirectoryError`, or `RasterioIOError` exceptions before touching data.

---

## 4. Defect Register

### Confirmed Defects Fixed in This Checkpoint

| ID | Severity | Component | Root Cause | Resolution | Regression Test (`tests/test_qa_engine01.py`) |
| --- | --- | --- | --- | --- | --- |
| **DEF-01** | **Medium** | `visualization.py` (`_display_view_and_extent_km`, `export_geotiff`) | Fast-path `np.array_equal(np.isfinite(values), valid_mask)` treated `+/-inf` at `valid_mask == False` cells identically to `NaN`, allowing `+/-inf` to pass into `step == 1` plot bounds (`nanmin`/`nanmax -> +/-inf`) and GeoTIFF output buffers (`verify_geotiff` raised `AssertionError: invalid samples are not NaN`). | Extracted shared helper `_sanitize_masked_array()` checking `np.array_equal(np.isfinite(values), valid_mask) and not np.isinf(values).any()`, converting any `+/-inf` or invalid cells to `NaN` in both `step == 1` displays and `export_geotiff()`. | `test_qa_def01_inf_sanitized_in_display_and_geotiff` |
| **DEF-02** | **Medium** | `visualization.py` (`_display_view_and_extent_km`, `_compute_aspect_summary`, `render_circular_aspect_plot`) | When opposing aspect vectors in a pooling block (`[0°, 180°]`, `[90°, 270°]`) or symmetric global distribution (`[0°, 90°, 180°, 270°]`) cancelled, trigonometric floating-point residuals (`~1e-16`) left nonzero `atan2(s, c)` noise angles (`90°`, `180°`, `129.6°`) and rendered a bogus mean arrow instead of treating undefined circular mean as `NaN`/`None`. | Extracted `_circular_angles_from_components()` enforcing `np.hypot(s, c) > 1e-12` in both divisible and `reduceat` display pooling as well as `_compute_aspect_summary()`. Updated `render_circular_aspect_plot()` to display `"undefined (R̄ ≈ 0)"` and omit the arrow when `circular_mean_deg is None`. | `test_qa_def02_circular_aspect_cancellation_is_undefined` |
| **DEF-03** | **Low–Med** | `__init__.py` (`terrain_gradient`, `surface_roughness`) | Guard `isinstance(dx, bool)` rejected Python `bool` but missed `np.bool_` (which does not subclass `bool`), allowing `pybind11` to silently coerce `np.bool_(True)` into `dx = 1.0` / `dy = 1.0`. | Updated checks on `dx` and `dy` in both `terrain_gradient()` and `surface_roughness()` to reject `(bool, np.bool_)`. | `test_qa_def03_numpy_bool_rejected_as_spacing` |
| **DEF-04** | **Low–Med** | `visualization.py` (`generate_terrain_outputs`) | Unconditional `dem_path.resolve().parents[2]` raised `IndexError` when `output_root` or `processed_dir` was omitted for shallow DEM paths near filesystem root (`len(parents) <= 2`). | Added `_default_base_dir()` returning `resolved.parents[2]` when `len(resolved.parents) > 2`, falling back safely to `resolved.parent`. | `test_qa_def04_def05_shallow_path_and_max_plot_dim` |
| **DEF-05** | **Low** | `visualization.py` (`_display_view_and_extent_km`, `_compute_aspect_summary`) | `max_plot_dim <= 0` caused unhandled `ZeroDivisionError` instead of explicit domain validation; `sector_idx` lacked `% 8` wrap guard against edge rounding; 6 minor Ruff lint issues (`zip(..., strict=True)`, nested `with`/`if`, `datetime.UTC`). | Added `if max_plot_dim < 1: raise ValueError(...)`, applied `% 8` to `sector_idx`, and resolved all 6 Ruff diagnostics cleanly across `visualization.py`. | `test_qa_def04_def05_shallow_path_and_max_plot_dim` |
| **DEF-06** | **Low** | `raster.py` (`load_dem`) | `warnings.catch_warnings()` mutates global `warnings.filters` without locking across threads in Python `3.12.10`. | Guarded `warnings.catch_warnings()` + `rasterio.open()` with module-level `threading.Lock()` (`_RASTERIO_OPEN_LOCK`). | `test_qa_def06_concurrent_compute_and_load_dem` |

### Informational / Non-Blocking Observations (No Architectural Change Required)

| ID | Category | Observation & Rationale |
| --- | --- | --- |
| **INFO-01** | Numerical / Subnormal trade-off | `surface_roughness.hpp` (`detrended_rms_3x3`) re-evaluates scaled values whenever unscaled `rms == 0.0` so uniform subnormals (`~1e-200`) are rescued from squaring underflow. On exact integer-slope non-dyadic planes (`z = x + 2y`), dividing by `max_abs = 3` introduces `~1.57e-16 m` (`< 1 ULP`), which stays orders of magnitude below `1e-12` precision tolerances; kept intentionally to preserve subnormal robustness. |
| **INFO-02** | Standalone script lint hygiene | Utility/benchmark scripts outside the core library (`benchmark_engine01.py`, `acquire_lola_site04.py`, `inspect_lola_site04.py`) and earlier test files retain minor non-functional Ruff notices (e.g., unused `import hashlib` / `B023` closure capture style / import sorting). Left untouched to avoid disturbing frozen Step 13 artifacts. |
| **INFO-03** | Non-lunar metadata tag/title default | `render_four_panel_overview` suptitle includes `MOON_ME` and `export_geotiff` writes default `LUNAR_REFERENCE_FRAME=MOON_ME` and `EPHEMERIS=DE421` tags unless overridden via `dataset_tags`, matching existing Engine 01 lunar mission defaults and required test assertions. |
| **INFO-04** | Repository layout & Git hygiene | Repository has all core C++/Python/test/doc files cleanly organized; `.gitignore` excludes `build/`, `cmake-build-*/`, `.venv/`, `.venv*/`, `*.nativecodeanalysis.xml`, caches, `data/raw/**` (except `.gitkeep`), `data/processed/**`, and `outputs/**`, while raw `Site04` remains untouched. Note `requirements.txt` accurately lists all 5 required packages (`numpy`, `rasterio`, `pybind11`, `pytest`, `matplotlib`). |

---

## 5. Reproduction Commands

```powershell
# Build Release C++23 extensions for Python 3.15.2 and Python 3.12.10
cmake --build cmake-build-py315 --config Release
cmake --build build --config Release

# Run Python lint and syntax checks
& '.\.venv-lunar-315\Scripts\python.exe' -m ruff check python/lunar_surface_mapping tests/test_qa_engine01.py --select E,F,B,W,UP,SIM,BLE --ignore E501
& '.\.venv-lunar-315\Scripts\python.exe' -m compileall -q python tests

# Run full pytest and CTest suites across both environments
$env:PYTHONPATH = (Resolve-Path 'cmake-build-py315/python').Path
& '.\.venv-lunar-315\Scripts\python.exe' -m pytest -q tests
ctest --test-dir cmake-build-py315 -C Release --output-on-failure

$env:PYTHONPATH = (Resolve-Path 'python').Path
& '.\.venv\Scripts\python.exe' -m pytest -q tests
ctest --test-dir build -C Release --output-on-failure
```
