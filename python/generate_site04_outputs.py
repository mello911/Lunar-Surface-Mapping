"""Generate reproducible Site04 terrain maps, statistical plots, GeoTIFFs, and JSON report."""

import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

from acquire_lola_site04 import RECORD, ROOT, verify

_script_dir = str(Path(__file__).resolve().parent)
if os.environ.get("PYTHONPATH"):
    if _script_dir in sys.path:
        sys.path.remove(_script_dir)
        sys.path.append(_script_dir)
elif sys.version_info[:2] == (3, 15):
    _py315_pkg = ROOT / "cmake-build-py315/python"
    if _py315_pkg.is_dir():
        sys.path.insert(0, str(_py315_pkg))

from lunar_surface_mapping.visualization import generate_terrain_outputs


def main() -> None:
    acquisition = json.loads(RECORD.read_text(encoding="utf-8"))
    dem_path = ROOT / "data/raw/lola" / acquisition["filename"]
    verify(dem_path, acquisition["size_bytes"], acquisition["sha256"])

    tracemalloc.start()
    t0 = time.perf_counter()
    products = generate_terrain_outputs(
        dem_path,
        output_root=ROOT / "outputs",
        processed_dir=ROOT / "data/processed",
        prefix="site04",
        dataset_label="LOLA Site04 (Shackleton Rim)",
        acquisition_record=acquisition,
    )
    elapsed = time.perf_counter() - t0
    cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"Generated {len(products.map_paths)} maps, {len(products.plot_paths)} plots, {len(products.geotiff_paths)} GeoTIFFs")
    print(f"Report: {products.report_path.relative_to(ROOT).as_posix()}")
    print(f"Total pipeline time: {elapsed:.2f} s; tracemalloc cur={cur_bytes / 1024 / 1024:.2f} MiB, peak={peak_bytes / 1024 / 1024:.2f} MiB")


if __name__ == "__main__":
    main()
