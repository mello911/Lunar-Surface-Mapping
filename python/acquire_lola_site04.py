"""Acquire the Shackleton rim elevation GeoTIFF or verify the existing copy."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "research/documentation/lola_site04.json"


def verify(path: Path, size: int, sha256: str) -> None:
    actual_size = path.stat().st_size
    if actual_size != size:
        raise ValueError(f"{path.name}: expected {size} bytes, found {actual_size}")
    with path.open("rb") as source:
        actual_hash = hashlib.file_digest(source, "sha256").hexdigest()
    if actual_hash != sha256:
        raise ValueError(f"{path.name}: SHA-256 mismatch (found {actual_hash})")


def main() -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    target = ROOT / "data/raw/lola" / record["filename"]
    size = record["size_bytes"]
    digest = record["sha256"]
    url = record["download_url"]

    if target.exists():
        verify(target, size, digest)
    else:
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            length = response.headers.get("Content-Length")
            if response.status != 200 or length != str(size):
                raise ValueError(f"Expected NASA to report {size} bytes, received {length}")
        print(f"Downloading {target.name} ({size:,} bytes)", flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(target.parent).free < size:
            raise OSError(f"Download requires {size:,} bytes of free space")

        output = NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False)
        partial = Path(output.name)
        try:
            with output, urlopen(url, timeout=90) as response:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            verify(partial, size, digest)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Verified {target.name} ({size:,} bytes)\nSHA-256 {digest}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
