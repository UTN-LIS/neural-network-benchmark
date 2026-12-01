"""Stage the canonical dataset CSVs before packaging the sidecar.

The six canonical CSVs live in ``desktop/backend/datasets`` and are committed
to the repository, so the desktop build is fully offline and reproducible.
This script copies any missing file into the runtime cache
(``.cache/prebenchmark``) and verifies every registered dataset.

Use ``--download`` only to refresh a missing bundled file from its upstream
source; normal builds never touch the network.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLED = Path(__file__).resolve().parent / "datasets"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prebenchmark import data  # noqa: E402 - repo root must be on sys.path first


def _copy_if_needed(source: Path, target: Path) -> bool:
    if target.is_file() and target.read_bytes() == source.read_bytes():
        return False
    shutil.copy2(source, target)
    return True


def _download(name: str) -> Path:
    cache_path = data.fetch_dataset_csv(name, cache_dir=ROOT)
    bundled = BUNDLED / cache_path.name
    shutil.copy2(cache_path, bundled)
    return bundled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download",
        action="store_true",
        help="fetch missing bundled datasets from upstream instead of failing",
    )
    args = parser.parse_args(argv)

    cache = ROOT / data.DEFAULT_CACHE_SUBDIR
    cache.mkdir(parents=True, exist_ok=True)
    BUNDLED.mkdir(parents=True, exist_ok=True)
    print(f"dataset cache: {cache}")
    print(f"bundled datasets: {BUNDLED}")

    missing: list[str] = []
    for name, definition in data.DATASETS.items():
        source = BUNDLED / definition.cache_filename
        if not source.is_file():
            if not args.download:
                missing.append(name)
                continue
            print(f"  {name}: downloading...")
            source = _download(name)
        target = cache / definition.cache_filename
        if _copy_if_needed(source, target):
            print(f"  {name}: staged from {source.name}")
        else:
            print(f"  {name}: already staged")

    if missing:
        print(
            "error: missing bundled datasets: "
            + ", ".join(missing)
            + "; run `python desktop/backend/stage_datasets.py --download` to fetch them",
            file=sys.stderr,
        )
        return 1

    for name in data.DATASETS:
        info = data.describe_dataset(name)
        print(f"  {name}: {info.n_samples} samples, {info.n_features} features -> {info.cache_path}")

    print("all datasets staged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
