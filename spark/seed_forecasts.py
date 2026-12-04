"""Copy the shipped champion forecasts into the lake, so the system runs without training.

    python seed_forecasts.py                  # artifacts/ -> data/lake/forecasts/ (paths from env)

The repository ships the champion model's 28-day forecasts in artifacts/forecasts/ with
their checksum in artifacts/champion.json. This script copies them into
<lake>/forecasts/run_id=<run>/ only when the lake has no forecasts yet; forecasts from a
local training run (train.py) are never overwritten. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    artifacts = Path(os.getenv("ARTIFACTS_DIR", HERE.parent / "artifacts"))
    lake = Path(os.getenv("LAKE_DIR", HERE.parent / "data" / "lake"))
    target = lake / "forecasts"

    if any(target.glob("run_id=*/*.parquet")):
        runs = sorted(p.name for p in target.glob("run_id=*"))
        print(f"[seed] forecasts already in {target} ({', '.join(runs)}); leaving them as they are")
        return 0

    meta_path = artifacts / "champion.json"
    if not meta_path.exists():
        print(f"[seed] no shipped forecasts ({meta_path} not found); run train.py to create forecasts")
        return 0
    meta = json.loads(meta_path.read_text())["forecasts"]
    src = artifacts / Path(meta["file"]).relative_to("artifacts")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != meta["sha256"]:
        print(f"[seed] checksum mismatch for {src}: expected {meta['sha256']}, got {digest}", file=sys.stderr)
        return 1

    run_dir = target / src.parent.name          # run_id=<champion run>
    tmp = target / f".seeding-{src.parent.name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy2(src, tmp / src.name)
    tmp.rename(run_dir)                         # appears in one step: readers never see half a file
    print(f"[seed] copied the shipped champion forecasts into {run_dir} "
          f"({meta['rows']:,} rows, {meta['from']} to {meta['to']}, checksum OK)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
