"""Download the M5 data (Walmart sales) from Zenodo, check it, and unpack the files the ETL uses.

Source: Zenodo mirror of the Kaggle M5 Forecasting Accuracy data, doi:10.5281/zenodo.12636070,
CC BY 4.0. Standard library only; safe to re-run (skips work that is already done).

    python spark/download.py [--raw-dir data/raw]
"""

import argparse
import hashlib
import os
import sys
import urllib.request
import zipfile

URL = "https://zenodo.org/api/records/12636070/files/m5-forecasting-accuracy.zip/content"
ZIP_NAME = "m5-forecasting-accuracy.zip"
ZIP_MD5 = "86f57416a314197f40a17cc6fc60cbb4"
ZIP_BYTES = 48_009_163
# Only these three are used: daily unit sales for all 1,941 days, the calendar, weekly prices.
# (sales_train_validation.csv is the same data minus the last 28 days; sample_submission is Kaggle-only.)
FILES = {
    "sales_train_evaluation.csv": 121_736_518,
    "calendar.csv": 103_469,
    "sell_prices.csv": 203_395_785,
}


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extracted_ok(raw_dir: str) -> bool:
    return all(
        os.path.isfile(p := os.path.join(raw_dir, name)) and os.path.getsize(p) == size
        for name, size in FILES.items()
    )


def download(zip_path: str) -> None:
    tmp = zip_path + ".part"
    print(f"[download] {URL}")
    req = urllib.request.Request(URL, headers={"User-Agent": "m5-etl-download/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            print(f"\r[download] {done / 1e6:5.1f} / {ZIP_BYTES / 1e6:.1f} MB", end="", flush=True)
    print()
    os.replace(tmp, zip_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", default=os.getenv("RAW_DIR", "data/raw"))
    raw_dir = ap.parse_args().raw_dir
    os.makedirs(raw_dir, exist_ok=True)

    if extracted_ok(raw_dir):
        print(f"[download] raw files already in {raw_dir}; skipping")
        return 0

    zip_path = os.path.join(raw_dir, ZIP_NAME)
    if not (os.path.isfile(zip_path) and md5(zip_path) == ZIP_MD5):
        download(zip_path)
    digest = md5(zip_path)
    if digest != ZIP_MD5:
        print(f"[download] checksum mismatch: got {digest}, expected {ZIP_MD5}", file=sys.stderr)
        os.remove(zip_path)
        return 1
    print(f"[download] md5 ok ({ZIP_MD5})")

    with zipfile.ZipFile(zip_path) as z:
        for name in FILES:
            z.extract(name, raw_dir)
            print(f"[download] extracted {name}")
    if not extracted_ok(raw_dir):
        print("[download] extracted files have unexpected sizes", file=sys.stderr)
        return 1
    os.remove(zip_path)  # the CSVs are all we need; the md5 above already proved the source
    print(f"[download] done: {', '.join(FILES)} in {raw_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
