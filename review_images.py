"""Read-only review of an image folder: replaces the notebook's file-deleting clean-up.

Expected layout (the input contract):

    <data_dir>/happy/*.jpg|jpeg|png|bmp
    <data_dir>/sad/*.jpg|jpeg|png|bmp

Nothing is deleted, moved, renamed or rewritten. Each file gets one row in a
manifest CSV with its class folder, whether it opens as an image, its detected
format and size, a SHA-256 content hash and a small perceptual hash. Rows that
need a human decision are flagged with a reason; a person decides what to do.

Labels are the folder names chosen by the dataset's authors. They describe a
posed or perceived expression category, not what anyone in a photo feels.

Usage:  python review_images.py <data_dir> [--out review_manifest.csv]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "BMP"}
CLASSES = ("happy", "sad")
FIELDS = ["path", "label", "readable", "format", "width", "height", "sha256",
          "ahash", "flag", "duplicate_of"]


def average_hash(img: Image.Image, size: int = 8) -> str:
    """64-bit average hash: near-identical pictures get the same or close values."""
    small = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype=np.float64).ravel().tolist()
    mean = sum(pixels) / len(pixels)
    bits = "".join("1" if p >= mean else "0" for p in pixels)
    return f"{int(bits, 2):016x}"


def inspect(path: Path) -> dict:
    data = path.read_bytes()  # read-only
    row = {"sha256": hashlib.sha256(data).hexdigest(), "readable": False, "format": "",
           "width": "", "height": "", "ahash": "", "flag": ""}
    try:
        with Image.open(path) as img:
            img.load()
            row.update(readable=True, format=img.format or "", width=img.width,
                       height=img.height, ahash=average_hash(img))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        row["flag"] = f"unreadable: {type(exc).__name__}"
        return row
    if row["format"] not in ALLOWED_FORMATS:
        row["flag"] = f"format {row['format'] or 'unknown'} not in {sorted(ALLOWED_FORMATS)}"
    return row


def build_manifest(data_dir: Path) -> list[dict]:
    data_dir = Path(data_dir)
    missing = [c for c in CLASSES if not (data_dir / c).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing class folders: {missing} under {data_dir}")
    rows, first_seen = [], {}
    for label in CLASSES:
        for path in sorted(p for p in (data_dir / label).rglob("*") if p.is_file()):
            row = {"path": str(path.relative_to(data_dir)), "label": label, **inspect(path),
                   "duplicate_of": ""}
            key = row["sha256"]
            if key in first_seen:
                row["duplicate_of"] = first_seen[key]["path"]
                if first_seen[key]["label"] != label and not row["flag"]:
                    row["flag"] = "identical file under both labels"
            else:
                first_seen[key] = row
            rows.append(row)
    return rows


def write_manifest(rows: list[dict], out: Path) -> None:
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("review_manifest.csv"))
    args = ap.parse_args(argv)
    rows = build_manifest(args.data_dir)
    write_manifest(rows, args.out)
    flagged = sum(bool(r["flag"]) for r in rows)
    dups = sum(bool(r["duplicate_of"]) for r in rows)
    print(f"{len(rows)} files reviewed, {flagged} flagged for a person to check, "
          f"{dups} exact duplicates. Manifest: {args.out}. No files were changed.")
    return rows


if __name__ == "__main__":
    main()
