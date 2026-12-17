"""Leakage-aware baseline for a two-folder expression-label image set (CPU only).

Educational classifier study. The labels are expression categories assigned by
the dataset's authors ("happy", "sad"); a model that matches them says nothing
about what a person in a photo feels. Do not use this for monitoring, hiring,
security, health or any decision about people.

Steps
1. Builds the read-only manifest from review_images.py. Flagged or unreadable
   files are left in place and simply not used.
2. Groups exact duplicates (same SHA-256) and near-duplicates (same 64-bit
   average hash) so all copies land on the same side of the split.
3. Deterministic 80/20 split by group hash, so the same files always go to the
   same side regardless of folder order or reshuffling.
4. Compares a majority-class baseline with a small, transparent model: 48x48
   grayscale pixels -> scaling -> PCA -> logistic regression, all fitted on the
   training files only.
5. Prints aggregate metrics only; no image or file name is shown.

Usage:  python evaluate_baseline.py <data_dir> [--out results/baseline_metrics.json]
The data is not included in this repository (see README for the input contract).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from review_images import CLASSES, build_manifest

SIZE = 48
TEST_SHARE = 0.2


def usable(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["readable"] and not r["flag"]]


def group_key(row: dict) -> str:
    return row["ahash"] or row["sha256"]


def assign_split(rows: list[dict]) -> list[str]:
    """'test' if the group's hash falls in the lowest 20% of the hash space."""
    out = []
    for r in rows:
        h = int(hashlib.md5(group_key(r).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        out.append("test" if h < TEST_SHARE else "train")
    return out


def load_pixels(data_dir: Path, rows: list[dict]) -> np.ndarray:
    arrays = []
    for r in rows:
        with Image.open(Path(data_dir) / r["path"]) as img:
            g = img.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            arrays.append(np.asarray(g, dtype=np.float32).ravel() / 255.0)
    return np.vstack(arrays)


def summarise(name: str, y, pred) -> dict:
    cm = confusion_matrix(y, pred, labels=[0, 1])
    recall = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    return {"model": name, "n_test": int(cm.sum()), "accuracy": float(cm.trace() / cm.sum()),
            "balanced_accuracy": float(recall.mean()),
            f"recall_{CLASSES[0]}": float(recall[0]), f"recall_{CLASSES[1]}": float(recall[1]),
            "confusion_matrix_rows_true_cols_pred": cm.tolist()}


def evaluate(data_dir: Path) -> dict:
    manifest = build_manifest(data_dir)
    rows = usable(manifest)
    split = assign_split(rows)
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    X = load_pixels(data_dir, rows)
    tr = np.array([s == "train" for s in split])
    te = ~tr
    train_groups = {group_key(r) for r, s in zip(rows, split) if s == "train"}
    test_groups = {group_key(r) for r, s in zip(rows, split) if s == "test"}
    n_comp = int(min(50, tr.sum() - 1, X.shape[1]))
    model = make_pipeline(StandardScaler(), PCA(n_components=n_comp, random_state=0),
                          LogisticRegression(C=0.1, max_iter=2000))
    model.fit(X[tr], y[tr])
    dummy = DummyClassifier(strategy="most_frequent").fit(X[tr], y[tr])
    return {
        "files_in_manifest": len(manifest),
        "files_flagged_or_unreadable": len(manifest) - len(rows),
        "exact_duplicates": sum(bool(r["duplicate_of"]) for r in manifest),
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "groups_on_both_sides": len(train_groups & test_groups),
        "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        "results": [summarise("Majority class", y[te], dummy.predict(X[te])),
                    summarise("Pixels + PCA + logistic regression", y[te], model.predict(X[te]))],
        "note": "Labels are expression categories from the dataset, not anyone's feelings.",
    }


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Leakage-aware baseline for a happy/sad label folder")
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/baseline_metrics.json"))
    args = ap.parse_args(argv)
    out = evaluate(args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
