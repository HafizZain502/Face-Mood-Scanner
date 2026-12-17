"""Extract the stored training log from the original notebook (no code is executed).

Reads cell outputs of detecting-happy-and-sad-faces-with-tensorflow.ipynb as JSON
and writes results/historical_training_log.csv plus the stored test metrics.
These are historical numbers from the author's 2024 Kaggle run; they could not
be re-run here because the images are not in the repository.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "detecting-happy-and-sad-faces-with-tensorflow.ipynb"
EPOCH = re.compile(r"loss: ([\d.]+) - accuracy: ([\d.]+) - val_loss: ([\d.]+) - val_accuracy: ([\d.]+)")
TENSOR = re.compile(r"tf\.Tensor\(([\d.]+)")


def stream_text(cell: dict) -> str:
    return "".join("".join(o.get("text", "")) for o in cell.get("outputs", []))


def parse(path: Path = NOTEBOOK) -> dict:
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    epochs, test, found = [], None, None
    for cell in cells:
        src = "".join(cell.get("source", []))
        text = stream_text(cell)
        if "model.fit(" in src:
            epochs = [dict(zip(("loss", "accuracy", "val_loss", "val_accuracy"), map(float, m)))
                      for m in EPOCH.findall(text)]
        if "pre.result()" in src:
            p, r, a = map(float, TENSOR.findall(text))
            test = {"precision": p, "recall": r, "accuracy": a,
                    "positive_class": "sad (folder order: happy=0, sad=1)"}
        if "image_dataset_from_directory" in src and "Found" in text:
            found = re.search(r"Found (\d+) files belonging to (\d+) classes", text)
    return {"epochs": epochs, "test_metrics": test,
            "files_found": int(found.group(1)) if found else None}


def main() -> dict:
    out = parse()
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "historical_training_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "loss", "accuracy", "val_loss", "val_accuracy"])
        w.writeheader()
        for i, e in enumerate(out["epochs"], 1):
            w.writerow({"epoch": i, **e})
    (ROOT / "results" / "historical_test_metrics.json").write_text(
        json.dumps({"test_metrics": out["test_metrics"], "files_found": out["files_found"],
                    "source": "stored output of the original notebook (historical, not re-run)"}, indent=2))
    print(f"{len(out['epochs'])} epochs; stored test metrics {out['test_metrics']}; files {out['files_found']}")
    return out


if __name__ == "__main__":
    main()
