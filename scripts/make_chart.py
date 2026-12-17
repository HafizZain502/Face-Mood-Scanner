"""Draw the README chart from the historical training log (run historical_log.py first)."""
import csv
from pathlib import Path

from chart_style import render

ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "results" / "historical_training_log.csv") as fh:
    rows = list(csv.DictReader(fh))
epoch = [int(r["epoch"]) for r in rows]
train = [float(r["accuracy"]) * 100 for r in rows]
val = [float(r["val_accuracy"]) * 100 for r in rows]


def draw(ax, c):
    ax.plot(epoch, train, color=c["neutral"], lw=2)
    ax.plot(epoch, val, color=c["accent"], lw=2)
    ax.text(30, train[-1] + 2.5, f"training {train[-1]:.0f}%", ha="right", fontsize=11, color=c["ink"])
    ax.text(30, val[-1] - 6, f"validation {val[-1]:.0f}%", ha="right", fontsize=11, color=c["ink"])
    ax.set_xlim(1, 30)
    ax.set_ylim(50, 105)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")


render(draw, "training-curves", ROOT / "assets",
       title="Historical run: training hit 99%, validation 81%",
       subtitle="Stored output of the 2024 notebook (1,988 images); not re-run")
