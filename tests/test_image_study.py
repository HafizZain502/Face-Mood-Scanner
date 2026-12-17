"""Checks for the read-only review and the baseline, using synthetic shapes (not faces)."""
import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import evaluate_baseline as eb
import historical_log as hl
import review_images as ri

ROOT = Path(__file__).resolve().parents[1]


def _arc_image(rng, up: bool) -> Image.Image:
    img = Image.new("RGB", (64, 64), tuple(int(v) for v in rng.integers(150, 255, 3)))
    d = ImageDraw.Draw(img)
    x, y = rng.integers(8, 20), rng.integers(14, 30)
    box = (x, y, x + 34, y + 24)
    d.arc(box, 20, 160, fill=(0, 0, 0), width=4) if up else d.arc(box, 200, 340, fill=(0, 0, 0), width=4)
    return img


@pytest.fixture()
def toy_dir(tmp_path):
    """SYNTHETIC shapes: an upward or downward arc. Nothing here is a face."""
    rng = np.random.default_rng(0)
    for label, up in (("happy", True), ("sad", False)):
        (tmp_path / label).mkdir()
        for i in range(60):
            _arc_image(rng, up).save(tmp_path / label / f"{i:03d}.png")
    (tmp_path / "happy" / "notes.txt").write_text("not an image")
    Image.new("RGB", (32, 32)).save(tmp_path / "sad" / "anim.gif")
    shutil.copy(tmp_path / "happy" / "000.png", tmp_path / "sad" / "copy_of_happy.png")
    return tmp_path


def _snapshot(root: Path) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_review_and_baseline_never_change_files(toy_dir, tmp_path_factory):
    before = _snapshot(toy_dir)
    out = tmp_path_factory.mktemp("out")
    ri.main([str(toy_dir), "--out", str(out / "manifest.csv")])
    eb.main([str(toy_dir), "--out", str(out / "metrics.json")])
    assert _snapshot(toy_dir) == before


def test_manifest_flags_instead_of_deleting(toy_dir):
    rows = {r["path"]: r for r in ri.build_manifest(toy_dir)}
    assert rows["happy/notes.txt"]["flag"].startswith("unreadable")
    assert "GIF" in rows["sad/anim.gif"]["flag"]
    assert rows["sad/copy_of_happy.png"]["flag"] == "identical file under both labels"
    assert len(rows) == 123


def test_split_is_deterministic_and_keeps_copies_together(toy_dir):
    rows = eb.usable(ri.build_manifest(toy_dir))
    first, second = eb.assign_split(rows), eb.assign_split(list(reversed(rows)))[::-1]
    assert first == second
    by_group = {}
    for r, s in zip(rows, first):
        by_group.setdefault(eb.group_key(r), set()).add(s)
    assert all(len(s) == 1 for s in by_group.values())


def test_baseline_learns_toy_shapes_and_beats_majority(toy_dir):
    res = eb.evaluate(toy_dir)
    assert res["groups_on_both_sides"] == 0
    majority, model = res["results"]
    assert model["accuracy"] > majority["accuracy"]


def test_new_code_contains_no_destructive_calls():
    pattern = re.compile(r"os\.remove|os\.unlink|\.unlink\(|shutil\.rmtree|shutil\.move|os\.rename|\.rename\(")
    for name in ("review_images.py", "evaluate_baseline.py", "historical_log.py"):
        assert not pattern.search((ROOT / name).read_text()), name


def test_historical_log_values():
    out = hl.parse()
    assert len(out["epochs"]) == 30
    assert out["epochs"][-1] == {"loss": 0.0246, "accuracy": 0.9915, "val_loss": 0.9038, "val_accuracy": 0.8073}
    assert out["test_metrics"]["accuracy"] == pytest.approx(0.734375)
    assert out["files_found"] == 1988
