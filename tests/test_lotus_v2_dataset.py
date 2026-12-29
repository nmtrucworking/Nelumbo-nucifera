"""Unit and contract tests for Dataset v2 (multi-seed 2048 color-preserving)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.lotus_complete_dataset import (
    STANDARD_DIR as V1_DIR,
    STANDARD_FINGERPRINT as V1_FP,
    load_standard_dataset as load_v1,
    prepare_complete_dataset,
)
from scripts.lotus_dataset import digest, prepare_dataset
from scripts.lotus_v2_dataset import (
    V2_STANDARD_DIR,
    audit_v2_dataset,
    build_v2_dataset,
    load_v2_dataset,
)


def _save_img_and_json(path: Path, color: tuple[int, int, int], boxes: list[list[int]], size=(96, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format="JPEG", quality=95)
    rec = {
        "path": path.name,
        "size": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
        "sha256": digest(path),
        "width": size[0],
        "height": size[1],
        "boxes": boxes,
    }
    path.with_suffix(".json").write_text(json.dumps(rec), encoding="utf-8")


class TestLotusV2Dataset(unittest.TestCase):
    def test_synthetic_v2_build_and_leakage_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Build tiny v1 source & v1 complete dataset (size=64 for speed)
            src = root / "dataset"
            colors = [
                ("immature", (30, 180, 40), 0),
                ("mature", (180, 140, 30), 1),
                ("overripe", (45, 35, 30), 2),
            ]
            for folder, base_rgb, cid in colors:
                for i in range(4):
                    rgb = (base_rgb[0] + i * 7, base_rgb[1] + i * 5, base_rgb[2] + i * 3)
                    _save_img_and_json(src / folder / f"{folder}_{i}.jpg", rgb, [[cid, 12, 10, 52, 54]], size=(64, 64))
            _save_img_and_json(src / "test" / "t0.jpg", (11, 22, 33), [[0, 8, 8, 28, 30], [1, 32, 20, 56, 52]], size=(64, 64))

            v1_base = root / "v1_base"
            prepare_dataset(v1_base, source=src, seed=42, val_fraction=0.25)
            v1_complete = root / "v1_complete"
            prepare_complete_dataset(v1_base, v1_complete, train_synth_count=0, val_synth_count=0, size=64, seed=42, workers=1)

            # 2) Add round-2 multi-seed images across 3 disjoint sessions
            r2_dir = src / "multiseed_v2"
            r2_specs = [
                ("r2_tr.jpg", (90, 120, 40), "sess_tr", [[0, 10, 10, 40, 40], [1, 45, 20, 85, 55]]),
                ("r2_va.jpg", (105, 115, 50), "sess_va", [[1, 12, 12, 42, 42], [2, 48, 18, 84, 54]]),
                ("r2_te.jpg", (120, 100, 60), "sess_te", [[0, 8, 14, 38, 44], [2, 46, 16, 86, 56]]),
            ]
            with (r2_dir.parent / "tmp.txt").open("w") as _:
                pass
            r2_dir.mkdir(parents=True, exist_ok=True)
            with (r2_dir / "groups_v2.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["path", "group", "exif_datetime", "camera"])
                for name, rgb, grp, boxes in r2_specs:
                    _save_img_and_json(r2_dir / name, rgb, boxes, size=(96, 64))
                    w.writerow([f"multiseed_v2/{name}", grp, "", "testcam"])

            v2_out = root / "v2_out"
            data = build_v2_dataset(
                v1_dir=v1_complete,
                source_root=src,
                output=v2_out,
                round2_subdir="multiseed_v2",
                session_splits={"sess_tr": "train", "sess_va": "val", "sess_te": "test_v2"},
                include_v1_synthetic=False,
                size=64,
                workers=1,
            )

            # Check counts and evaluation preprocessing rules
            self.assertEqual(data["counts"]["test_v1_total"], 1)
            self.assertEqual(data["counts"]["test_v2_total"], 1)
            r2_val_row = next(r for r in data["splits"]["val"] if r["origin"] == "round2")
            r2_te_row = next(r for r in data["splits"]["test_v2"] if r["origin"] == "round2")
            self.assertEqual(r2_val_row["transform"]["mode"], "letterbox")
            self.assertEqual(r2_te_row["transform"]["mode"], "letterbox")

            # Check all YAML files created
            for yname in ("data.yaml", "data_test_v1.yaml", "data_test_v2.yaml", "data_test_combined.yaml", "data_val_real_multi.yaml"):
                self.assertTrue((v2_out / yname).is_file(), f"Missing {yname}")

            # Refuses overwrite of frozen output
            with self.assertRaises(ValueError):
                build_v2_dataset(
                    v1_dir=v1_complete,
                    source_root=src,
                    output=v2_out,
                    session_splits={"sess_tr": "train", "sess_va": "val", "sess_te": "test_v2"},
                    include_v1_synthetic=False,
                    size=64,
                    workers=1,
                )

            # Audit rejects tampered label
            lbl_path = v2_out / r2_te_row["label"]
            lbl_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_v2_dataset(v2_out)

    def test_real_frozen_v1_untouched_and_v2_verified(self) -> None:
        v1_path = REPO_ROOT / V1_DIR
        v2_path = REPO_ROOT / V2_STANDARD_DIR
        if not v2_path.is_dir():
            self.skipTest(f"{V2_STANDARD_DIR} not built yet")

        # 1) Frozen v1 untouched
        v1_data, v1_fp, _ = load_v1(v1_path)
        self.assertEqual(v1_fp, V1_FP)

        # 2) Frozen v2 passes complete audit
        v2_data, v2_fp = load_v2_dataset(v2_path)
        self.assertEqual(v2_data["v1_source_fingerprint"], V1_FP)
        self.assertEqual(v2_data["counts"]["train_total"], 1245)
        self.assertEqual(v2_data["counts"]["val_real"], 148)
        self.assertEqual(v2_data["counts"]["val_real_multi"], 45)
        self.assertEqual(v2_data["counts"]["test_v1_total"], 39)
        self.assertEqual(v2_data["counts"]["test_v1_boxes"], 165)
        self.assertEqual(v2_data["counts"]["test_v2_total"], 53)
        self.assertEqual(v2_data["counts"]["test_v2_boxes"], 428)
        self.assertEqual(v2_data["counts"]["total_images"], 1565)
        self.assertEqual(v2_data["counts"]["total_boxes"], 14040)

        # 3) Byte-for-byte identity of test_v1 against frozen v1 test
        v1_test_hashes = sorted(r["image_sha256"] for r in v1_data["splits"]["test"])
        v2_test_v1_hashes = sorted(r["image_sha256"] for r in v2_data["splits"]["test_v1"])
        self.assertEqual(v1_test_hashes, v2_test_v1_hashes)


if __name__ == "__main__":
    unittest.main()
