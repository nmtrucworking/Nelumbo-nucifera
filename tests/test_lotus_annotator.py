"""Unit and integration tests for the upgraded multi-seed Lotus BBox Annotator."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import lotus_annotator as la
import lotus_dataset as ld


def _make_touching_seeds_image(path: Path, size: tuple[int, int] = (480, 360)) -> None:
    """Tạo ảnh tổng hợp gồm 2 hạt sen chạm sát nhau + 1 dải viền đen mỏng ở mép trái."""
    w, h = size
    canvas = np.full((h, w, 3), 235, dtype=np.uint8)
    # Dải viền bàn mảnh sát mép trái (cần bị Watershed lọc bỏ)
    canvas[:, :12] = (45, 40, 35)
    # Hai hạt hình elip chạm nhẹ vào nhau ở giữa ảnh
    cv2.ellipse(canvas, (195, 180), (46, 38), 0, 0, 360, (115, 145, 40), -1)
    cv2.ellipse(canvas, (283, 180), (46, 38), 0, 0, 360, (70, 55, 35), -1)
    Image.fromarray(canvas).save(path, format="JPEG", quality=95)


class TestLotusAnnotator(unittest.TestCase):
    def test_watershed_splits_touching_seeds_and_drops_border_strip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "touching.jpg"
            _make_touching_seeds_image(img_path)

            lab_boxes, _, w, h = la.propose_lab(img_path, -1, la.DEFAULT_CONFIG)
            ws_boxes, ws_flags, w2, h2 = la.propose_watershed(img_path, -1, la.DEFAULT_CONFIG)

            self.assertEqual((w, h), (480, 360))
            self.assertEqual((w2, h2), (480, 360))
            # LAB gộp 2 hạt chạm nhau thành 1 + dính cả viền trái; Watershed tách đúng 2 hạt và bỏ dải viền
            self.assertGreaterEqual(len(lab_boxes), 1)
            self.assertEqual(len(ws_boxes), 2, f"Expected 2 split seeds, got {ws_boxes}")
            # Không có bbox nào bám sát mép trái x1 == 0
            self.assertTrue(all(b[1] > 50 for b in ws_boxes), f"Unexpected border box: {ws_boxes}")
            self.assertIn("chưa có lớp", ws_flags)

    def test_approve_sidecar_compatible_with_lotus_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "batch2"
            img_dir.mkdir()
            img_path = img_dir / "multi_01.jpg"
            _make_touching_seeds_image(img_path)
            skip_store = root / "skipped.json"

            state = la.AnnotatorState(
                initial_folder=str(img_dir),
                export_dir=str(root / "export"),
                skip_store_path=skip_store,
                enable_ai=False,
            )
            boxes = [[0, 145, 138, 244, 222], [1, 235, 138, 332, 222]]
            info = state.approve("multi_01.jpg", boxes)
            self.assertTrue(info["reviewed"])
            self.assertFalse(info["skipped"])
            self.assertEqual(info["boxes"], boxes)

            # Kiểm tra tương thích hoàn toàn với lotus_dataset.read_record
            rec = ld.read_record(img_path, root)
            self.assertEqual(rec["boxes"], boxes)
            self.assertEqual(rec["classes"], [0, 1])
            self.assertEqual((rec["width"], rec["height"]), (480, 360))

    def test_skip_persist_unskip_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "batch2"
            img_dir.mkdir()
            img1 = img_dir / "seed_a.jpg"
            img2 = img_dir / "seed_b.jpg"
            _make_touching_seeds_image(img1)
            _make_touching_seeds_image(img2)
            skip_store = root / "annotator_skipped.json"

            state = la.AnnotatorState(
                initial_folder=str(img_dir),
                export_dir=str(root / "export"),
                skip_store_path=skip_store,
                enable_ai=False,
            )
            # Duyệt ảnh 1, bỏ qua ảnh 2
            state.approve("seed_a.jpg", [[0, 145, 138, 244, 222]])
            skip_info = state.skip_item("seed_b.jpg", reason="duplicate", note="Live Photo trùng")
            self.assertTrue(skip_info["skipped"])
            self.assertEqual(skip_info["skip_reason"], "duplicate")
            # Không ghi JSON sidecar vào thư mục ảnh cho ảnh bỏ qua
            self.assertFalse(img2.with_suffix(".json").exists())
            self.assertTrue(skip_store.is_file())

            # Kiểm tra list_items theo từng chế độ
            self.assertEqual(state.list_items(mode="pending")["total_filtered"], 0)
            self.assertEqual(state.list_items(mode="reviewed")["total_filtered"], 1)
            skipped_list = state.list_items(mode="skipped")
            self.assertEqual(skipped_list["total_filtered"], 1)
            self.assertEqual(skipped_list["items"][0]["rel"], "seed_b.jpg")

            # Khởi tạo state mới -> trạng thái bỏ qua vẫn còn
            state2 = la.AnnotatorState(
                initial_folder=str(img_dir),
                export_dir=str(root / "export"),
                skip_store_path=skip_store,
                enable_ai=False,
            )
            summary = state2.summary()
            self.assertEqual(summary["done_count"], 1)
            self.assertEqual(summary["skipped_count"], 1)
            self.assertEqual(summary["pending_count"], 0)

            # Export chỉ xuất ảnh đã duyệt và đếm đúng ảnh bỏ qua
            exp = state2.export_reviewed()
            self.assertEqual(exp["exported"], 1)
            self.assertEqual(exp["skipped_marked"], 1)
            self.assertEqual(exp["errors"], 0)

            # Bỏ qua ảnh từng duyệt phải gỡ JSON sidecar đã duyệt
            state2.skip_item("seed_a.jpg", reason="blurry")
            self.assertFalse(img1.with_suffix(".json").exists())
            self.assertEqual(state2.summary()["done_count"], 0)
            self.assertEqual(state2.summary()["skipped_count"], 2)

            # Khôi phục lại ảnh 2
            restored = state2.unskip_item("seed_b.jpg")
            self.assertFalse(restored["skipped"])
            self.assertEqual(state2.summary()["skipped_count"], 1)
            self.assertEqual(state2.summary()["pending_count"], 1)

    def test_http_api_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "batch2"
            img_dir.mkdir()
            _make_touching_seeds_image(img_dir / "sample.jpg")
            skip_store = root / "skipped.json"

            state = la.AnnotatorState(
                initial_folder=str(img_dir),
                export_dir=str(root / "export"),
                skip_store_path=skip_store,
                enable_ai=False,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), la.make_handler(state))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            try:
                def get_json(path: str) -> dict:
                    with urllib.request.urlopen(base + path) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                def post_json(path: str, payload: dict) -> dict:
                    req = urllib.request.Request(
                        base + path,
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                # HTML loads
                with urllib.request.urlopen(base + "/") as resp:
                    html = resp.read().decode("utf-8")
                self.assertIn("Lotus Annotator", html)
                self.assertIn("proposerModeSelect", html)

                # Summary & pending list
                summ = get_json("/api/summary")
                self.assertEqual(summ["effective_proposer_mode"], "watershed")
                items = get_json("/api/items?mode=pending&limit=8")
                self.assertEqual(len(items["items"]), 1)
                self.assertEqual(len(items["items"][0]["boxes"]), 2)

                # On-demand propose with mode override
                prop_ws = get_json("/api/propose?rel=sample.jpg&mode=watershed")
                self.assertEqual(prop_ws["proposer"], "watershed")
                self.assertEqual(len(prop_ws["boxes"]), 2)

                # Skip -> Unskip -> Approve
                sk = post_json("/api/skip", {"rel": "sample.jpg", "reason": "blurry", "note": "test"})
                self.assertTrue(sk["ok"])
                self.assertEqual(sk["summary"]["skipped_count"], 1)

                usk = post_json("/api/unskip", {"rel": "sample.jpg"})
                self.assertTrue(usk["ok"])
                self.assertEqual(usk["summary"]["skipped_count"], 0)

                ap = post_json(
                    "/api/approve",
                    {
                        "rel": "sample.jpg",
                        "boxes": [[0, 145, 138, 244, 222], [2, 235, 138, 332, 222]],
                        "sig": items["items"][0]["sig"],
                    },
                )
                self.assertTrue(ap["ok"])
                self.assertEqual(ap["summary"]["done_count"], 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_real_lotus_seed_folder_discovery_and_proposals(self) -> None:
        lotus_seed_dir = REPO_ROOT / "dataset" / "multiseed_v2"
        if not lotus_seed_dir.is_dir():
            self.skipTest("dataset/multiseed_v2 not present")
        with tempfile.TemporaryDirectory() as tmp:
            state = la.AnnotatorState(
                initial_folder="dataset/multiseed_v2",
                skip_store_path=Path(tmp) / "skip.json",
                enable_ai=True,
            )
            folders = state.list_available_folders()
            self.assertIn("dataset/multiseed_v2", folders)
            self.assertGreaterEqual(len(state.files), 1)

            sample = lotus_seed_dir / "IMG_7960.jpg"
            if sample.is_file():
                # Watershed mode
                ws = state.get_proposal(sample, force=True, mode_override="watershed")
                self.assertEqual(ws["proposer"], "watershed")
                self.assertEqual(len(ws["boxes"]), 9)

                # AI modes (nếu checkpoint tồn tại trên máy)
                if state.model_proposer.has_models():
                    ai_full = state.get_proposal(sample, force=True, mode_override="ai_full")
                    self.assertEqual(ai_full["proposer"], "ai_full")
                    self.assertEqual(len(ai_full["boxes"]), 9)
                    self.assertTrue(all(b[0] in (0, 1, 2) for b in ai_full["boxes"]))
                    self.assertEqual(len(ai_full["scores"]), 9)

                    ai_box = state.get_proposal(sample, force=True, mode_override="ai_bbox_only")
                    self.assertEqual(ai_box["proposer"], "ai_bbox_only")
                    self.assertEqual(len(ai_box["boxes"]), 9)
                    self.assertTrue(all(b[0] == -1 for b in ai_box["boxes"]))
                    self.assertIn("chưa có lớp", ai_box["flags"])


if __name__ == "__main__":
    unittest.main()
