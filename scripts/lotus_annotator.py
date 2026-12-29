#!/usr/bin/env python3
"""Lotus BBox Annotator — công cụ gán nhãn bbox đa hạt chạy trực tiếp trên máy.

Tương thích hoàn toàn định dạng JSON sidecar cạnh ảnh của `lotus_dataset.py` và `lotus_preprocess.py`:
  <image>.jpg -> <image>.json  ({'path', 'size', 'mtime_ns', 'sha256', 'width', 'height', 'boxes'})

Trạng thái bỏ qua/loại ảnh được lưu riêng trong `storage/annotator_skipped.json`
để không ảnh hưởng cấu trúc thư mục ảnh và các script kiểm tra sidecar JSON.

Chạy:
  .venv/bin/python scripts/lotus_annotator.py --folder dataset/temp/lotus-seed
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import socket
import sys
import threading
import webbrowser
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
UI_HTML_PATH = SCRIPTS_DIR / "annotator_ui.html"
DEFAULT_SKIP_STORE = REPO_ROOT / "storage" / "annotator_skipped.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

CLASSES: dict[str, int] = {"immature": 0, "mature": 1, "overripe": 2}
NAMES: dict[int, str] = {v: k for k, v in CLASSES.items()}
EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PROPOSER_MODES: set[str] = {"ai_full", "ai_bbox_only", "watershed", "lab"}
SKIP_REASONS: dict[str, str] = {
    "duplicate": "Ảnh trùng / Live Photo",
    "blurry": "Ảnh mờ / rung",
    "bad_frame": "Hạt bị cắt / lỗi nền",
    "other": "Lý do khác",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "proposer_mode": "ai_full",
    "ai_model": "YOLO26x",
    "ai_conf": 0.30,
    "ai_iou": 0.50,
    "ai_imgsz": 1024,
    "ai_low_conf_warn": 0.60,
    "max_side": 1280,
    "min_area_frac": 0.0007,
    "min_lab_distance": 13.0,
    "open_kernel": 5,
    "close_kernel": 5,
    "padding": 0.01,
    "watershed_peak_ratio": 0.48,
    "watershed_radius_scale": 0.65,
}


class LRUCache:
    """Thread-safe LRU cache cho thumbnail, ảnh xem trước và đề xuất bbox."""

    def __init__(self, maxsize: int = 512) -> None:
        self._maxsize = maxsize
        self._data: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self._maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


def record_path(path: Path) -> Path:
    return path.with_suffix(".json")


def fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def image_dimensions(path: Path) -> tuple[int, int]:
    """Đọc (width, height) sau chuẩn hóa EXIF mà không cần giải mã toàn bộ pixel."""
    with Image.open(path) as im:
        w, h = im.size
        if im.getexif().get(274, 1) in (5, 6, 7, 8):
            w, h = h, w
        return w, h


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def load_rgb_resized(path: Path, max_side: int) -> tuple[np.ndarray, int, int]:
    """Đọc ảnh RGB đã thu nhỏ nhanh bằng JPEG draft, trả về (rgb_small, orig_w, orig_h)."""
    with Image.open(path) as im:
        orig_w, orig_h = im.size
        orient = im.getexif().get(274, 1)
        if orient in (5, 6, 7, 8):
            orig_w, orig_h = orig_h, orig_w
        if max_side > 0 and max(orig_w, orig_h) > max_side:
            try:
                im.draft("RGB", (max_side * 2, max_side * 2))
            except Exception:
                pass
        im_t = ImageOps.exif_transpose(im).convert("RGB")
        if max_side > 0 and max(im_t.size) > max_side:
            im_t.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.array(im_t), orig_w, orig_h


def valid_boxes(boxes: list[Any], w: int, h: int) -> bool:
    if not boxes:
        return False
    for b in boxes:
        if not isinstance(b, (list, tuple)) or len(b) != 5:
            return False
        cid, x1, y1, x2, y2 = b
        if isinstance(cid, bool) or cid not in NAMES:
            return False
        if any(isinstance(v, bool) for v in (x1, y1, x2, y2)):
            return False
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            return False
    return True


def box_iou(a: list[int], b: list[int]) -> float:
    ix1 = max(a[1], b[1])
    iy1 = max(a[2], b[2])
    ix2 = min(a[3], b[3])
    iy2 = min(a[4], b[4])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, a[3] - a[1]) * max(0, a[4] - a[2])
    area_b = max(0, b[3] - b[1]) * max(0, b[4] - b[2])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def high_overlap_exists(boxes: list[list[int]], iou_threshold: float = 0.55) -> bool:
    n = len(boxes)
    for i in range(n):
        for j in range(i + 1, n):
            if box_iou(boxes[i], boxes[j]) > iou_threshold:
                return True
    return False


def foreground_mask(rgb: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    h, w = rgb.shape[:2]
    max_side = int(cfg["max_side"])
    scale = min(1.0, max_side / max(h, w))
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    b = max(1, round(min(sh, sw) * 0.025))
    border = np.concatenate(
        [
            lab[:b].reshape(-1, 3),
            lab[-b:].reshape(-1, 3),
            lab[:, :b].reshape(-1, 3),
            lab[:, -b:].reshape(-1, 3),
        ]
    )
    dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    threshold, _ = cv2.threshold(
        np.clip(dist, 0, 255).astype(np.uint8),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    mask = (dist > max(float(cfg["min_lab_distance"]), float(threshold))).astype(np.uint8) * 255
    for op, kernel in [
        (cv2.MORPH_OPEN, int(cfg["open_kernel"])),
        (cv2.MORPH_CLOSE, int(cfg["close_kernel"])),
    ]:
        if kernel > 1:
            mask = cv2.morphologyEx(
                mask, op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
            )
    return mask


def _scale_box(
    x: int,
    y: int,
    bw: int,
    bh: int,
    cid: int,
    image_size: tuple[int, int],
    mask_size: tuple[int, int],
    padding: float,
) -> list[int]:
    w, h = image_size
    sw, sh = mask_size
    return [
        int(cid),
        max(0, math.floor((x - bw * padding) * w / sw)),
        max(0, math.floor((y - bh * padding) * h / sh)),
        min(w, math.ceil((x + bw * (1 + padding)) * w / sw)),
        min(h, math.ceil((y + bh * (1 + padding)) * h / sh)),
    ]


def component_box(
    component: np.ndarray,
    cid: int,
    image_size: tuple[int, int],
    mask_size: tuple[int, int],
    padding: float,
) -> list[int]:
    x, y, bw, bh, _ = component
    return _scale_box(int(x), int(y), int(bw), int(bh), cid, image_size, mask_size, padding)


def component_flags(component: np.ndarray, mask_size: tuple[int, int]) -> list[str]:
    x, y, bw, bh, _ = component
    sw, sh = mask_size
    flags: list[str] = []
    if x == 0 or y == 0 or x + bw >= sw or y + bh >= sh:
        flags.append("bbox chạm biên")
    if bw * bh > 0.45 * sw * sh:
        flags.append("bbox lớn, kiểm tra gộp hạt")
    return flags


def propose_lab(
    path: Path, cid: int, cfg: dict[str, Any]
) -> tuple[list[list[int]], list[str], int, int]:
    """Đề xuất bbox cổ điển theo khoảng cách màu LAB và connected components."""
    rgb_small, orig_w, orig_h = load_rgb_resized(path, int(cfg["max_side"]))
    mask = foreground_mask(rgb_small, cfg)
    sh, sw = mask.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    min_area = float(cfg["min_area_frac"]) * sh * sw
    padding = float(cfg["padding"])

    boxes: list[list[int]] = []
    flags: list[str] = []
    for component in stats[1:]:
        if component[4] < min_area:
            continue
        box = component_box(component, cid, (orig_w, orig_h), (sw, sh), padding)
        if box[3] <= box[1] or box[4] <= box[2]:
            continue
        boxes.append(box)
        flags.extend(component_flags(component, (sw, sh)))
    if not boxes:
        flags.append("không tìm được bbox")
    if cid == -1:
        flags.append("chưa có lớp")
    boxes.sort(key=lambda q: (q[2], q[1]))
    return boxes, sorted(set(flags)), orig_w, orig_h


def propose_watershed(
    path: Path, cid: int, cfg: dict[str, Any]
) -> tuple[list[list[int]], list[str], int, int]:
    """Đề xuất bbox LAB kết hợp Distance-Transform + Watershed để tách hạt chạm nhau."""
    rgb_small, orig_w, orig_h = load_rgb_resized(path, int(cfg["max_side"]))
    mask = foreground_mask(rgb_small, cfg)
    sh, sw = mask.shape
    min_area = float(cfg["min_area_frac"]) * sh * sw
    padding = float(cfg["padding"])
    peak_ratio = max(0.25, min(0.85, float(cfg.get("watershed_peak_ratio", 0.48))))
    radius_scale = max(0.35, min(1.0, float(cfg.get("watershed_radius_scale", 0.65))))

    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dt_smooth = cv2.GaussianBlur(dt, (0, 0), 3.0)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    boxes: list[list[int]] = []
    flags: list[str] = []

    for idx in range(1, num):
        x, y, bw, bh, area = [int(v) for v in stats[idx]]
        if area < min_area:
            continue
        touches_border = x == 0 or y == 0 or x + bw >= sw or y + bh >= sh
        aspect = max(bw, bh) / max(1, min(bw, bh))
        # Loại dải viền bàn / mép giấy mảnh bám sát cạnh ảnh
        if touches_border and aspect > 5.0:
            continue

        sub_mask = (labels[y : y + bh, x : x + bw] == idx).astype(np.uint8) * 255
        sub_dt = dt_smooth[y : y + bh, x : x + bw]
        max_dt = float(sub_dt.max())
        if max_dt < 5.0:
            continue

        rad = max(5, int(round(max_dt * radius_scale)))
        ksize = rad * 2 + 1
        dil = cv2.dilate(sub_dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
        peaks = ((sub_dt == dil) & (sub_dt > max_dt * peak_ratio) & (sub_mask > 0)).astype(
            np.uint8
        )
        n_peaks, peak_labels = cv2.connectedComponents(peaks)

        sub_regions: list[tuple[int, int, int, int]] = []
        if n_peaks <= 2:
            sub_regions.append((x, y, bw, bh))
        else:
            markers = np.zeros_like(peak_labels, dtype=np.int32)
            markers[sub_mask == 0] = 1
            for p_id in range(1, n_peaks):
                markers[peak_labels == p_id] = p_id + 1
            dt_u8 = np.clip(255.0 * (1.0 - sub_dt / max(1e-6, max_dt)), 0, 255).astype(np.uint8)
            ws_img = cv2.merge([dt_u8, dt_u8, dt_u8])
            cv2.watershed(ws_img, markers)
            for p_id in range(2, n_peaks + 1):
                ys, xs = np.where((markers == p_id) & (sub_mask > 0))
                if len(xs) < min_area * 0.45:
                    continue
                rx = x + int(xs.min())
                ry = y + int(ys.min())
                rbw = int(xs.max() - xs.min()) + 1
                rbh = int(ys.max() - ys.min()) + 1
                sub_regions.append((rx, ry, rbw, rbh))
            if not sub_regions:
                sub_regions.append((x, y, bw, bh))

        for rx, ry, rbw, rbh in sub_regions:
            box = _scale_box(rx, ry, rbw, rbh, cid, (orig_w, orig_h), (sw, sh), padding)
            if box[3] <= box[1] or box[4] <= box[2]:
                continue
            boxes.append(box)
            if rx == 0 or ry == 0 or rx + rbw >= sw or ry + rbh >= sh:
                flags.append("bbox chạm biên")
            if rbw * rbh > 0.45 * sw * sh:
                flags.append("bbox lớn, kiểm tra gộp hạt")

    if not boxes:
        flags.append("không tìm được bbox")
    if cid == -1:
        flags.append("chưa có lớp")
    if high_overlap_exists(boxes):
        flags.append("chồng lấn cao")
    boxes.sort(key=lambda q: (q[2], q[1]))
    return boxes, sorted(set(flags)), orig_w, orig_h


class ModelProposer:
    """Thread-safe AI proposer dùng các checkpoint đã huấn luyện trong dự án."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        self._lock = threading.Lock()
        self._loaded_id: str | None = None
        self._model: Any = None
        self._device: str = "cpu"
        self._is_rtdetr: bool = False
        self._models: list[dict[str, str]] = self._discover_models()

    def _discover_models(self) -> list[dict[str, str]]:
        found: list[dict[str, str]] = []
        seen_paths: set[str] = set()
        try:
            from lotus_models import MODEL_SPECS, default_checkpoint

            for model_id in ("YOLO26x", "YOLO11n", "YOLOv8n", "RT-DETR-X"):
                if model_id not in MODEL_SPECS:
                    continue
                ckpt = default_checkpoint(self.repo_root, model_id)
                if ckpt.is_file():
                    resolved = str(ckpt.resolve())
                    seen_paths.add(resolved)
                    tag = ckpt.parent.parent.parent.name
                    found.append(
                        {
                            "id": model_id,
                            "label": f"{model_id} ({tag})",
                            "path": resolved,
                            "registered": "true",
                        }
                    )
        except Exception:
            pass
        return found

    def list_models(self) -> list[dict[str, str]]:
        return [{"id": m["id"], "label": m["label"]} for m in self._models]

    def has_models(self) -> bool:
        return bool(self._models)

    def resolve_model_id(self, preferred: str) -> str | None:
        if not self._models:
            return None
        for m in self._models:
            if m["id"] == preferred:
                return preferred
        return self._models[0]["id"]

    def _ensure_loaded_locked(self, model_id: str) -> None:
        resolved_id = self.resolve_model_id(model_id)
        if resolved_id is None:
            raise RuntimeError("Không tìm thấy checkpoint AI đã huấn luyện trong runs/detect/.")
        if self._model is not None and self._loaded_id == resolved_id:
            return
        entry = next(m for m in self._models if m["id"] == resolved_id)
        import torch
        from lotus_models import load_detector, load_registered

        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

        if entry.get("registered") == "true":
            model = load_registered(resolved_id, entry["path"])
        else:
            model = load_detector(entry["path"])

        self._model = model
        self._loaded_id = resolved_id
        self._device = device
        self._is_rtdetr = resolved_id.lower().startswith("rt-detr") or resolved_id.lower().startswith(
            "rtdetr"
        )

    def propose(
        self,
        path: Path,
        folder_cid: int,
        cfg: dict[str, Any],
        bbox_only: bool = False,
    ) -> tuple[list[list[int]], list[float], list[str], int, int]:
        imgsz = max(320, min(2048, int(cfg.get("ai_imgsz", 1024))))
        conf = max(0.05, min(0.95, float(cfg.get("ai_conf", 0.30))))
        iou = max(0.10, min(0.95, float(cfg.get("ai_iou", 0.50))))
        low_conf_warn = float(cfg.get("ai_low_conf_warn", 0.60))
        model_id = str(cfg.get("ai_model", "YOLO26x"))

        # Đọc bản thu nhỏ nhanh ngoài lock để không chặn suy luận
        rgb_small, orig_w, orig_h = load_rgb_resized(path, max(1280, imgsz))
        sh, sw = rgb_small.shape[:2]
        bgr = rgb_small[:, :, ::-1]

        with self._lock:
            self._ensure_loaded_locked(model_id)
            kwargs: dict[str, Any] = {
                "imgsz": imgsz,
                "conf": conf,
                "iou": iou,
                "max_det": 300,
                "device": self._device,
                "verbose": False,
            }
            if not self._is_rtdetr:
                kwargs["agnostic_nms"] = True
            res = self._model.predict(bgr, **kwargs)[0]

        paired: list[tuple[list[int], float]] = []
        flags: list[str] = []
        raw_boxes = res.boxes
        if raw_boxes is not None and len(raw_boxes) > 0:
            xyxy_list = raw_boxes.xyxy.tolist()
            cls_list = raw_boxes.cls.tolist()
            conf_list = raw_boxes.conf.tolist()
            sx = orig_w / sw
            sy = orig_h / sh
            for xyxy, cls_val, score in zip(xyxy_list, cls_list, conf_list):
                bx1, by1, bx2, by2 = xyxy
                x1 = max(0, min(orig_w - 1, int(round(bx1 * sx))))
                y1 = max(0, min(orig_h - 1, int(round(by1 * sy))))
                x2 = max(0, min(orig_w, int(round(bx2 * sx))))
                y2 = max(0, min(orig_h, int(round(by2 * sy))))
                if x2 <= x1 or y2 <= y1:
                    continue
                pred_cid = int(cls_val) if int(cls_val) in NAMES else -1
                cid = folder_cid if bbox_only else pred_cid
                paired.append(([cid, x1, y1, x2, y2], round(float(score), 3)))
                if x1 <= 2 or y1 <= 2 or x2 >= orig_w - 2 or y2 >= orig_h - 2:
                    flags.append("bbox chạm biên")

        paired.sort(key=lambda pair: (pair[0][2], pair[0][1]))
        boxes = [p[0] for p in paired]
        scores = [p[1] for p in paired]

        if not boxes:
            flags.append("không tìm được bbox")
        if bbox_only:
            if folder_cid == -1:
                flags.append("chưa có lớp")
        else:
            if scores and min(scores) < low_conf_warn:
                flags.append("AI độ tin cậy thấp")
        if high_overlap_exists(boxes):
            flags.append("chồng lấn cao")
        return boxes, scores, sorted(set(flags)), orig_w, orig_h


def propose_from_path(
    path: Path,
    cid: int,
    cfg: dict[str, Any],
    model_proposer: ModelProposer | None = None,
    mode_override: str | None = None,
) -> tuple[list[list[int]], list[str], int, int]:
    """Đề xuất bbox theo cấu hình hiện tại (giữ tương thích API cũ trả về 4 phần tử)."""
    boxes, _, flags, orig_w, orig_h, _ = propose_detailed(
        path, cid, cfg, model_proposer=model_proposer, mode_override=mode_override
    )
    return boxes, flags, orig_w, orig_h


def propose_detailed(
    path: Path,
    cid: int,
    cfg: dict[str, Any],
    model_proposer: ModelProposer | None = None,
    mode_override: str | None = None,
) -> tuple[list[list[int]], list[float] | None, list[str], int, int, str]:
    """Đề xuất bbox đầy đủ gồm (boxes, scores, flags, width, height, used_mode)."""
    mode = mode_override or str(cfg.get("proposer_mode", "watershed"))
    if mode not in PROPOSER_MODES:
        mode = "watershed"

    if mode in ("ai_full", "ai_bbox_only"):
        if model_proposer is not None and model_proposer.has_models():
            boxes, scores, flags, w, h = model_proposer.propose(
                path, cid, cfg, bbox_only=(mode == "ai_bbox_only")
            )
            return boxes, scores, flags, w, h, mode
        # Fallback an toàn nếu không có trọng số AI
        boxes, flags, w, h = propose_watershed(path, cid, cfg)
        flags = sorted(set(flags + ["không có model AI — dùng Watershed"]))
        return boxes, None, flags, w, h, "watershed"

    if mode == "lab":
        boxes, flags, w, h = propose_lab(path, cid, cfg)
        return boxes, None, flags, w, h, "lab"

    boxes, flags, w, h = propose_watershed(path, cid, cfg)
    return boxes, None, flags, w, h, "watershed"


def yolo_text(boxes: list[list[int]], w: int, h: int) -> str:
    if not valid_boxes(boxes, w, h):
        raise ValueError("Invalid bounding boxes")
    return "".join(
        f"{cid} {(x1 + x2) / (2 * w):.8f} {(y1 + y2) / (2 * h):.8f} "
        f"{(x2 - x1) / w:.8f} {(y2 - y1) / h:.8f}\n"
        for cid, x1, y1, x2, y2 in boxes
    )


class AnnotatorState:
    """Quản lý thư mục ảnh đang mở, cache đề xuất, lưu nhãn JSON, bỏ qua ảnh và xuất YOLO."""

    def __init__(
        self,
        initial_folder: str,
        export_dir: str = "yolo_annotated",
        skip_store_path: Path | None = None,
        enable_ai: bool = True,
    ) -> None:
        self.lock = threading.RLock()
        self.config: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.export_dir = (REPO_ROOT / export_dir).resolve()
        self.skip_store_path = (skip_store_path or DEFAULT_SKIP_STORE).resolve()
        self.dataset: Path = REPO_ROOT
        self.files: list[Path] = []
        self.rel_map: dict[str, Path] = {}
        self._generation: int = 0

        self.model_proposer = ModelProposer(REPO_ROOT) if enable_ai else ModelProposer(Path("/nonexistent"))
        if self.model_proposer.has_models():
            resolved = self.model_proposer.resolve_model_id(str(self.config["ai_model"]))
            if resolved:
                self.config["ai_model"] = resolved
        else:
            self.config["proposer_mode"] = "watershed"

        self._skipped: dict[str, dict[str, Any]] = self._load_skipped_store()

        self._record_cache = LRUCache(maxsize=4096)
        self._proposal_cache = LRUCache(maxsize=1024)
        self._image_cache = LRUCache(maxsize=256)
        self._pool = ThreadPoolExecutor(max_workers=max(2, min(6, os.cpu_count() or 4)))

        self.set_folder(initial_folder)

    def _effective_proposer_mode(self) -> str:
        mode = str(self.config.get("proposer_mode", "watershed"))
        if mode in ("ai_full", "ai_bbox_only") and not self.model_proposer.has_models():
            return "watershed"
        return mode

    def _config_key(self, mode_override: str | None = None) -> tuple[Any, ...]:
        mode = mode_override or self._effective_proposer_mode()
        return (
            mode,
            str(self.config["ai_model"]),
            round(float(self.config["ai_conf"]), 4),
            round(float(self.config["ai_iou"]), 4),
            int(self.config["ai_imgsz"]),
            round(float(self.config["ai_low_conf_warn"]), 4),
            int(self.config["max_side"]),
            float(self.config["min_area_frac"]),
            float(self.config["min_lab_distance"]),
            int(self.config["open_kernel"]),
            int(self.config["close_kernel"]),
            float(self.config["padding"]),
            float(self.config["watershed_peak_ratio"]),
            float(self.config["watershed_radius_scale"]),
        )

    def _load_skipped_store(self) -> dict[str, dict[str, Any]]:
        if not self.skip_store_path.is_file():
            return {}
        try:
            data = json.loads(self.skip_store_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
        return {}

    def _save_skipped_store(self) -> None:
        self.skip_store_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.skip_store_path.with_name(self.skip_store_path.name + ".tmp")
        temp.write_text(
            json.dumps(self._skipped, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temp.replace(self.skip_store_path)

    def _skip_key(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            return resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return str(resolved)

    def get_skip(self, path: Path) -> dict[str, Any] | None:
        key = self._skip_key(path)
        with self.lock:
            entry = self._skipped.get(key)
            return dict(entry) if entry is not None else None

    def _dir_has_images(self, directory: Path) -> bool:
        for p in directory.rglob("*"):
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTS:
                return True
        return False

    def list_available_folders(self) -> list[str]:
        candidates: list[str] = []
        dataset_root = REPO_ROOT / "dataset"
        if dataset_root.is_dir():
            if self._dir_has_images(dataset_root):
                candidates.append("dataset")
            for child in sorted(dataset_root.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                if self._dir_has_images(child):
                    candidates.append(f"dataset/{child.name}")
                for grand in sorted(child.iterdir()):
                    if not grand.is_dir() or grand.name.startswith("."):
                        continue
                    if self._dir_has_images(grand):
                        candidates.append(f"dataset/{child.name}/{grand.name}")
        cur_rel = self.display_folder()
        if cur_rel not in candidates:
            candidates.insert(0, cur_rel)
        return candidates

    def display_folder(self) -> str:
        try:
            return self.dataset.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return str(self.dataset)

    def set_folder(self, folder: str) -> dict[str, Any]:
        target = Path(folder).expanduser()
        if not target.is_absolute():
            target = (REPO_ROOT / target).resolve()
        else:
            target = target.resolve()

        if not target.is_dir():
            raise ValueError(f"Không tìm thấy thư mục ảnh: {target}")
        if self.export_dir.is_relative_to(target):
            raise ValueError("Thư mục xuất YOLO cần nằm ngoài kho ảnh.")

        files = sorted(
            p
            for p in target.rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and p.suffix.lower() in EXTS
            and not any(part.startswith(".") for part in p.relative_to(target).parts)
        )
        if not files:
            raise ValueError(f"Không có ảnh hợp lệ trong {target}")
        if len({p.with_suffix(".json") for p in files}) != len(files):
            raise ValueError("Có ảnh trùng tên gốc khác đuôi; đổi tên trước khi gán nhãn.")

        with self.lock:
            self._generation += 1
            self.dataset = target
            self.files = files
            self.rel_map = {self.relative(p): p for p in files}
            self._image_cache.clear()

        return self.summary()

    def relative(self, path: Path) -> str:
        return path.relative_to(self.dataset).as_posix()

    def resolve_rel(self, rel: str) -> Path:
        with self.lock:
            path = self.rel_map.get(rel)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh: {rel}")
        return path

    def folder_class(self, path: Path) -> int:
        parts = path.relative_to(self.dataset).parts
        return CLASSES.get(parts[0], -1) if len(parts) > 1 else -1

    def get_record(self, path: Path, verify: bool = False) -> dict[str, Any] | None:
        f = record_path(path)
        if not f.exists():
            return None
        try:
            fs = f.stat()
            sig = (str(f), fs.st_size, fs.st_mtime_ns, fs.st_ctime_ns)
            rec = self._record_cache.get(sig)
            if rec is None:
                rec = json.loads(f.read_text(encoding="utf-8"))
                self._record_cache.set(sig, rec)
            st = path.stat()
            if rec["size"] != st.st_size:
                return None
            if (verify or rec["mtime_ns"] != st.st_mtime_ns) and rec["sha256"] != fingerprint(path):
                return None
            return rec
        except (ValueError, OSError, KeyError):
            return None

    def get_proposal(
        self,
        path: Path,
        force: bool = False,
        mode_override: str | None = None,
    ) -> dict[str, Any]:
        st = path.stat()
        cid = self.folder_class(path)
        with self.lock:
            cfg = dict(self.config)
            cfg_key = self._config_key(mode_override)
        key = (str(path), st.st_size, st.st_mtime_ns, cid, cfg_key)
        if not force:
            cached = self._proposal_cache.get(key)
            if cached is not None:
                return cached
        boxes, scores, flags, w, h, used_mode = propose_detailed(
            path,
            cid,
            cfg,
            model_proposer=self.model_proposer,
            mode_override=mode_override,
        )
        result = {
            "boxes": boxes,
            "scores": scores,
            "flags": flags,
            "proposer": used_mode,
            "width": w,
            "height": h,
            "valid": (not flags) and valid_boxes(boxes, w, h),
            "sig": [str(st.st_size), str(st.st_mtime_ns)],
        }
        self._proposal_cache.set(key, result)
        return result

    def get_item_info(self, path: Path, include_proposal: bool = True) -> dict[str, Any]:
        rel = self.relative(path)
        st = path.stat()
        rec = self.get_record(path)
        skip = self.get_skip(path)
        if rec is not None:
            w, h = int(rec["width"]), int(rec["height"])
            boxes = [list(b) for b in rec["boxes"]]
            return {
                "rel": rel,
                "reviewed": True,
                "skipped": False,
                "skip_reason": "",
                "skip_note": "",
                "folder_class": self.folder_class(path),
                "width": w,
                "height": h,
                "boxes": boxes,
                "scores": None,
                "proposer": "saved",
                "flags": [],
                "valid": valid_boxes(boxes, w, h),
                "sig": [str(st.st_size), str(st.st_mtime_ns)],
            }
        if skip is not None:
            w, h = image_dimensions(path)
            return {
                "rel": rel,
                "reviewed": False,
                "skipped": True,
                "skip_reason": str(skip.get("reason", "other")),
                "skip_note": str(skip.get("note", "")),
                "folder_class": self.folder_class(path),
                "width": w,
                "height": h,
                "boxes": [],
                "scores": None,
                "proposer": "skipped",
                "flags": [SKIP_REASONS.get(str(skip.get("reason", "other")), "Đã bỏ qua")],
                "valid": False,
                "sig": [str(st.st_size), str(st.st_mtime_ns)],
            }
        if include_proposal:
            prop = self.get_proposal(path)
            return {
                "rel": rel,
                "reviewed": False,
                "skipped": False,
                "skip_reason": "",
                "skip_note": "",
                "folder_class": self.folder_class(path),
                "width": prop["width"],
                "height": prop["height"],
                "boxes": [list(b) for b in prop["boxes"]],
                "scores": list(prop["scores"]) if prop.get("scores") is not None else None,
                "proposer": prop.get("proposer", self._effective_proposer_mode()),
                "flags": list(prop["flags"]),
                "valid": prop["valid"],
                "sig": prop["sig"],
            }
        w, h = image_dimensions(path)
        return {
            "rel": rel,
            "reviewed": False,
            "skipped": False,
            "skip_reason": "",
            "skip_note": "",
            "folder_class": self.folder_class(path),
            "width": w,
            "height": h,
            "boxes": [],
            "scores": None,
            "proposer": "none",
            "flags": [],
            "valid": False,
            "sig": [str(st.st_size), str(st.st_mtime_ns)],
        }

    def _prefetch_proposal(self, path: Path, generation: int) -> None:
        if self._generation != generation:
            return
        if self.get_record(path) is not None or self.get_skip(path) is not None:
            return
        try:
            self.get_proposal(path)
        except Exception:
            pass

    def list_items(
        self,
        mode: str = "pending",
        label_filter: int | None = None,
        offset: int = 0,
        limit: int = 16,
        search: str = "",
    ) -> dict[str, Any]:
        with self.lock:
            files = list(self.files)
            generation = self._generation
            eff_mode = self._effective_proposer_mode()

        q = search.strip().lower()
        filtered: list[Path] = []
        done_count = 0
        skipped_count = 0
        for p in files:
            rec = self.get_record(p)
            is_done = rec is not None
            is_skipped = (not is_done) and (self.get_skip(p) is not None)
            if is_done:
                done_count += 1
            elif is_skipped:
                skipped_count += 1
            if mode == "pending" and (is_done or is_skipped):
                continue
            if mode == "reviewed" and not is_done:
                continue
            if mode == "skipped" and not is_skipped:
                continue
            if label_filter is not None:
                if rec is not None:
                    labels = {b[0] for b in rec["boxes"]}
                else:
                    labels = {self.folder_class(p)}
                if label_filter not in labels:
                    continue
            if q and q not in self.relative(p).lower():
                continue
            filtered.append(p)

        total_filtered = len(filtered)
        offset = max(0, min(offset, max(0, total_filtered - 1))) if total_filtered else 0
        page_paths = filtered[offset : offset + limit]

        include_prop = mode != "skipped"
        if eff_mode in ("ai_full", "ai_bbox_only") and include_prop:
            # Suy luận AI tuần tự theo lock để tránh tranh chấp MPS/GPU, vẫn giải mã nhanh
            items = [self.get_item_info(p, include_proposal=True) for p in page_paths]
        else:
            items = list(
                self._pool.map(lambda p: self.get_item_info(p, include_proposal=include_prop), page_paths)
            )

        # Prefetch lô kế tiếp ở background (giới hạn ít hơn khi chạy AI để không nghẽn)
        prefetch_count = min(limit, 4 if eff_mode in ("ai_full", "ai_bbox_only") else 16)
        next_paths = filtered[offset + limit : offset + limit + prefetch_count]
        if next_paths and mode == "pending":
            for np_path in next_paths:
                self._pool.submit(self._prefetch_proposal, np_path, generation)

        return {
            "folder": self.display_folder(),
            "total_files": len(files),
            "done_count": done_count,
            "skipped_count": skipped_count,
            "pending_count": max(0, len(files) - done_count - skipped_count),
            "total_filtered": total_filtered,
            "offset": offset,
            "limit": limit,
            "items": items,
            "all_rels": [self.relative(p) for p in filtered],
        }

    def approve(
        self,
        rel: str,
        boxes: list[list[int]],
        expected_sig: list[Any] | None = None,
    ) -> dict[str, Any]:
        path = self.resolve_rel(rel)
        w, h = image_dimensions(path)
        clean_boxes = [[int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(b[4])] for b in boxes]
        if not valid_boxes(clean_boxes, w, h):
            raise ValueError("Cần ít nhất 1 bbox hợp lệ và class ID từ 0–2.")

        st = path.stat()
        if expected_sig is not None:
            exp_size, exp_mtime = expected_sig[0], expected_sig[1]
            same_size = int(exp_size) == st.st_size
            if isinstance(exp_mtime, str):
                same_mtime = int(exp_mtime) == st.st_mtime_ns
            else:
                same_mtime = abs(int(exp_mtime) - st.st_mtime_ns) <= 1024
            if not (same_size and same_mtime):
                raise ValueError("Ảnh đã thay đổi trên đĩa, hãy tải lại trước khi duyệt.")

        record = {
            "path": self.relative(path),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": fingerprint(path),
            "width": w,
            "height": h,
            "boxes": clean_boxes,
        }
        target = record_path(path)
        temp = target.with_name(target.name + ".tmp")
        temp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        temp.replace(target)

        # Nếu ảnh từng bị đánh dấu bỏ qua, xóa cờ bỏ qua khi đã duyệt
        key = self._skip_key(path)
        with self.lock:
            if key in self._skipped:
                del self._skipped[key]
                self._save_skipped_store()

        return self.get_item_info(path, include_proposal=False)

    def unapprove(self, rel: str) -> dict[str, Any]:
        path = self.resolve_rel(rel)
        target = record_path(path)
        if target.exists():
            target.unlink()
        return self.get_item_info(path, include_proposal=True)

    def skip_item(self, rel: str, reason: str = "other", note: str = "") -> dict[str, Any]:
        path = self.resolve_rel(rel)
        clean_reason = reason if reason in SKIP_REASONS else "other"
        clean_note = str(note or "").strip()[:300]
        # Đảm bảo ảnh bị loại không đồng thời tồn tại JSON đã duyệt
        target = record_path(path)
        if target.exists():
            target.unlink()
        key = self._skip_key(path)
        with self.lock:
            self._skipped[key] = {
                "reason": clean_reason,
                "note": clean_note,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save_skipped_store()
        return self.get_item_info(path, include_proposal=False)

    def unskip_item(self, rel: str) -> dict[str, Any]:
        path = self.resolve_rel(rel)
        key = self._skip_key(path)
        with self.lock:
            if key in self._skipped:
                del self._skipped[key]
                self._save_skipped_store()
        return self.get_item_info(path, include_proposal=True)

    def render_jpeg(self, rel: str, max_side: int, quality: int = 86) -> bytes:
        path = self.resolve_rel(rel)
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns, max_side, quality)
        cached = self._image_cache.get(key)
        if cached is not None:
            return cached

        rgb, _, _ = load_rgb_resized(path, max_side)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        data = buf.getvalue()
        self._image_cache.set(key, data)
        return data

    def summary(self) -> dict[str, Any]:
        with self.lock:
            files = list(self.files)
            cfg = dict(self.config)
            eff_mode = self._effective_proposer_mode()
        done = 0
        skipped = 0
        box_counts: Counter[str] = Counter()
        for p in files:
            rec = self.get_record(p)
            if rec is not None:
                done += 1
                for b in rec["boxes"]:
                    box_counts[NAMES.get(b[0], "?")] += 1
            elif self.get_skip(p) is not None:
                skipped += 1
        return {
            "folder": self.display_folder(),
            "dataset_abs": str(self.dataset),
            "folders": self.list_available_folders(),
            "total_files": len(files),
            "done_count": done,
            "skipped_count": skipped,
            "pending_count": max(0, len(files) - done - skipped),
            "box_counts": dict(box_counts),
            "config": cfg,
            "effective_proposer_mode": eff_mode,
            "available_models": self.model_proposer.list_models(),
            "skip_reasons": dict(SKIP_REASONS),
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for k, default_val in DEFAULT_CONFIG.items():
                if k not in updates:
                    continue
                raw = updates[k]
                if k == "proposer_mode":
                    val = str(raw)
                    if val not in PROPOSER_MODES:
                        raise ValueError(f"Chế độ đề xuất không hợp lệ: {val}")
                    self.config[k] = val
                elif k == "ai_model":
                    val = str(raw)
                    resolved = self.model_proposer.resolve_model_id(val)
                    if resolved is not None:
                        self.config[k] = resolved
                else:
                    self.config[k] = type(default_val)(raw)
            self._generation += 1
            self._proposal_cache.clear()
            return dict(self.config)

    def export_reviewed(self) -> dict[str, Any]:
        with self.lock:
            files = list(self.files)
        root = self.export_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        images_dir = root / "images"
        labels_dir = root / "labels"
        images_dir.mkdir(parents=True)
        labels_dir.mkdir()

        manifest: list[dict[str, Any]] = []
        skipped_errors: list[tuple[str, str]] = []
        skipped_marked = 0
        for path in files:
            rec = self.get_record(path, verify=True)
            if rec is None:
                if self.get_skip(path) is not None:
                    skipped_marked += 1
                continue
            try:
                rgb = load_rgb(path)
                h, w = rgb.shape[:2]
                if (w, h) != (rec["width"], rec["height"]):
                    raise ValueError("Kích thước ảnh thay đổi")
                text = yolo_text(rec["boxes"], w, h)
                rel = self.relative(path)
                stem = path.stem + "_" + hashlib.sha256(rel.encode()).hexdigest()[:16]
                dest = images_dir / (stem + ".jpg")
                label = labels_dir / (stem + ".txt")
                with Image.open(path) as im:
                    orientation = im.getexif().get(274, 1)
                if path.suffix.lower() in {".jpg", ".jpeg"} and orientation == 1:
                    shutil.copy2(path, dest)
                else:
                    Image.fromarray(rgb).save(dest, format="JPEG", quality=97, subsampling=0)
                label.write_text(text, encoding="utf-8")
                manifest.append(
                    {
                        "source": rel,
                        "image": dest.name,
                        "label": label.name,
                        "objects": len(rec["boxes"]),
                    }
                )
            except Exception as err:
                skipped_errors.append((self.relative(path), str(err)))

        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (root / "export_errors.json").write_text(
            json.dumps(skipped_errors, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "exported": len(manifest),
            "total_files": len(files),
            "skipped_marked": skipped_marked,
            "objects": sum(x["objects"] for x in manifest),
            "errors": len(skipped_errors),
            "output_dir": str(root),
        }


def make_handler(state: AnnotatorState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            cache_control: str = "no-store",
            status: int = HTTPStatus.OK,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path == "/":
                    html = UI_HTML_PATH.read_bytes()
                    self._send_bytes(html, "text/html; charset=utf-8")
                    return

                if parsed.path == "/api/summary":
                    self._send_json(state.summary())
                    return

                if parsed.path == "/api/items":
                    mode = qs.get("mode", ["pending"])[0]
                    label_raw = qs.get("label", [""])[0]
                    label_filter = int(label_raw) if label_raw not in ("", "all", "null") else None
                    offset = int(qs.get("offset", ["0"])[0])
                    limit = max(1, min(128, int(qs.get("limit", ["16"])[0])))
                    search = qs.get("q", [""])[0]
                    self._send_json(
                        state.list_items(
                            mode=mode,
                            label_filter=label_filter,
                            offset=offset,
                            limit=limit,
                            search=search,
                        )
                    )
                    return

                if parsed.path == "/api/item":
                    rel = qs.get("rel", [""])[0]
                    path = state.resolve_rel(rel)
                    self._send_json(state.get_item_info(path, include_proposal=True))
                    return

                if parsed.path == "/api/propose":
                    rel = qs.get("rel", [""])[0]
                    mode_override = qs.get("mode", [""])[0] or None
                    path = state.resolve_rel(rel)
                    prop = state.get_proposal(path, force=True, mode_override=mode_override)
                    self._send_json(prop)
                    return

                if parsed.path == "/api/image":
                    rel = qs.get("rel", [""])[0]
                    max_side = max(128, min(3200, int(qs.get("max_side", ["1280"])[0])))
                    quality = max(40, min(98, int(qs.get("q", ["86"])[0])))
                    data = state.render_jpeg(rel, max_side=max_side, quality=quality)
                    self._send_bytes(data, "image/jpeg", cache_control="private, max-age=3600")
                    return

                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except FileNotFoundError as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.NOT_FOUND)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                body = self._read_json()

                if parsed.path == "/api/folder":
                    folder = body.get("folder", "")
                    self._send_json(state.set_folder(folder))
                    return

                if parsed.path == "/api/approve":
                    item = state.approve(
                        rel=body["rel"],
                        boxes=body["boxes"],
                        expected_sig=body.get("sig"),
                    )
                    self._send_json({"ok": True, "item": item, "summary": state.summary()})
                    return

                if parsed.path == "/api/approve_batch":
                    items_in = body.get("items", [])
                    saved = 0
                    errors: list[str] = []
                    for entry in items_in:
                        try:
                            state.approve(
                                rel=entry["rel"],
                                boxes=entry["boxes"],
                                expected_sig=entry.get("sig"),
                            )
                            saved += 1
                        except Exception as err:
                            errors.append(f"{entry.get('rel', '?')}: {err}")
                    self._send_json(
                        {"ok": True, "saved": saved, "errors": errors, "summary": state.summary()}
                    )
                    return

                if parsed.path == "/api/unapprove":
                    item = state.unapprove(rel=body["rel"])
                    self._send_json({"ok": True, "item": item, "summary": state.summary()})
                    return

                if parsed.path == "/api/skip":
                    item = state.skip_item(
                        rel=body["rel"],
                        reason=body.get("reason", "other"),
                        note=body.get("note", ""),
                    )
                    self._send_json({"ok": True, "item": item, "summary": state.summary()})
                    return

                if parsed.path == "/api/unskip":
                    item = state.unskip_item(rel=body["rel"])
                    self._send_json({"ok": True, "item": item, "summary": state.summary()})
                    return

                if parsed.path == "/api/config":
                    cfg = state.update_config(body)
                    self._send_json({"ok": True, "config": cfg, "summary": state.summary()})
                    return

                if parsed.path == "/api/export":
                    res = state.export_reviewed()
                    self._send_json({"ok": True, **res})
                    return

                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as err:
                self._send_json({"error": str(err)}, status=HTTPStatus.BAD_REQUEST)

    return Handler


def pick_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Lotus BBox Annotator — công cụ gán nhãn cục bộ")
    parser.add_argument(
        "--folder",
        default="dataset/temp/lotus-seed",
        help="Thư mục ảnh mặc định (mặc định: dataset/temp/lotus-seed, tự lùi về dataset/test nếu chưa có)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host lắng nghe (mặc định: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Cổng HTTP (mặc định: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt")
    parser.add_argument("--no-ai", action="store_true", help="Tắt nạp model AI, chỉ dùng Watershed/LAB")
    args = parser.parse_args()

    initial_folder = args.folder
    candidate = Path(initial_folder)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    if not candidate.is_dir() and args.folder == "dataset/temp/lotus-seed":
        initial_folder = "dataset/test"

    state = AnnotatorState(initial_folder=initial_folder, enable_ai=not args.no_ai)
    port = pick_port(args.port)
    server = ThreadingHTTPServer((args.host, port), make_handler(state))
    url = f"http://{args.host}:{port}"

    print("=" * 60)
    print(f"Lotus BBox Annotator đang chạy tại: {url}")
    print(f"Kho ảnh: {state.dataset} ({len(state.files)} ảnh)")
    print(f"Đề xuất mặc định: {state._effective_proposer_mode()} ({state.config['ai_model']})")
    print("Nhấn Ctrl+C để dừng.")
    print("=" * 60)

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng Lotus BBox Annotator.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
