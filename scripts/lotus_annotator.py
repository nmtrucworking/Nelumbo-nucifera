#!/usr/bin/env python3
"""Lotus BBox Annotator — công cụ gán nhãn bbox chạy trực tiếp trên máy.

Tương thích hoàn toàn định dạng JSON sidecar cạnh ảnh của `lotus_bbox_annotation.ipynb`:
  <image>.jpg -> <image>.json  ({'path', 'size', 'mtime_ns', 'sha256', 'width', 'height', 'boxes'})

Chạy:
  .venv/bin/python scripts/lotus_annotator.py --folder dataset/test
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
import threading
import webbrowser
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = Path(__file__).resolve().parent / "annotator_ui.html"

CLASSES: dict[str, int] = {"immature": 0, "mature": 1, "overripe": 2}
NAMES: dict[int, str] = {v: k for k, v in CLASSES.items()}
EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

DEFAULT_CONFIG: dict[str, Any] = {
    "max_side": 1280,
    "min_area_frac": 0.0007,
    "min_lab_distance": 13.0,
    "open_kernel": 3,
    "close_kernel": 5,
    "padding": 0.01,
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
        if cid not in NAMES:
            return False
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            return False
    return True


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


def component_box(
    component: np.ndarray,
    cid: int,
    image_size: tuple[int, int],
    mask_size: tuple[int, int],
    padding: float,
) -> list[int]:
    x, y, bw, bh, _ = component
    w, h = image_size
    sw, sh = mask_size
    return [
        int(cid),
        max(0, math.floor((x - bw * padding) * w / sw)),
        max(0, math.floor((y - bh * padding) * h / sh)),
        min(w, math.ceil((x + bw * (1 + padding)) * w / sw)),
        min(h, math.ceil((y + bh * (1 + padding)) * h / sh)),
    ]


def component_flags(component: np.ndarray, mask_size: tuple[int, int]) -> list[str]:
    x, y, bw, bh, _ = component
    sw, sh = mask_size
    flags: list[str] = []
    if x == 0 or y == 0 or x + bw >= sw or y + bh >= sh:
        flags.append("bbox chạm biên")
    if bw * bh > 0.45 * sw * sh:
        flags.append("bbox lớn, kiểm tra gộp hạt")
    return flags


def propose_from_path(
    path: Path, cid: int, cfg: dict[str, Any]
) -> tuple[list[list[int]], list[str], int, int]:
    """Đề xuất bbox nhanh bằng bản thu nhỏ JPEG draft nhưng vẫn quy đổi chính xác về pixel gốc."""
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


def yolo_text(boxes: list[list[int]], w: int, h: int) -> str:
    if not valid_boxes(boxes, w, h):
        raise ValueError("Invalid bounding boxes")
    return "".join(
        f"{cid} {(x1 + x2) / (2 * w):.8f} {(y1 + y2) / (2 * h):.8f} "
        f"{(x2 - x1) / w:.8f} {(y2 - y1) / h:.8f}\n"
        for cid, x1, y1, x2, y2 in boxes
    )


class AnnotatorState:
    """Quản lý thư mục ảnh đang mở, cache đề xuất, lưu nhãn JSON và xuất YOLO."""

    def __init__(self, initial_folder: str, export_dir: str = "yolo_annotated") -> None:
        self.lock = threading.RLock()
        self.config: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.export_dir = (REPO_ROOT / export_dir).resolve()
        self.dataset: Path = REPO_ROOT
        self.files: list[Path] = []
        self.rel_map: dict[str, Path] = {}

        self._record_cache = LRUCache(maxsize=4096)
        self._proposal_cache = LRUCache(maxsize=1024)
        self._image_cache = LRUCache(maxsize=256)
        self._pool = ThreadPoolExecutor(max_workers=max(2, min(6, os.cpu_count() or 4)))

        self.set_folder(initial_folder)

    def _config_key(self) -> tuple[Any, ...]:
        return (
            int(self.config["max_side"]),
            float(self.config["min_area_frac"]),
            float(self.config["min_lab_distance"]),
            int(self.config["open_kernel"]),
            int(self.config["close_kernel"]),
            float(self.config["padding"]),
        )

    def list_available_folders(self) -> list[str]:
        candidates: list[str] = []
        dataset_root = REPO_ROOT / "dataset"
        if dataset_root.is_dir():
            candidates.append("dataset")
            for child in sorted(dataset_root.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    candidates.append(f"dataset/{child.name}")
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
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTS
        )
        if not files:
            raise ValueError(f"Không có ảnh hợp lệ trong {target}")
        if len({p.with_suffix(".json") for p in files}) != len(files):
            raise ValueError("Có ảnh trùng tên gốc khác đuôi; đổi tên trước khi gán nhãn.")

        with self.lock:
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

    def get_proposal(self, path: Path, force: bool = False) -> dict[str, Any]:
        st = path.stat()
        cid = self.folder_class(path)
        key = (str(path), st.st_size, st.st_mtime_ns, cid, self._config_key())
        if not force:
            cached = self._proposal_cache.get(key)
            if cached is not None:
                return cached
        boxes, flags, w, h = propose_from_path(path, cid, self.config)
        result = {
            "boxes": boxes,
            "flags": flags,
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
        if rec is not None:
            w, h = int(rec["width"]), int(rec["height"])
            boxes = [list(b) for b in rec["boxes"]]
            return {
                "rel": rel,
                "reviewed": True,
                "folder_class": self.folder_class(path),
                "width": w,
                "height": h,
                "boxes": boxes,
                "flags": [],
                "valid": valid_boxes(boxes, w, h),
                "sig": [str(st.st_size), str(st.st_mtime_ns)],
            }
        if include_proposal:
            prop = self.get_proposal(path)
            return {
                "rel": rel,
                "reviewed": False,
                "folder_class": self.folder_class(path),
                "width": prop["width"],
                "height": prop["height"],
                "boxes": [list(b) for b in prop["boxes"]],
                "flags": list(prop["flags"]),
                "valid": prop["valid"],
                "sig": prop["sig"],
            }
        w, h = image_dimensions(path)
        return {
            "rel": rel,
            "reviewed": False,
            "folder_class": self.folder_class(path),
            "width": w,
            "height": h,
            "boxes": [],
            "flags": [],
            "valid": False,
            "sig": [str(st.st_size), str(st.st_mtime_ns)],
        }

    def list_items(
        self,
        mode: str = "pending",
        label_filter: int | None = None,
        offset: int = 0,
        limit: int = 32,
        search: str = "",
    ) -> dict[str, Any]:
        with self.lock:
            files = list(self.files)

        q = search.strip().lower()
        filtered: list[Path] = []
        done_count = 0
        for p in files:
            rec = self.get_record(p)
            is_done = rec is not None
            if is_done:
                done_count += 1
            if mode == "pending" and is_done:
                continue
            if mode == "reviewed" and not is_done:
                continue
            if label_filter is not None:
                labels = {b[0] for b in rec["boxes"]} if rec is not None else {self.folder_class(p)}
                if label_filter not in labels:
                    continue
            if q and q not in self.relative(p).lower():
                continue
            filtered.append(p)

        total_filtered = len(filtered)
        offset = max(0, min(offset, max(0, total_filtered - 1))) if total_filtered else 0
        page_paths = filtered[offset : offset + limit]

        # Tính đề xuất song song cho cả lô để tăng tốc tối đa
        items = list(self._pool.map(lambda p: self.get_item_info(p, include_proposal=True), page_paths))

        # Prefetch lô kế tiếp ở background để chuyển trang tức thì
        next_paths = filtered[offset + limit : offset + limit + min(limit, 16)]
        if next_paths:
            for np_path in next_paths:
                if self.get_record(np_path) is None:
                    self._pool.submit(self.get_proposal, np_path)

        return {
            "folder": self.display_folder(),
            "total_files": len(files),
            "done_count": done_count,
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
        expected_sig: list[int] | None = None,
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
                # Tương thích tab trình duyệt đang mở trước khi sửa (JS float64 làm tròn 19 chữ số mtime_ns)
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
        return self.get_item_info(path, include_proposal=False)

    def unapprove(self, rel: str) -> dict[str, Any]:
        path = self.resolve_rel(rel)
        target = record_path(path)
        if target.exists():
            target.unlink()
        return self.get_item_info(path, include_proposal=True)

    def render_jpeg(self, rel: str, max_side: int, quality: int = 85) -> bytes:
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
        done = 0
        box_counts: Counter[str] = Counter()
        for p in files:
            rec = self.get_record(p)
            if rec is not None:
                done += 1
                for b in rec["boxes"]:
                    box_counts[NAMES.get(b[0], "?")] += 1
        return {
            "folder": self.display_folder(),
            "dataset_abs": str(self.dataset),
            "folders": self.list_available_folders(),
            "total_files": len(files),
            "done_count": done,
            "box_counts": dict(box_counts),
            "config": dict(self.config),
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for k in DEFAULT_CONFIG:
                if k in updates:
                    self.config[k] = type(DEFAULT_CONFIG[k])(updates[k])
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
        skipped: list[tuple[str, str]] = []
        for path in files:
            rec = self.get_record(path, verify=True)
            if rec is None:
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
                skipped.append((self.relative(path), str(err)))

        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (root / "export_errors.json").write_text(
            json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "exported": len(manifest),
            "total_files": len(files),
            "objects": sum(x["objects"] for x in manifest),
            "errors": len(skipped),
            "output_dir": str(root),
        }


def make_handler(state: AnnotatorState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Tắt log mỗi request ảnh để terminal gọn và nhanh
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
                    limit = max(1, min(128, int(qs.get("limit", ["32"])[0])))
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
                    path = state.resolve_rel(rel)
                    prop = state.get_proposal(path, force=True)
                    self._send_json(prop)
                    return

                if parsed.path == "/api/image":
                    rel = qs.get("rel", [""])[0]
                    max_side = int(qs.get("max_side", ["1280"])[0])
                    quality = int(qs.get("q", ["86"])[0])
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

                if parsed.path == "/api/config":
                    cfg = state.update_config(body)
                    self._send_json({"ok": True, "config": cfg})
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
        default="dataset/test",
        help="Thư mục ảnh mặc định (mặc định: dataset/test)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host lắng nghe (mặc định: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Cổng HTTP (mặc định: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt")
    args = parser.parse_args()

    state = AnnotatorState(initial_folder=args.folder)
    port = pick_port(args.port)
    server = ThreadingHTTPServer((args.host, port), make_handler(state))
    url = f"http://{args.host}:{port}"

    print("=" * 60)
    print(f"Lotus BBox Annotator đang chạy tại: {url}")
    print(f"Kho ảnh: {state.dataset} ({len(state.files)} ảnh)")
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
