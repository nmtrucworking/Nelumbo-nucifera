#!/usr/bin/env python3
"""Lotus Seed Lot Classification & Statistics Web Application.

Self-contained HTTP server + batch inference engine built on top of the verified
YOLO11n parent checkpoint (epoch 48) and `scripts/lotus_video.py`.

Launch:
  .venv/bin/python -m scripts.lotus_web_app
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import mimetypes
import os
import re
import secrets
import shutil
import socket
import threading
import time
import traceback
import webbrowser
import zipfile
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
import ultralytics
import yaml
from PIL import Image, ImageOps

try:
    from .lotus_media_pipeline import IMAGE_EXT, VIDEO_EXT, sha
    from .lotus_models import detector_metadata, load_registered
    from .lotus_video import (
        LOTUS_CLASS_NAMES,
        VideoRunConfig,
        _extract_detections,
        draw_frame_annotations,
        get_video_info,
        preprocess_frame_bgr,
        read_frame,
        resolve_device,
        run_video_pipeline,
    )
    from .lotus_yolo11_refinement import PARENT_SHA256, resolve_parent_checkpoint
except ImportError:
    from lotus_media_pipeline import IMAGE_EXT, VIDEO_EXT, sha
    from lotus_models import detector_metadata, load_registered
    from lotus_video import (
        LOTUS_CLASS_NAMES,
        VideoRunConfig,
        _extract_detections,
        draw_frame_annotations,
        get_video_info,
        preprocess_frame_bgr,
        read_frame,
        resolve_device,
        run_video_pipeline,
    )
    from lotus_yolo11_refinement import PARENT_SHA256, resolve_parent_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = Path(__file__).resolve().parent / 'lotus_web_ui.html'
CLASS_ORDER = ('immature', 'mature', 'overripe')
CLASS_LABELS_VI = {
    'immature': 'Hạt tươi',
    'mature': 'Hạt già',
    'overripe': 'Hạt đen',
}

DEFAULT_BATCH_CONFIG: dict[str, Any] = {
    'batch_name': '',
    'imgsz': 2048,
    'conf': 0.25,
    'nms_iou': 0.70,
    'color_balance': 'none',
    'sample_fps': 5.0,
    'max_duration_seconds': None,
    'max_frames': None,
    'count_mode': 'unique_track',
    'vote_strategy': 'confidence_sum',
    'vote_window_seconds': 3.0,
    'min_vote_share': 0.65,
    'min_track_frames': 3,
    'min_track_seconds': 0.4,
    'track_buffer_seconds': 1.0,
    'draw_trails': False,
}


def _safe_filename(name: str) -> str:
    base = Path(name or 'media').name
    stem = re.sub(r'[^A-Za-z0-9._-]+', '_', Path(base).stem).strip('._') or 'item'
    ext = Path(base).suffix.lower()
    return f'{stem[:80]}{ext}'


def _class_shares(counts: dict[str, int]) -> dict[str, float]:
    total = sum(int(counts.get(k, 0)) for k in CLASS_ORDER)
    if total <= 0:
        return {k: 0.0 for k in CLASS_ORDER}
    return {k: round(100.0 * int(counts.get(k, 0)) / total, 2) for k in CLASS_ORDER}


def _normalize_line_coords(
    line_spec: Any,
    width: int,
    height: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Convert normalized [0..1] or pixel [[x1,y1],[x2,y2]] line spec to integer frame pixels."""
    if not line_spec:
        y_mid = max(0, min(height - 1, height // 2))
        return ((0, y_mid), (max(1, width - 1), y_mid))
    if isinstance(line_spec, dict):
        p1 = line_spec.get('p1')
        p2 = line_spec.get('p2')
        normalized = bool(line_spec.get('normalized', True))
    elif isinstance(line_spec, (list, tuple)) and len(line_spec) == 2:
        p1, p2 = line_spec
        max_coord = max(abs(float(p1[0])), abs(float(p1[1])), abs(float(p2[0])), abs(float(p2[1])))
        normalized = max_coord <= 1.0001
    else:
        raise ValueError('Invalid counting_line specification')

    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    if normalized:
        px1 = int(round(max(0.0, min(1.0, x1)) * width))
        py1 = int(round(max(0.0, min(1.0, y1)) * height))
        px2 = int(round(max(0.0, min(1.0, x2)) * width))
        py2 = int(round(max(0.0, min(1.0, y2)) * height))
    else:
        px1 = int(round(max(0.0, min(float(width), x1))))
        py1 = int(round(max(0.0, min(float(height), y1))))
        px2 = int(round(max(0.0, min(float(width), x2))))
        py2 = int(round(max(0.0, min(float(height), y2))))
    if (px1, py1) == (px2, py2):
        px2 = min(width, px1 + max(16, width // 4))
    return ((px1, py1), (px2, py2))


def _encode_preview_jpeg(media_path: Path, max_side: int = 1280) -> tuple[bytes, dict[str, Any]]:
    ext = media_path.suffix.lower()
    if ext in VIDEO_EXT:
        info = get_video_info(media_path)
        frame_bgr = read_frame(media_path, 0)
        h, w = frame_bgr.shape[:2]
        meta = {
            'kind': 'video',
            'width': w,
            'height': h,
            'fps': round(float(info['fps']), 3),
            'frame_count': int(info['frame_count']),
            'duration_sec': float(info['duration_sec']),
        }
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rgb)
    elif ext in IMAGE_EXT:
        with Image.open(media_path) as im:
            pil_im = ImageOps.exif_transpose(im).convert('RGB')
        w, h = pil_im.size
        meta = {'kind': 'image', 'width': w, 'height': h}
    else:
        raise ValueError(f'Unsupported media format: {ext}')

    if max(pil_im.size) > max_side:
        pil_im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_im.save(buf, format='JPEG', quality=86)
    return buf.getvalue(), meta


def _video_fourcc_str(video_path: Path) -> str:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return ''
    try:
        fc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    finally:
        cap.release()
    if fc == 0:
        return ''
    return ''.join(chr((fc >> (8 * i)) & 0xFF) for i in range(4)).lower()


_TRANSCODE_LOCK = threading.Lock()


def ensure_browser_playable_mp4(video_path: Path) -> Path:
    """Return an H.264 MP4 path for HTML5 <video>, transcoding legacy mp4v runs once on demand."""
    if not video_path.is_file() or video_path.suffix.lower() != '.mp4':
        return video_path
    fourcc = _video_fourcc_str(video_path)
    if fourcc in {'h264', 'avc1'}:
        return video_path
    cached = video_path.with_name(f'{video_path.stem}_web_h264.mp4')
    if cached.is_file() and cached.stat().st_size > 0:
        return cached

    with _TRANSCODE_LOCK:
        if cached.is_file() and cached.stat().st_size > 0:
            return cached
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return video_path
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 5.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if w <= 0 or h <= 0:
                return video_path
            tmp = video_path.with_name(f'.{video_path.stem}_web_h264.tmp.mp4')
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'avc1'), fps if fps > 0 else 5.0, (w, h))
            if not writer.isOpened():
                writer.release()
                tmp.unlink(missing_ok=True)
                return video_path
            frames_written = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    writer.write(frame)
                    frames_written += 1
            finally:
                writer.release()
            if frames_written > 0 and tmp.is_file() and tmp.stat().st_size > 0:
                tmp.replace(cached)
                return cached
            tmp.unlink(missing_ok=True)
        finally:
            cap.release()
    return video_path


def _parse_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(DEFAULT_BATCH_CONFIG)
    if not raw:
        return cfg
    if 'batch_name' in raw:
        cfg['batch_name'] = str(raw.get('batch_name') or '').strip()[:120]
    if raw.get('imgsz') is not None:
        imgsz = int(raw['imgsz'])
        if imgsz < 320 or imgsz > 4096 or imgsz % 32 != 0:
            raise ValueError('imgsz phải là bội số của 32 trong khoảng [320, 4096]')
        cfg['imgsz'] = imgsz
    if raw.get('conf') is not None:
        conf = float(raw['conf'])
        if not (0.01 <= conf <= 0.99):
            raise ValueError('conf phải nằm trong khoảng [0.01, 0.99]')
        cfg['conf'] = conf
    if raw.get('nms_iou') is not None:
        iou = float(raw['nms_iou'])
        if not (0.05 <= iou <= 0.95):
            raise ValueError('nms_iou phải nằm trong khoảng [0.05, 0.95]')
        cfg['nms_iou'] = iou
    if raw.get('color_balance') is not None:
        cb = str(raw['color_balance'])
        if cb not in {'none', 'auto_paper_wb'}:
            raise ValueError('color_balance không hợp lệ')
        cfg['color_balance'] = cb
    if raw.get('sample_fps') is not None:
        sfps = float(raw['sample_fps'])
        if not math.isfinite(sfps) or sfps <= 0 or sfps > 120:
            raise ValueError('sample_fps phải nằm trong (0, 120]')
        cfg['sample_fps'] = sfps
    if raw.get('max_duration_seconds') not in (None, ''):
        dur = float(raw['max_duration_seconds'])
        if not math.isfinite(dur) or dur <= 0:
            raise ValueError('max_duration_seconds phải > 0')
        cfg['max_duration_seconds'] = dur
    if raw.get('max_frames') not in (None, ''):
        mf = int(raw['max_frames'])
        if mf < 1:
            raise ValueError('max_frames phải >= 1')
        cfg['max_frames'] = mf
    if raw.get('count_mode') is not None:
        cm = str(raw['count_mode'])
        if cm not in {'unique_track', 'counting_line'}:
            raise ValueError('count_mode không hợp lệ')
        cfg['count_mode'] = cm
    if raw.get('vote_strategy') is not None:
        vs = str(raw['vote_strategy'])
        if vs not in {'confidence_sum', 'majority'}:
            raise ValueError('vote_strategy không hợp lệ')
        cfg['vote_strategy'] = vs
    if raw.get('vote_window_seconds') is not None:
        vw = float(raw['vote_window_seconds'])
        if not math.isfinite(vw) or vw <= 0:
            raise ValueError('vote_window_seconds phải > 0')
        cfg['vote_window_seconds'] = vw
    if raw.get('min_vote_share') is not None:
        mvs = float(raw['min_vote_share'])
        if not (0.0 <= mvs <= 1.0):
            raise ValueError('min_vote_share phải trong [0, 1]')
        cfg['min_vote_share'] = mvs
    if raw.get('min_track_frames') is not None:
        mtf = int(raw['min_track_frames'])
        if mtf < 1:
            raise ValueError('min_track_frames phải >= 1')
        cfg['min_track_frames'] = mtf
    if raw.get('min_track_seconds') is not None:
        mts = float(raw['min_track_seconds'])
        if not math.isfinite(mts) or mts < 0:
            raise ValueError('min_track_seconds phải >= 0')
        cfg['min_track_seconds'] = mts
    if raw.get('track_buffer_seconds') is not None:
        tbs = float(raw['track_buffer_seconds'])
        if not math.isfinite(tbs) or tbs <= 0:
            raise ValueError('track_buffer_seconds phải > 0')
        cfg['track_buffer_seconds'] = tbs
    if raw.get('draw_trails') is not None:
        cfg['draw_trails'] = bool(raw['draw_trails'])
    return cfg


class LotusAppEngine:
    """Manages staged media, background batch inference jobs, and run history inspection."""

    def __init__(
        self,
        root: Path = REPO_ROOT,
        weights_override: Path | None = None,
        detector_factory: Any = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.pipeline_root = self.root / 'runs' / 'pipeline'
        self.staging_root = self.pipeline_root / '_staging'
        self.pipeline_root.mkdir(parents=True, exist_ok=True)
        self.staging_root.mkdir(parents=True, exist_ok=True)

        self._weights_override = Path(weights_override).resolve() if weights_override else None
        self._detector_factory = detector_factory
        self._image_model: Any = None
        self._model_lock = threading.Lock()
        self._job_exec_lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def resolve_weights(self) -> tuple[Path | None, str | None]:
        if self._weights_override is not None:
            return self._weights_override, sha(self._weights_override)
        try:
            w = resolve_parent_checkpoint(self.root)
            return w, sha(w)
        except FileNotFoundError:
            return None, None

    def _new_detector(self, weights: Path | None) -> Any:
        if self._detector_factory is not None:
            return self._detector_factory()
        if weights is None:
            raise FileNotFoundError('Không tìm thấy checkpoint YOLO11n parent epoch 48.')
        return load_registered('YOLO11n', weights)

    def _get_image_detector(self, weights: Path | None) -> Any:
        with self._model_lock:
            if self._image_model is None:
                self._image_model = self._new_detector(weights)
            return self._image_model

    def app_info(self) -> dict[str, Any]:
        weights, w_sha = self.resolve_weights()
        device = resolve_device('auto')
        samples = self.list_sample_media()
        return {
            'app_title': 'Hệ thống Phân loại & Thống kê Lô Hạt Sen',
            'species': 'Nelumbo nucifera',
            'model': {
                'name': 'YOLO11n Parent (Epoch 48)',
                'architecture': 'yolo11n',
                'parameters_millions': 2.605,
                'weights_available': weights is not None or self._detector_factory is not None,
                'weights_path': str(weights.relative_to(self.root)) if weights and weights.is_relative_to(self.root) else (str(weights) if weights else None),
                'weights_sha256': w_sha,
                'expected_parent_sha256': PARENT_SHA256,
                'sha256_verified': (w_sha == PARENT_SHA256) if w_sha else False,
                'device': device,
                'classes': [
                    {'id': cid, 'key': name, 'label_vi': CLASS_LABELS_VI[name]}
                    for cid, name in sorted(LOTUS_CLASS_NAMES.items())
                ],
            },
            'defaults': dict(DEFAULT_BATCH_CONFIG),
            'samples': samples,
            'supported_extensions': {
                'image': sorted(IMAGE_EXT),
                'video': sorted(VIDEO_EXT),
            },
        }

    def list_sample_media(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for rel_dir in ('dataset/temp', 'dataset/mp4', 'dataset/test'):
            folder = self.root / rel_dir
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if not p.is_file() or p.suffix.lower() not in (IMAGE_EXT | VIDEO_EXT):
                    continue
                kind = 'image' if p.suffix.lower() in IMAGE_EXT else 'video'
                entry: dict[str, Any] = {
                    'rel_path': p.relative_to(self.root).as_posix(),
                    'name': p.name,
                    'kind': kind,
                    'size_bytes': p.stat().st_size,
                }
                if kind == 'video':
                    try:
                        vinfo = get_video_info(p)
                        entry.update({
                            'width': vinfo['width'],
                            'height': vinfo['height'],
                            'fps': round(vinfo['fps'], 2),
                            'duration_sec': vinfo['duration_sec'],
                        })
                    except Exception:
                        pass
                items.append(entry)
                if len(items) >= 24:
                    return items
        return items

    def resolve_sample_path(self, rel_path: str) -> Path:
        candidate = (self.root / rel_path).resolve()
        dataset_root = (self.root / 'dataset').resolve()
        if not candidate.is_relative_to(dataset_root):
            raise PermissionError('Đường dẫn mẫu phải nằm trong dataset/')
        if not candidate.is_file() or candidate.suffix.lower() not in (IMAGE_EXT | VIDEO_EXT):
            raise FileNotFoundError(f'Không tìm thấy media mẫu hợp lệ: {rel_path}')
        return candidate

    def stage_upload_stream(self, filename: str, stream: Any, content_length: int) -> dict[str, Any]:
        safe_name = _safe_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in (IMAGE_EXT | VIDEO_EXT):
            raise ValueError(f'Định dạng tệp không được hỗ trợ: {ext}')
        if content_length <= 0:
            raise ValueError('Tệp tải lên trống')

        upload_id = f'{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(6)}'
        stage_dir = self.staging_root / upload_id
        stage_dir.mkdir(parents=True, exist_ok=True)
        dest = stage_dir / safe_name

        hasher = hashlib.sha256()
        remaining = content_length
        written = 0
        try:
            with dest.open('wb') as out:
                while remaining > 0:
                    chunk = stream.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        break
                    out.write(chunk)
                    hasher.update(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
            if written == 0:
                raise ValueError('Không nhận được dữ liệu tệp')
            _, preview_meta = _encode_preview_jpeg(dest, max_side=640)
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

        meta = {
            'upload_id': upload_id,
            'filename': safe_name,
            'size_bytes': written,
            'sha256': hasher.hexdigest(),
            **preview_meta,
        }
        (stage_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        return meta

    def resolve_staged_file(self, upload_id: str) -> tuple[Path, dict[str, Any]]:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', upload_id or ''):
            raise ValueError('upload_id không hợp lệ')
        stage_dir = (self.staging_root / upload_id).resolve()
        if not stage_dir.is_relative_to(self.staging_root.resolve()) or not stage_dir.is_dir():
            raise FileNotFoundError(f'Không tìm thấy tệp tạm: {upload_id}')
        meta_path = stage_dir / 'meta.json'
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        media_path = stage_dir / meta['filename']
        if not media_path.is_file():
            raise FileNotFoundError(media_path)
        return media_path, meta

    def resolve_run_dir(self, run_id: str) -> Path:
        if not run_id or run_id.startswith(('_', '.')) or '/' in run_id or '\\' in run_id:
            raise ValueError('run_id không hợp lệ')
        run_dir = (self.pipeline_root / run_id).resolve()
        if not run_dir.is_relative_to(self.pipeline_root.resolve()) or not run_dir.is_dir():
            raise FileNotFoundError(f'Không tìm thấy lô chạy: {run_id}')
        return run_dir

    def submit_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        cfg = _parse_config(payload.get('config'))
        raw_items = payload.get('items') or []
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError('Vui lòng chọn ít nhất 1 ảnh hoặc video để phân tích.')

        run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run_dir = self.pipeline_root / run_id
        inputs_dir = run_dir / '_inputs'
        inputs_dir.mkdir(parents=True, exist_ok=False)

        prepared_items: list[dict[str, Any]] = []
        try:
            for idx, item in enumerate(raw_items):
                if not isinstance(item, dict):
                    raise ValueError('Cấu trúc phần tử đầu vào không hợp lệ')
                line_spec = item.get('counting_line')
                if item.get('upload_id'):
                    staged_path, meta = self.resolve_staged_file(str(item['upload_id']))
                    target = inputs_dir / f'{idx:03d}_{meta["filename"]}'
                    shutil.move(str(staged_path), str(target))
                    shutil.rmtree(staged_path.parent, ignore_errors=True)
                    display_name = item.get('display_name') or meta['filename']
                elif item.get('sample_path'):
                    src = self.resolve_sample_path(str(item['sample_path']))
                    target = src
                    display_name = item.get('display_name') or src.name
                else:
                    raise ValueError('Mỗi phần tử cần có upload_id hoặc sample_path')

                prepared_items.append({
                    'index': idx,
                    'path': target,
                    'display_name': str(display_name),
                    'kind': 'image' if target.suffix.lower() in IMAGE_EXT else 'video',
                    'counting_line': line_spec,
                })
        except BaseException:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise

        job_id = f'job_{run_id}'
        job_state: dict[str, Any] = {
            'job_id': job_id,
            'run_id': run_id,
            'batch_name': cfg['batch_name'] or f'Lô hạt {datetime.now():%d/%m/%Y %H:%M:%S}',
            'status': 'queued',
            'created_at': datetime.now().isoformat(timespec='seconds'),
            'started_at': None,
            'finished_at': None,
            'elapsed_sec': 0.0,
            'total_items': len(prepared_items),
            'completed_items': 0,
            'current_item_index': 0,
            'current_item_name': prepared_items[0]['display_name'],
            'current_item_kind': prepared_items[0]['kind'],
            'current_frame': 0,
            'estimated_total_frames': None,
            'progress_pct': 0.0,
            'live_counts': {k: 0 for k in CLASS_ORDER},
            'error': None,
        }
        with self._jobs_lock:
            self._jobs[job_id] = job_state

        worker = threading.Thread(
            target=self._execute_job,
            args=(job_id, run_dir, prepared_items, cfg),
            daemon=True,
        )
        worker.start()
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._jobs_lock:
            if job_id not in self._jobs:
                raise FileNotFoundError(f'Không tìm thấy tiến trình: {job_id}')
            state = dict(self._jobs[job_id])
            if state['started_at'] and state['status'] == 'running':
                state['elapsed_sec'] = round(time.perf_counter() - state['_t0'], 2)
            state.pop('_t0', None)
            return state

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._jobs_lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(updates)

    def _execute_job(
        self,
        job_id: str,
        run_dir: Path,
        items: list[dict[str, Any]],
        cfg: dict[str, Any],
    ) -> None:
        with self._job_exec_lock:
            t0 = time.perf_counter()
            self._update_job(
                job_id,
                status='running',
                started_at=datetime.now().isoformat(timespec='seconds'),
                _t0=t0,
            )
            try:
                weights, w_sha = self.resolve_weights()
                device = resolve_device('auto')
                batch_label = cfg['batch_name'] or f'Lô hạt {run_dir.name}'

                protocol: dict[str, Any] = {
                    'completed': False,
                    'source': 'lotus_web_app',
                    'batch_name': batch_label,
                    'created_at': datetime.now().isoformat(timespec='seconds'),
                    'phase': 'pipeline_development_not_blind_evaluation',
                    'model': 'YOLO11n parent epoch48',
                    'weights': str(weights) if weights else 'custom_detector',
                    'weights_sha256': w_sha,
                    'target_sample_fps': cfg['sample_fps'],
                    'imgsz': cfg['imgsz'],
                    'conf': cfg['conf'],
                    'nms_iou': cfg['nms_iou'],
                    'color_balance': cfg['color_balance'],
                    'count_mode': cfg['count_mode'],
                    'vote_strategy': cfg['vote_strategy'],
                    'max_source_duration_seconds': cfg['max_duration_seconds'],
                    'max_sampled_frames': cfg['max_frames'],
                    'temporal': {
                        'min_observations': cfg['min_track_frames'],
                        'min_duration_seconds': cfg['min_track_seconds'],
                        'vote_window_seconds': cfg['vote_window_seconds'],
                        'min_vote_share': cfg['min_vote_share'],
                        'track_buffer_seconds': cfg['track_buffer_seconds'],
                    },
                    'metric_limit': (
                        'No GT metrics: counts/stability/speed are not accuracy; '
                        'temporal votes cannot repair persistent wrong labels.'
                    ),
                    'inputs': [
                        {
                            'path': str(it['path']),
                            'display_name': it['display_name'],
                            'kind': it['kind'],
                            'sha256': sha(it['path']),
                            'counting_line_spec': it.get('counting_line'),
                        }
                        for it in items
                    ],
                }
                (run_dir / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

                summary_rows: list[dict[str, Any]] = []
                running_totals = {k: 0 for k in CLASS_ORDER}
                n_items = len(items)

                for idx, it in enumerate(items):
                    p: Path = it['path']
                    stem = re.sub(r'[^A-Za-z0-9._-]+', '_', Path(it['display_name']).stem).strip('._') or f'item_{idx:03d}'
                    out_sub = run_dir / f'{idx:03d}_{stem}'
                    out_sub.mkdir(parents=True, exist_ok=True)

                    base_pct = 100.0 * idx / n_items
                    item_span_pct = 100.0 / n_items
                    self._update_job(
                        job_id,
                        current_item_index=idx,
                        current_item_name=it['display_name'],
                        current_item_kind=it['kind'],
                        current_frame=0,
                        estimated_total_frames=1 if it['kind'] == 'image' else None,
                        progress_pct=round(base_pct, 1),
                    )

                    if it['kind'] == 'video':
                        info = get_video_info(p)
                        if info['fps'] <= 0:
                            raise ValueError(f'Video {it["display_name"]} không có thông tin FPS hợp lệ.')
                        stride = max(1, round(info['fps'] / cfg['sample_fps']))
                        actual_fps = info['fps'] / stride

                        tracker_cfg = yaml.safe_load(
                            (Path(ultralytics.__file__).parent / 'cfg/trackers/bytetrack.yaml').read_text(encoding='utf-8')
                        )
                        tracker_cfg['track_buffer'] = max(1, round(actual_fps * cfg['track_buffer_seconds']))
                        tracker_path = out_sub / 'tracker.yaml'
                        tracker_path.write_text(yaml.safe_dump(tracker_cfg), encoding='utf-8')

                        counting_line = None
                        if cfg['count_mode'] == 'counting_line':
                            counting_line = _normalize_line_coords(it.get('counting_line'), info['width'], info['height'])

                        vcfg = VideoRunConfig(
                            input_size=cfg['imgsz'],
                            preprocess_mode='lotus_letterbox',
                            color_balance=cfg['color_balance'],
                            conf=cfg['conf'],
                            iou=cfg['nms_iou'],
                            device=device,
                            mode='track',
                            tracker=str(tracker_path),
                            count_mode=cfg['count_mode'],
                            counting_line=counting_line,
                            vote_strategy=cfg['vote_strategy'],
                            sample_fps=cfg['sample_fps'],
                            min_track_frames=cfg['min_track_frames'],
                            min_track_seconds=cfg['min_track_seconds'],
                            vote_window=max(cfg['min_track_frames'], round(cfg['vote_window_seconds'] * actual_fps)),
                            min_vote_share=cfg['min_vote_share'],
                            max_frames=cfg['max_frames'],
                            max_duration_seconds=cfg['max_duration_seconds'],
                            draw_trails=cfg['draw_trails'],
                            compact_labels=True,
                            model_label='YOLO11n parent',
                        )

                        def _on_frame(fprog: dict[str, Any], _base: float = base_pct, _span: float = item_span_pct) -> None:
                            est = fprog.get('estimated_total_frames')
                            done_f = fprog['processed_frames']
                            frac = min(0.99, done_f / est) if est and est > 0 else 0.5
                            merged = {
                                k: running_totals[k] + int(fprog['confirmed_counts'].get(k, 0))
                                for k in CLASS_ORDER
                            }
                            self._update_job(
                                job_id,
                                current_frame=done_f,
                                estimated_total_frames=est,
                                progress_pct=round(_base + _span * frac, 1),
                                live_counts=merged,
                            )

                        video_detector = self._new_detector(weights) if self._detector_factory is not None else weights
                        result = run_video_pipeline(video_detector, p, out_sub, vcfg, progress_callback=_on_frame)
                        item_counts = {k: int(result['confirmed_counts'].get(k, 0)) for k in CLASS_ORDER}
                        summary_rows.append({
                            'input': str(p),
                            'kind': 'video',
                            'frames': result['meta']['frames_processed'],
                            'sampling_fps': actual_fps,
                            'processing_fps': result['meta']['effective_fps'],
                            **item_counts,
                        })
                    else:
                        model = self._get_image_detector(weights)
                        t_img0 = time.perf_counter()
                        with Image.open(p) as im:
                            rgb = ImageOps.exif_transpose(im).convert('RGB')
                        image_bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
                        canvas, plan = preprocess_frame_bgr(
                            image_bgr,
                            input_size=cfg['imgsz'],
                            preprocess_mode='lotus_letterbox',
                            color_balance=cfg['color_balance'],
                        )
                        pred = model.predict(
                            source=canvas,
                            imgsz=cfg['imgsz'],
                            conf=cfg['conf'],
                            iou=cfg['nms_iou'],
                            device=device,
                            max_det=1000,
                            rect=False,
                            augment=False,
                            verbose=False,
                        )[0]
                        infer_ms = (time.perf_counter() - t_img0) * 1000.0
                        dets = _extract_detections(pred, plan, image_bgr.shape[1], image_bgr.shape[0], LOTUS_CLASS_NAMES)
                        item_counts = {name: sum(d['raw_class'] == name for d in dets) for name in CLASS_ORDER}
                        annotated = draw_frame_annotations(
                            image_bgr,
                            dets,
                            None,
                            VideoRunConfig(
                                input_size=cfg['imgsz'],
                                color_balance=cfg['color_balance'],
                                conf=cfg['conf'],
                                iou=cfg['nms_iou'],
                                mode='predict',
                                model_label='YOLO11n parent',
                            ),
                            item_counts,
                            item_counts,
                            infer_ms,
                        )
                        if not cv2.imwrite(str(out_sub / 'prediction.jpg'), annotated):
                            raise OSError('Không thể lưu ảnh kết quả prediction.jpg')
                        (out_sub / 'detections.json').write_text(json.dumps(dets, indent=2) + '\n', encoding='utf-8')
                        (out_sub / 'image_meta.json').write_text(
                            json.dumps(
                                {
                                    'display_name': it['display_name'],
                                    'width': int(image_bgr.shape[1]),
                                    'height': int(image_bgr.shape[0]),
                                    'infer_ms': round(infer_ms, 2),
                                    'counts': item_counts,
                                    'total': sum(item_counts.values()),
                                },
                                ensure_ascii=False,
                                indent=2,
                            ) + '\n',
                            encoding='utf-8',
                        )
                        summary_rows.append({
                            'input': str(p),
                            'kind': 'image',
                            'frames': 1,
                            'sampling_fps': None,
                            'processing_fps': round(1000.0 / infer_ms, 2) if infer_ms > 0 else None,
                            **item_counts,
                        })

                    for k in CLASS_ORDER:
                        running_totals[k] += item_counts[k]
                    self._update_job(
                        job_id,
                        completed_items=idx + 1,
                        progress_pct=round(100.0 * (idx + 1) / n_items, 1),
                        live_counts=dict(running_totals),
                    )

                with (run_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(summary_rows)

                protocol['completed'] = True
                protocol['elapsed_sec'] = round(time.perf_counter() - t0, 3)
                (run_dir / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

                report = self.inspect_run(run_dir.name)
                (run_dir / 'batch_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

                self._update_job(
                    job_id,
                    status='completed',
                    finished_at=datetime.now().isoformat(timespec='seconds'),
                    elapsed_sec=round(time.perf_counter() - t0, 2),
                    progress_pct=100.0,
                )
            except Exception as exc:
                traceback.print_exc()
                self._update_job(
                    job_id,
                    status='failed',
                    finished_at=datetime.now().isoformat(timespec='seconds'),
                    elapsed_sec=round(time.perf_counter() - t0, 2),
                    error=str(exc),
                )

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.pipeline_root.is_dir():
            return runs
        for d in sorted(self.pipeline_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir() or d.name.startswith(('_', '.')):
                continue
            summary_csv = d / 'summary.csv'
            protocol_json = d / 'protocol.json'
            if not summary_csv.is_file() and not protocol_json.is_file():
                continue
            try:
                protocol = json.loads(protocol_json.read_text(encoding='utf-8')) if protocol_json.is_file() else {}
            except Exception:
                protocol = {}

            counts = {k: 0 for k in CLASS_ORDER}
            image_count = 0
            video_count = 0
            if summary_csv.is_file():
                try:
                    with summary_csv.open(encoding='utf-8') as f:
                        for row in csv.DictReader(f):
                            kind = row.get('kind', '')
                            if kind == 'image':
                                image_count += 1
                            elif kind == 'video':
                                video_count += 1
                            for k in CLASS_ORDER:
                                counts[k] += int(float(row.get(k) or 0))
                except Exception:
                    pass

            total = sum(counts.values())
            mtime_iso = datetime.fromtimestamp(d.stat().st_mtime).isoformat(timespec='seconds')
            runs.append({
                'run_id': d.name,
                'batch_name': protocol.get('batch_name') or d.name,
                'source': protocol.get('source') or 'cli_or_notebook',
                'completed': bool(protocol.get('completed', summary_csv.is_file())),
                'created_at': protocol.get('created_at') or mtime_iso,
                'count_mode': protocol.get('count_mode') or 'unique_track',
                'sample_fps': protocol.get('target_sample_fps'),
                'imgsz': protocol.get('imgsz'),
                'image_count': image_count,
                'video_count': video_count,
                'item_count': image_count + video_count,
                'counts': counts,
                'total_seeds': total,
                'shares': _class_shares(counts),
            })
        return runs

    def inspect_run(self, run_id: str) -> dict[str, Any]:
        run_dir = self.resolve_run_dir(run_id)
        protocol_path = run_dir / 'protocol.json'
        summary_path = run_dir / 'summary.csv'
        protocol = json.loads(protocol_path.read_text(encoding='utf-8')) if protocol_path.is_file() else {}

        summary_rows: list[dict[str, Any]] = []
        if summary_path.is_file():
            with summary_path.open(encoding='utf-8') as f:
                summary_rows = list(csv.DictReader(f))

        subdirs = sorted(
            p for p in run_dir.iterdir()
            if p.is_dir() and not p.name.startswith(('_', '.'))
        )
        proto_inputs = protocol.get('inputs') if isinstance(protocol.get('inputs'), list) else []

        items: list[dict[str, Any]] = []
        lot_counts = {k: 0 for k in CLASS_ORDER}
        image_counts = {k: 0 for k in CLASS_ORDER}
        video_counts = {k: 0 for k in CLASS_ORDER}
        image_items = 0
        video_items = 0
        total_frames = 0
        fps_values: list[float] = []
        raw_switches_total = 0
        stable_switches_total = 0
        confirmed_tracks_total = 0
        unconfirmed_tracks_total = 0

        for idx, sub in enumerate(subdirs):
            row = summary_rows[idx] if idx < len(summary_rows) else {}
            p_in = proto_inputs[idx] if idx < len(proto_inputs) and isinstance(proto_inputs[idx], dict) else {}

            is_video = (sub / 'metadata.json').is_file() or row.get('kind') == 'video'
            kind = 'video' if is_video else 'image'
            input_path_str = row.get('input') or p_in.get('path') or sub.name
            display_name = p_in.get('display_name') or Path(input_path_str).name

            if kind == 'image':
                image_items += 1
                dets_path = sub / 'detections.json'
                dets = json.loads(dets_path.read_text(encoding='utf-8')) if dets_path.is_file() else []
                img_meta_path = sub / 'image_meta.json'
                img_meta = json.loads(img_meta_path.read_text(encoding='utf-8')) if img_meta_path.is_file() else {}
                icounts = {
                    k: int(float(row[k])) if row.get(k) not in (None, '') else sum(d.get('raw_class') == k for d in dets)
                    for k in CLASS_ORDER
                }
                for k in CLASS_ORDER:
                    lot_counts[k] += icounts[k]
                    image_counts[k] += icounts[k]
                total_frames += 1
                confs = [float(d['conf']) for d in dets if d.get('conf') is not None]
                pred_img = sub / 'prediction.jpg'
                items.append({
                    'index': idx,
                    'subdir': sub.name,
                    'name': display_name,
                    'kind': 'image',
                    'sha256': p_in.get('sha256'),
                    'counts': icounts,
                    'total': sum(icounts.values()),
                    'shares': _class_shares(icounts),
                    'mean_conf': round(sum(confs) / len(confs), 4) if confs else None,
                    'infer_ms': img_meta.get('infer_ms'),
                    'width': img_meta.get('width'),
                    'height': img_meta.get('height'),
                    'media_url': f'/api/runs/{run_id}/media/{sub.name}/prediction.jpg' if pred_img.is_file() else None,
                    'detections_count': len(dets),
                    'detections': [
                        {
                            'idx': di + 1,
                            'class': d.get('raw_class'),
                            'label_vi': CLASS_LABELS_VI.get(d.get('raw_class', ''), d.get('raw_class', '')),
                            'conf': round(float(d.get('conf', 0.0)), 4),
                            'xyxy': [round(float(x), 1) for x in d.get('xyxy', [])],
                        }
                        for di, d in enumerate(dets)
                    ],
                })
            else:
                video_items += 1
                meta_path = sub / 'metadata.json'
                vmeta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {}
                tracks_path = sub / 'tracks_summary.json'
                tracks = json.loads(tracks_path.read_text(encoding='utf-8')) if tracks_path.is_file() else []

                vcounts = {
                    k: int(vmeta.get('confirmed_counts', {}).get(k, int(float(row.get(k) or 0))))
                    for k in CLASS_ORDER
                }
                for k in CLASS_ORDER:
                    lot_counts[k] += vcounts[k]
                    video_counts[k] += vcounts[k]

                f_proc = int(vmeta.get('frames_processed') or float(row.get('frames') or 0))
                total_frames += f_proc
                eff_fps = vmeta.get('effective_fps')
                if eff_fps:
                    fps_values.append(float(eff_fps))

                raw_sw = int(vmeta.get('class_switches') or 0)
                stb_sw = int(vmeta.get('stable_class_switches') or 0)
                raw_switches_total += raw_sw
                stable_switches_total += stb_sw

                n_conf = sum(1 for t in tracks if t.get('confirmed'))
                n_unconf = len(tracks) - n_conf
                confirmed_tracks_total += n_conf
                unconfirmed_tracks_total += n_unconf

                mp4_candidates = [
                    p for p in sorted(sub.glob('*.mp4'))
                    if not p.name.endswith('_web_h264.mp4') and not p.name.startswith('.')
                ]
                video_rel = f'{sub.name}/{mp4_candidates[0].name}' if mp4_candidates else None

                timeline: list[dict[str, Any]] = []
                fc_path = sub / 'frame_counts.jsonl'
                if fc_path.is_file():
                    raw_lines = fc_path.read_text(encoding='utf-8').splitlines()
                    step = max(1, len(raw_lines) // 240)
                    for li, line in enumerate(raw_lines):
                        if li % step != 0 and li != len(raw_lines) - 1:
                            continue
                        try:
                            rec = json.loads(line)
                            timeline.append({
                                'frame': rec.get('frame', li),
                                'timestamp_sec': round(float(rec.get('timestamp_sec', 0.0)), 2),
                                'infer_ms': rec.get('infer_ms'),
                                'frame_counts': rec.get('frame_counts', {}),
                                'confirmed_counts': rec.get('confirmed_counts', {}),
                            })
                        except Exception:
                            continue

                src_fps = float(vmeta.get('video_info', {}).get('fps') or 30.0)
                enriched_tracks = []
                for t in tracks:
                    first_f = int(t.get('first_frame', 0))
                    last_f = int(t.get('last_frame', first_f))
                    enriched_tracks.append({
                        **t,
                        'label_vi': CLASS_LABELS_VI.get(t.get('resolved_class', ''), t.get('resolved_class', '')),
                        'first_sec': round(first_f / src_fps, 2) if src_fps > 0 else 0.0,
                        'last_sec': round(last_f / src_fps, 2) if src_fps > 0 else 0.0,
                        'duration_sec': round((last_f - first_f) / src_fps, 2) if src_fps > 0 else 0.0,
                    })

                items.append({
                    'index': idx,
                    'subdir': sub.name,
                    'name': display_name,
                    'kind': 'video',
                    'sha256': vmeta.get('video_sha256') or p_in.get('sha256'),
                    'counts': vcounts,
                    'total': sum(vcounts.values()),
                    'shares': _class_shares(vcounts),
                    'frames_processed': f_proc,
                    'sampling_fps': round(float(vmeta.get('source_sampling_fps') or float(row.get('sampling_fps') or 0.0)), 2),
                    'processing_fps': eff_fps,
                    'mean_infer_ms': vmeta.get('mean_infer_ms'),
                    'elapsed_sec': vmeta.get('elapsed_sec'),
                    'count_mode': vmeta.get('config', {}).get('count_mode', protocol.get('count_mode', 'unique_track')),
                    'counting_line': vmeta.get('config', {}).get('counting_line'),
                    'video_info': vmeta.get('video_info'),
                    'unique_tracks_total': len(tracks),
                    'confirmed_tracks': n_conf,
                    'unconfirmed_tracks': n_unconf,
                    'class_switches': raw_sw,
                    'stable_class_switches': stb_sw,
                    'media_url': f'/api/runs/{run_id}/media/{video_rel}' if video_rel else None,
                    'tracks': enriched_tracks,
                    'timeline': timeline,
                })

        total_seeds = sum(lot_counts.values())
        switch_reduction = (
            round(100.0 * (raw_switches_total - stable_switches_total) / raw_switches_total, 1)
            if raw_switches_total > 0
            else None
        )
        dominant_class = max(CLASS_ORDER, key=lambda k: lot_counts[k]) if total_seeds > 0 else None

        return {
            'run_id': run_id,
            'batch_name': protocol.get('batch_name') or run_id,
            'source': protocol.get('source') or 'cli_or_notebook',
            'completed': bool(protocol.get('completed', summary_path.is_file())),
            'created_at': protocol.get('created_at') or datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat(timespec='seconds'),
            'protocol': protocol,
            'lot_summary': {
                'total_seeds': total_seeds,
                'counts': lot_counts,
                'shares': _class_shares(lot_counts),
                'labels_vi': CLASS_LABELS_VI,
                'dominant_class': dominant_class,
                'dominant_label_vi': CLASS_LABELS_VI[dominant_class] if dominant_class else None,
                'item_count': len(items),
                'image_count': image_items,
                'video_count': video_items,
                'image_counts': image_counts,
                'video_counts': video_counts,
                'total_frames_processed': total_frames,
                'mean_processing_fps': round(sum(fps_values) / len(fps_values), 2) if fps_values else None,
                'confirmed_tracks_total': confirmed_tracks_total,
                'unconfirmed_tracks_total': unconfirmed_tracks_total,
                'raw_switches_total': raw_switches_total,
                'stable_switches_total': stable_switches_total,
                'switch_reduction_pct': switch_reduction,
            },
            'items': items,
            'exports': {
                'summary_csv': f'/api/runs/{run_id}/media/summary.csv',
                'protocol_json': f'/api/runs/{run_id}/media/protocol.json',
                'report_json': f'/api/runs/{run_id}/report.json',
                'bundle_zip': f'/api/runs/{run_id}/export.zip',
            },
        }

    def build_export_zip(self, run_id: str, include_video: bool = True) -> bytes:
        run_dir = self.resolve_run_dir(run_id)
        report = self.inspect_run(run_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f'{run_id}/batch_report.json', json.dumps(report, ensure_ascii=False, indent=2) + '\n')
            for p in sorted(run_dir.rglob('*')):
                if not p.is_file():
                    continue
                rel = p.relative_to(run_dir)
                if any(part.startswith(('_', '.')) for part in rel.parts):
                    continue
                if p.name == 'batch_report.json' or p.name.endswith('_web_h264.mp4'):
                    continue
                if not include_video and p.suffix.lower() in VIDEO_EXT:
                    continue
                zf.write(p, f'{run_id}/{rel.as_posix()}')
        return buf.getvalue()


def _serve_file_with_range(
    handler: BaseHTTPRequestHandler,
    file_path: Path,
    content_type: str | None = None,
    download_name: str | None = None,
) -> None:
    file_size = file_path.stat().st_size
    ctype = content_type or mimetypes.guess_type(str(file_path))[0] or 'application/octet-stream'
    range_header = handler.headers.get('Range')

    start = 0
    end = file_size - 1
    status = HTTPStatus.OK

    if range_header and range_header.startswith('bytes=') and file_size > 0:
        m = re.match(r'bytes=(\d*)-(\d*)', range_header.strip())
        if m:
            s_str, e_str = m.groups()
            if s_str:
                start = int(s_str)
                end = int(e_str) if e_str else file_size - 1
            elif e_str:
                suffix_len = int(e_str)
                start = max(0, file_size - suffix_len)
                end = file_size - 1
            if start >= file_size or start > end:
                handler.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                handler.send_header('Content-Range', f'bytes */{file_size}')
                handler.end_headers()
                return
            end = min(end, file_size - 1)
            status = HTTPStatus.PARTIAL_CONTENT

    length = max(0, end - start + 1) if file_size > 0 else 0
    handler.send_response(status)
    handler.send_header('Content-Type', ctype)
    handler.send_header('Accept-Ranges', 'bytes')
    handler.send_header('Content-Length', str(length))
    handler.send_header('Cache-Control', 'no-cache')
    if download_name:
        handler.send_header('Content-Disposition', f'attachment; filename="{download_name}"')
    if status == HTTPStatus.PARTIAL_CONTENT:
        handler.send_header('Content-Range', f'bytes {start}-{end}/{file_size}')
    handler.end_headers()

    if length <= 0:
        return
    with file_path.open('rb') as f:
        f.seek(start)
        rem = length
        while rem > 0:
            chunk = f.read(min(rem, 512 * 1024))
            if not chunk:
                break
            try:
                handler.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                break
            rem -= len(chunk)


def make_handler(engine: LotusAppEngine):
    """Build a request handler class bound to the given LotusAppEngine instance."""

    class LotusWebHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep console logs concise; suppress noisy polling lines
            msg = fmt % args
            if '/api/jobs/' in msg and '200' in msg:
                return
            print(f'[LotusApp] {msg}', flush=True)

        def _send_json(self, data: Any, status: int = HTTPStatus.OK, download_name: str | None = None) -> None:
            body = json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            if download_name:
                self.send_header('Content-Disposition', f'attachment; filename="{download_name}"')
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            download_name: str | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            if download_name:
                self.send_header('Content-Disposition', f'attachment; filename="{download_name}"')
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(length) if length > 0 else b'{}'
            return json.loads(raw.decode('utf-8'))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)

            try:
                if path in ('/', '/index.html'):
                    html = UI_HTML_PATH.read_bytes()
                    self._send_bytes(html, 'text/html; charset=utf-8')
                    return

                if path == '/api/info':
                    self._send_json(engine.app_info())
                    return

                if path == '/api/runs':
                    self._send_json({'runs': engine.list_runs()})
                    return

                if path == '/api/samples/preview.jpg':
                    rel = (qs.get('path') or [''])[0]
                    sample_file = engine.resolve_sample_path(rel)
                    jpg, _ = _encode_preview_jpeg(sample_file, max_side=1280)
                    self._send_bytes(jpg, 'image/jpeg')
                    return

                m_stage = re.fullmatch(r'/api/staged/([A-Za-z0-9_-]+)/preview\.jpg', path)
                if m_stage:
                    staged_file, _ = engine.resolve_staged_file(m_stage.group(1))
                    jpg, _ = _encode_preview_jpeg(staged_file, max_side=1280)
                    self._send_bytes(jpg, 'image/jpeg')
                    return

                m_job = re.fullmatch(r'/api/jobs/([A-Za-z0-9_-]+)', path)
                if m_job:
                    self._send_json(engine.get_job(m_job.group(1)))
                    return

                m_run = re.fullmatch(r'/api/runs/([^/]+)', path)
                if m_run:
                    self._send_json(engine.inspect_run(m_run.group(1)))
                    return

                m_rep = re.fullmatch(r'/api/runs/([^/]+)/report\.json', path)
                if m_rep:
                    rid = m_rep.group(1)
                    self._send_json(engine.inspect_run(rid), download_name=f'lotus_report_{rid}.json')
                    return

                m_zip = re.fullmatch(r'/api/runs/([^/]+)/export\.zip', path)
                if m_zip:
                    rid = m_zip.group(1)
                    inc_video = (qs.get('include_video') or ['1'])[0] != '0'
                    zbytes = engine.build_export_zip(rid, include_video=inc_video)
                    self._send_bytes(zbytes, 'application/zip', download_name=f'lotus_lot_{rid}.zip')
                    return

                m_media = re.fullmatch(r'/api/runs/([^/]+)/media/(.+)', path)
                if m_media:
                    rid, rel_sub = m_media.group(1), m_media.group(2)
                    run_dir = engine.resolve_run_dir(rid)
                    target = (run_dir / rel_sub).resolve()
                    if not target.is_relative_to(run_dir) or not target.is_file():
                        raise FileNotFoundError(rel_sub)
                    if target.suffix.lower() == '.mp4' and (qs.get('raw') or ['0'])[0] != '1':
                        target = ensure_browser_playable_mp4(target)
                    dl = target.name if (qs.get('download') or ['0'])[0] == '1' else None
                    _serve_file_with_range(self, target, download_name=dl)
                    return

                self._send_json({'error': f'Không tìm thấy đường dẫn: {path}'}, status=HTTPStatus.NOT_FOUND)
            except FileNotFoundError as exc:
                self._send_json({'error': str(exc)}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, PermissionError) as exc:
                self._send_json({'error': str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({'error': f'Lỗi máy chủ: {exc}'}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)

            try:
                if path == '/api/upload':
                    filename = (qs.get('filename') or [self.headers.get('X-Filename') or 'upload.bin'])[0]
                    length = int(self.headers.get('Content-Length') or 0)
                    meta = engine.stage_upload_stream(filename, self.rfile, length)
                    self._send_json(meta, status=HTTPStatus.CREATED)
                    return

                if path == '/api/jobs':
                    payload = self._read_json_body()
                    job = engine.submit_job(payload)
                    self._send_json(job, status=HTTPStatus.ACCEPTED)
                    return

                self._send_json({'error': f'Không tìm thấy endpoint POST: {path}'}, status=HTTPStatus.NOT_FOUND)
            except FileNotFoundError as exc:
                self._send_json({'error': str(exc)}, status=HTTPStatus.NOT_FOUND)
            except (ValueError, PermissionError, json.JSONDecodeError) as exc:
                self._send_json({'error': str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({'error': f'Lỗi máy chủ: {exc}'}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return LotusWebHandler


def _pick_port(host: str, preferred_port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, preferred_port))
            return preferred_port
        except OSError:
            s.bind((host, 0))
            return int(s.getsockname()[1])


def create_server(
    host: str = '127.0.0.1',
    port: int = 8765,
    root: Path = REPO_ROOT,
    engine: LotusAppEngine | None = None,
) -> tuple[ThreadingHTTPServer, LotusAppEngine]:
    app_engine = engine or LotusAppEngine(root=root)
    actual_port = _pick_port(host, port) if port > 0 else 0
    server = ThreadingHTTPServer((host, actual_port), make_handler(app_engine))
    return server, app_engine


def main() -> None:
    parser = argparse.ArgumentParser(description='Lotus Seed Lot Classification & Statistics Web App')
    parser.add_argument('--host', default='127.0.0.1', help='Địa chỉ lắng nghe (mặc định: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8765, help='Cổng HTTP ưu tiên (mặc định: 8765)')
    parser.add_argument('--no-browser', action='store_true', help='Không tự mở trình duyệt khi khởi động')
    args = parser.parse_args()

    server, engine = create_server(host=args.host, port=args.port, root=REPO_ROOT)
    host, actual_port = server.server_address[:2]
    url = f'http://{host}:{actual_port}'
    info = engine.app_info()

    print('=' * 68, flush=True)
    print(f'  Lotus Seed Lot Dashboard — {url}', flush=True)
    print(f'  Model    : {info["model"]["name"]} ({info["model"]["device"]})', flush=True)
    print(f'  SHA256   : {info["model"]["weights_sha256"]}', flush=True)
    print(f'  Verified : {info["model"]["sha256_verified"]}', flush=True)
    print('  Nhấn Ctrl+C để dừng máy chủ.', flush=True)
    print('=' * 68, flush=True)

    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nĐang đóng máy chủ...', flush=True)
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
