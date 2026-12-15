"""Managed OpenCV + Ultralytics video inference, tracking, and comparison pipeline for Lotus.

Keeps video frame preprocessing aligned with ``scripts/lotus_preprocess.py`` (explicit BGR<->RGB
handling, label-independent square letterbox with LANCZOS and RGB (114, 114, 114) padding), maps
detections back to original video coordinates, stabilizes per-track class labels across frames,
and exports structured artifacts plus side-by-side resolution/model comparison tables.
"""
from __future__ import annotations

import hashlib
import math
import json
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

try:
    from .lotus_models import detector_metadata, load_detector
    from .lotus_preprocess import plan_transform, render_image
except ImportError:
    from lotus_models import detector_metadata, load_detector
    from lotus_preprocess import plan_transform, render_image

LOTUS_CLASS_NAMES = {0: 'immature', 1: 'mature', 2: 'overripe'}
LOTUS_CLASS_COLORS_BGR = {
    0: (60, 200, 80),    # immature: green
    1: (0, 185, 255),    # mature: amber/orange
    2: (190, 90, 220),   # overripe: magenta/violet (visible on dark seeds)
}


@dataclass(frozen=True)
class VideoRunConfig:
    """Explicit configuration for a single managed Lotus video run."""
    input_size: int = 1280
    preprocess_mode: str = 'lotus_letterbox'  # 'lotus_letterbox' | 'raw'
    color_balance: str = 'none'               # 'none' | 'auto_paper_wb'
    conf: float = 0.25
    iou: float = 0.45
    max_det: int = 1000
    device: str = 'auto'
    mode: str = 'track'                       # 'track' | 'predict'
    tracker: str = 'bytetrack.yaml'
    count_mode: str = 'unique_track'          # 'unique_track' | 'counting_line'
    min_track_frames: int = 5
    vote_strategy: str = 'confidence_sum'     # 'confidence_sum' | 'majority'
    counting_line: tuple[tuple[int, int], tuple[int, int]] | None = None
    trail_len: int = 20
    max_frames: int | None = None
    frame_stride: int = 1
    sample_fps: float | None = None         # Approximate target; actual FPS/stride logged
    vote_window: int | None = None          # Number of sampled observations, not source frames
    min_vote_share: float = 0.0             # Vote support; not calibrated probability
    min_track_seconds: float = 0.0
    max_duration_seconds: float | None = None
    save_video: bool = True
    save_labels: bool = False
    draw_trails: bool = True
    draw_hud: bool = True
    compact_labels: bool = False
    model_label: str = ''

    def validate(self) -> None:
        if self.input_size < 32 or self.input_size % 32 != 0:
            raise ValueError('input_size must be a positive multiple of 32 (at least 32)')
        if self.preprocess_mode not in {'lotus_letterbox', 'raw'}:
            raise ValueError(f'Unsupported preprocess_mode: {self.preprocess_mode}')
        if self.color_balance not in {'none', 'auto_paper_wb'}:
            raise ValueError(f'Unsupported color_balance: {self.color_balance}')
        if self.mode not in {'track', 'predict'}:
            raise ValueError(f'Unsupported mode: {self.mode}')
        if self.count_mode not in {'unique_track', 'counting_line'}:
            raise ValueError(f'Unsupported count_mode: {self.count_mode}')
        if self.count_mode == 'counting_line' and self.counting_line is None:
            raise ValueError('counting_line must be provided when count_mode="counting_line"')
        if self.vote_strategy not in {'confidence_sum', 'majority'}:
            raise ValueError(f'Unsupported vote_strategy: {self.vote_strategy}')
        if self.min_track_frames < 1:
            raise ValueError('min_track_frames must be >= 1')
        if self.frame_stride < 1:
            raise ValueError('frame_stride must be >= 1')
        if self.sample_fps is not None and (not math.isfinite(self.sample_fps) or self.sample_fps<=0 or self.frame_stride!=1):
            raise ValueError('sample_fps must be positive; use sample_fps OR frame_stride')
        if self.vote_window is not None and self.vote_window<self.min_track_frames:
            raise ValueError('vote_window must be >= min_track_frames')
        if not 0<=self.min_vote_share<=1 or not math.isfinite(self.min_track_seconds) or self.min_track_seconds<0:
            raise ValueError('Invalid vote share or track duration')
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError('max_frames must be >= 1 or None')
        if self.max_duration_seconds is not None and (not math.isfinite(self.max_duration_seconds) or self.max_duration_seconds<=0):
            raise ValueError('max_duration_seconds must be positive')


def resolve_device(device: str = 'auto') -> str:
    if device != 'auto':
        return device
    if torch.cuda.is_available():
        return '0'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def get_video_info(video_path: str | Path) -> dict[str, Any]:
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    duration_sec = (frame_count / fps) if fps > 0 else 0.0
    return {
        'path': str(path),
        'name': path.name,
        'fps': fps,
        'frame_count': frame_count,
        'width': width,
        'height': height,
        'duration_sec': round(duration_sec, 3),
    }


def read_frame(video_path: str | Path, frame_idx: int = 0) -> np.ndarray:
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    try:
        if frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise ValueError(f'Cannot read frame {frame_idx} from {path}')
    return frame


def estimate_paper_wb_gains(
    frame_bgr: np.ndarray,
    min_val: int = 155,
    max_sat: int = 55,
    min_pixel_fraction: float = 0.015,
    max_gain_delta: float = 0.18,
) -> np.ndarray:
    """Estimate luminance-preserving Von Kries BGR white-balance gains from neutral sorting-table pixels."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 2] >= min_val) & (hsv[..., 1] <= max_sat)
    if float(mask.mean()) < min_pixel_fraction:
        return np.ones(3, dtype=np.float32)
    med_bgr = np.median(frame_bgr[mask].astype(np.float32), axis=0)
    if np.any(med_bgr < 40.0):
        return np.ones(3, dtype=np.float32)
    lum = float(0.114 * med_bgr[0] + 0.587 * med_bgr[1] + 0.299 * med_bgr[2])
    gains = lum / np.maximum(med_bgr, 1.0)
    return np.clip(gains, 1.0 - max_gain_delta, 1.0 + max_gain_delta).astype(np.float32)


def apply_von_kries_gains(frame_bgr: np.ndarray, gains_bgr: np.ndarray) -> np.ndarray:
    """Apply diagonal BGR white-balance gains without modifying spatial geometry."""
    if np.allclose(gains_bgr, 1.0, atol=1e-3):
        return frame_bgr
    scaled = frame_bgr.astype(np.float32) * gains_bgr.reshape((1, 1, 3))
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def preprocess_frame_bgr(
    frame_bgr: np.ndarray,
    input_size: int = 1280,
    preprocess_mode: str = 'lotus_letterbox',
    color_balance: str = 'none',
    wb_gains_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Prepare a BGR OpenCV frame for Ultralytics inference without channel swaps.

    When ``preprocess_mode == 'lotus_letterbox'``, mirrors ``scripts/lotus_preprocess.py``:
    optional scene-level Von Kries white balance -> BGR -> RGB PIL -> label-independent square letterbox
    (LANCZOS + RGB (114, 114, 114) pad) -> explicit RGB -> BGR numpy array for Ultralytics.
    """
    if color_balance not in {'none', 'auto_paper_wb'}:
        raise ValueError(f'Unsupported color_balance: {color_balance}')
    work_bgr = frame_bgr
    if color_balance == 'auto_paper_wb':
        gains = wb_gains_bgr if wb_gains_bgr is not None else estimate_paper_wb_gains(frame_bgr)
        work_bgr = apply_von_kries_gains(frame_bgr, gains)
    elif wb_gains_bgr is not None:
        work_bgr = apply_von_kries_gains(frame_bgr, wb_gains_bgr)

    if preprocess_mode == 'raw':
        return work_bgr, None
    if preprocess_mode != 'lotus_letterbox':
        raise ValueError(f'Unsupported preprocess_mode: {preprocess_mode}')
    height, width = work_bgr.shape[:2]
    plan = plan_transform(width, height, [], size=input_size, crop_allowed=False)
    rgb_pil = Image.fromarray(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB))
    rendered_rgb = render_image(rgb_pil, plan)
    rendered_bgr = cv2.cvtColor(np.asarray(rendered_rgb), cv2.COLOR_RGB2BGR)
    return rendered_bgr, plan


def map_box_to_original(
    box_xyxy: tuple[float, float, float, float] | np.ndarray,
    plan: dict[str, Any] | None,
    orig_w: int,
    orig_h: int,
) -> tuple[float, float, float, float]:
    """Map an xyxy box from preprocessed canvas coordinates back to original frame coordinates."""
    x1, y1, x2, y2 = (float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3]))
    if plan is not None:
        x0, y0 = float(plan['crop'][0]), float(plan['crop'][1])
        sx, sy = float(plan['scale_x']), float(plan['scale_y'])
        px, py = float(plan['pad_left']), float(plan['pad_top'])
        x1 = (x1 - px) / sx + x0
        y1 = (y1 - py) / sy + y0
        x2 = (x2 - px) / sx + x0
        y2 = (y2 - py) / sy + y0
    x1 = max(0.0, min(float(orig_w), x1))
    y1 = max(0.0, min(float(orig_h), y1))
    x2 = max(0.0, min(float(orig_w), x2))
    y2 = max(0.0, min(float(orig_h), y2))
    return (x1, y1, x2, y2)


def _point_side_of_line(point: tuple[float, float], line: tuple[tuple[int, int], tuple[int, int]]) -> float:
    (x1, y1), (x2, y2) = line
    x, y = point
    return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)


def has_crossed_line(
    prev_pt: tuple[float, float],
    curr_pt: tuple[float, float],
    line: tuple[tuple[int, int], tuple[int, int]],
) -> bool:
    s1 = _point_side_of_line(prev_pt, line)
    s2 = _point_side_of_line(curr_pt, line)
    return (s1 == 0) or (s2 == 0) or (s1 * s2 < 0)


class TrackAggregator:
    """Tracks per-ID trajectories, stabilizes class labels, and counts unique seeds."""

    def __init__(
        self,
        class_names: dict[int, str] = LOTUS_CLASS_NAMES,
        count_mode: str = 'unique_track',
        min_track_frames: int = 5,
        vote_strategy: str = 'confidence_sum',
        counting_line: tuple[tuple[int, int], tuple[int, int]] | None = None,
        trail_len: int = 20,
        vote_window: int | None = None,
        min_vote_share: float = 0.0,
        min_track_seconds: float = 0.0,
        source_fps: float = 30.0,
    ) -> None:
        self.class_names = dict(class_names)
        self.count_mode = count_mode
        self.min_track_frames = min_track_frames
        self.vote_strategy = vote_strategy
        self.counting_line = counting_line
        self.trail_len = trail_len
        self.vote_window=vote_window
        self.min_vote_share=min_vote_share
        self.min_track_seconds=min_track_seconds
        self.source_fps=source_fps

        self.tracks: dict[int, dict[str, Any]] = {}
        self.class_switches: int = 0
        self.stable_class_switches: int = 0

    def update(self, frame_idx: int, detections: list[dict[str, Any]]) -> None:
        """Update track histories with detections mapped to original frame coordinates."""
        for det in detections:
            tid = det['track_id']
            if tid is None or tid < 0:
                continue
            cid = int(det['raw_cls_id'])
            conf = float(det['conf'])
            x1, y1, x2, y2 = det['xyxy']
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            state = self.tracks.get(tid)
            if state is None:
                state = {
                    'first_frame': frame_idx,
                    'last_frame': frame_idx,
                    'frames_seen': 0,
                    'class_frame_counts': Counter(),
                    'class_conf_sums': defaultdict(float),
                    'last_raw_cls_id': cid,
                    'switches': 0,
                    'trail': deque(maxlen=self.trail_len),
                    'crossed': False,
                    'observations': deque(),
                }
                self.tracks[tid] = state
            elif state['last_raw_cls_id'] != cid:
                state['switches'] += 1
                self.class_switches += 1
                state['last_raw_cls_id'] = cid

            state['last_frame'] = frame_idx
            state['frames_seen'] += 1
            state['class_frame_counts'][cid] += 1
            state['class_conf_sums'][cid] += conf
            state['observations'].append((cid,conf))
            if self.vote_window is not None and len(state['observations'])>self.vote_window:
                old_c,old_conf=state['observations'].popleft()
                state['class_frame_counts'][old_c]-=1
                state['class_conf_sums'][old_c]-=old_conf
            stable=self.resolved_class_id(tid)
            if 'last_stable_cls_id' in state and stable!=state['last_stable_cls_id']:
                self.stable_class_switches+=1
            state['last_stable_cls_id']=stable
            if state['trail'] and self.counting_line is not None and not state['crossed']:
                if has_crossed_line(state['trail'][-1], (cx, cy), self.counting_line):
                    state['crossed'] = True
            state['trail'].append((cx, cy))

    def resolved_class_id(self, track_id: int) -> int:
        state = self.tracks[track_id]
        candidates = [cid for cid,n in state['class_frame_counts'].items() if n>0]
        if self.vote_strategy == 'confidence_sum':
            return max(
                candidates,
                key=lambda cid: (state['class_conf_sums'][cid], state['class_frame_counts'][cid], -cid),
            )
        return max(
            candidates,
            key=lambda cid: (state['class_frame_counts'][cid], state['class_conf_sums'][cid], -cid),
        )

    def is_confirmed(self, track_id: int) -> bool:
        state = self.tracks[track_id]
        if (state['last_frame']-state['first_frame'])/self.source_fps<self.min_track_seconds:
            return False
        if self.vote_share(track_id)<self.min_vote_share:
            return False
        if self.count_mode == 'counting_line':
            return bool(state['crossed']) and state['frames_seen'] >= self.min_track_frames
        return state['frames_seen'] >= self.min_track_frames

    def vote_share(self, track_id: int) -> float:
        state=self.tracks[track_id];cid=self.resolved_class_id(track_id)
        scores=state['class_conf_sums'] if self.vote_strategy=='confidence_sum' else state['class_frame_counts']
        total=sum(scores.values())
        return float(scores[cid]/total) if total>0 else 0.0

    def confirmed_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in self.class_names.values()}
        for tid in self.tracks:
            if self.is_confirmed(tid):
                cid = self.resolved_class_id(tid)
                counts[self.class_names[cid]] += 1
        return counts

    def export_tracks(self) -> list[dict[str, Any]]:
        rows = []
        for tid in sorted(self.tracks):
            state = self.tracks[tid]
            cid = self.resolved_class_id(tid)
            rows.append({
                'track_id': int(tid),
                'confirmed': self.is_confirmed(tid),
                'decision': self.class_names[cid] if self.is_confirmed(tid) else 'unconfirmed',
                'vote_share': self.vote_share(tid),
                'observations_in_vote': len(state['observations']),
                'resolved_cls_id': int(cid),
                'resolved_class': self.class_names[cid],
                'frames_seen': int(state['frames_seen']),
                'first_frame': int(state['first_frame']),
                'last_frame': int(state['last_frame']),
                'class_switches': int(state['switches']),
                'class_frame_counts': {
                    self.class_names[k]: int(v) for k, v in sorted(state['class_frame_counts'].items())
                },
                'class_conf_sums': {
                    self.class_names[k]: round(float(v), 4) for k, v in sorted(state['class_conf_sums'].items())
                },
            })
        return rows


def _reset_tracker(model: Any) -> None:
    predictor = getattr(model, 'predictor', None)
    if predictor is None:
        return
    trackers = getattr(predictor, 'trackers', None)
    if trackers:
        for tracker in trackers:
            if hasattr(tracker, 'reset'):
                tracker.reset()


def _extract_detections(
    result: Any,
    plan: dict[str, Any] | None,
    orig_w: int,
    orig_h: int,
    class_names: dict[int, str],
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections
    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    if result.boxes.id is not None:
        track_ids = result.boxes.id.cpu().numpy().astype(int).tolist()
    else:
        track_ids = [None] * len(boxes_xyxy)

    for box, conf, cid, tid in zip(boxes_xyxy, confs, clss, track_ids):
        ox1, oy1, ox2, oy2 = map_box_to_original(box, plan, orig_w, orig_h)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        detections.append({
            'xyxy': (ox1, oy1, ox2, oy2),
            'conf': float(conf),
            'raw_cls_id': int(cid),
            'raw_class': class_names[int(cid)],
            'track_id': None if tid is None else int(tid),
        })
    return detections


def _run_model_step(
    model: Any,
    model_input_bgr: np.ndarray,
    config: VideoRunConfig,
    device: str,
    use_track: bool,
) -> Any:
    common_kwargs: dict[str, Any] = {
        'imgsz': config.input_size,
        'conf': config.conf,
        'iou': config.iou,
        'max_det': config.max_det,
        'device': device,
        'verbose': False,
    }
    if config.preprocess_mode == 'lotus_letterbox':
        common_kwargs['rect'] = False
    if use_track:
        results = model.track(
            source=model_input_bgr,
            persist=True,
            tracker=config.tracker,
            **common_kwargs,
        )
    else:
        results = model.predict(source=model_input_bgr, **common_kwargs)
    return results[0]


def draw_frame_annotations(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    aggregator: TrackAggregator | None,
    config: VideoRunConfig,
    frame_counts: dict[str, int],
    confirmed_counts: dict[str, int],
    infer_ms: float,
    class_names: dict[int, str] = LOTUS_CLASS_NAMES,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    if config.count_mode == 'counting_line' and config.counting_line is not None:
        p1, p2 = config.counting_line
        cv2.line(canvas, p1, p2, (0, 255, 255), 3)
        cv2.putText(canvas, 'COUNT LINE', (p1[0], max(28, p1[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det['xyxy'])
        tid = det['track_id']
        if aggregator is not None and tid is not None and tid in aggregator.tracks:
            cid = aggregator.resolved_class_id(tid)
            confirmed = aggregator.is_confirmed(tid)
        else:
            cid = det['raw_cls_id']
            confirmed = True

        color = LOTUS_CLASS_COLORS_BGR.get(cid, (255, 255, 255))
        thickness = 2 if confirmed else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label_parts = []
        if tid is not None:
            label_parts.append(f'#{tid}')
        label_parts.append(class_names[cid][:3] if config.compact_labels else class_names[cid])
        if aggregator is not None and tid is not None and tid in aggregator.tracks:
            label_parts.append(f"v{aggregator.vote_share(tid):.2f}" if config.compact_labels else f"vote={aggregator.vote_share(tid):.2f}")
            if not config.compact_labels:label_parts.append(f"raw={det['raw_class']}:{det['conf']:.2f}")
            if not confirmed:label_parts.append('?' if config.compact_labels else 'pending')
        else:
            label_parts.append(f"{det['conf']:.2f}")
        label = ' '.join(label_parts)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 6, ty + baseline), color, -1)
        cv2.putText(canvas, label, (x1 + 3, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2, cv2.LINE_AA)

        if config.draw_trails and aggregator is not None and tid is not None and tid in aggregator.tracks:
            pts = list(aggregator.tracks[tid]['trail'])
            for i in range(1, len(pts)):
                p_prev = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                p_curr = (int(round(pts[i][0])), int(round(pts[i][1])))
                cv2.line(canvas, p_prev, p_curr, color, 2)

    if config.draw_hud:
        header = f"{config.model_label or 'Lotus'} | {config.input_size}px ({config.preprocess_mode})"
        lines = [
            header,
            f"Infer: {infer_ms:.1f} ms | Mode: {config.mode} ({config.count_mode})",
            (f"Frame: total={sum(frame_counts.values())} | "
             + ' '.join(f'{k[:3]}={frame_counts.get(k, 0)}' for k in class_names.values())),
        ]
        if config.mode == 'track':
            lines.append(
                f"Unique (>={config.min_track_frames}f): total={sum(confirmed_counts.values())} | "
                + ' '.join(f'{k[:3]}={confirmed_counts.get(k, 0)}' for k in class_names.values())
            )
        pad = 10
        line_h = 24
        box_w = min(canvas.shape[1] - 20, 560)
        box_h = pad * 2 + line_h * len(lines)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        for idx, text in enumerate(lines):
            cv2.putText(canvas, text, (20, 10 + pad + (idx + 1) * line_h - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def inspect_frame_comparison(
    weights_or_model: str | Path | Any,
    frame_bgr: np.ndarray,
    sizes: tuple[int, ...] = (1280, 2048),
    conf: float = 0.25,
    iou: float = 0.45,
    max_det: int = 1000,
    device: str = 'auto',
    preprocess_mode: str = 'lotus_letterbox',
    color_balance: str = 'none',
    model_label: str = '',
) -> dict[str, Any]:
    """Run single-frame inference across multiple input sizes for visual & color diagnostics."""
    model = load_detector(str(weights_or_model)) if isinstance(weights_or_model, (str, Path)) else weights_or_model
    if model.names != LOTUS_CLASS_NAMES:
        raise ValueError(f'Unexpected class order: {model.names}')
    resolved_device = resolve_device(device)
    orig_h, orig_w = frame_bgr.shape[:2]

    annotated_frames: dict[int, np.ndarray] = {}
    preprocessed_frames: dict[int, np.ndarray] = {}
    detections_by_size: dict[int, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []

    for size in sizes:
        cfg = VideoRunConfig(
            input_size=size,
            preprocess_mode=preprocess_mode,
            color_balance=color_balance,
            conf=conf,
            iou=iou,
            max_det=max_det,
            device=resolved_device,
            mode='predict',
            draw_trails=False,
            draw_hud=True,
            model_label=model_label or Path(str(weights_or_model)).stem if isinstance(weights_or_model, (str, Path)) else model_label,
        )
        cfg.validate()
        model_input_bgr, plan = preprocess_frame_bgr(
            frame_bgr,
            input_size=size,
            preprocess_mode=preprocess_mode,
            color_balance=color_balance,
        )
        t0 = time.perf_counter()
        result = _run_model_step(model, model_input_bgr, cfg, resolved_device, use_track=False)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        dets = _extract_detections(result, plan, orig_w, orig_h, LOTUS_CLASS_NAMES)
        counts = {name: sum(1 for d in dets if d['raw_class'] == name) for name in LOTUS_CLASS_NAMES.values()}
        annotated = draw_frame_annotations(frame_bgr, dets, None, cfg, counts, counts, infer_ms, LOTUS_CLASS_NAMES)

        annotated_frames[size] = annotated
        preprocessed_frames[size] = model_input_bgr
        detections_by_size[size] = dets
        mean_conf = float(np.mean([d['conf'] for d in dets])) if dets else 0.0
        summary_rows.append({
            'input_size': size,
            'preprocess_mode': preprocess_mode,
            'color_balance': color_balance,
            **counts,
            'total': len(dets),
            'mean_conf': round(mean_conf, 4),
            'infer_ms': round(infer_ms, 2),
        })

    return {
        'annotated_frames': annotated_frames,
        'preprocessed_frames': preprocessed_frames,
        'detections': detections_by_size,
        'summary_rows': summary_rows,
    }


def _write_yolo_labels(label_path: Path, detections: list[dict[str, Any]], orig_w: int, orig_h: int) -> None:
    lines = []
    for det in detections:
        x1, y1, x2, y2 = det['xyxy']
        xc = ((x1 + x2) / 2.0) / orig_w
        yc = ((y1 + y2) / 2.0) / orig_h
        bw = (x2 - x1) / orig_w
        bh = (y2 - y1) / orig_h
        lines.append(f"{det['raw_cls_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {det['conf']:.6f}")
    label_path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')


def _open_video_writer(out_video_path: Path, fps_out: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """Prefer browser-playable H.264 (avc1) MP4 output, falling back to mp4v."""
    for codec in ('avc1', 'mp4v'):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_video_path), fourcc, fps_out, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise RuntimeError(f'Cannot initialize VideoWriter at {out_video_path}')


def run_video_pipeline(
    weights_or_model: str | Path | Any,
    video_path: str | Path,
    output_dir: str | Path,
    config: VideoRunConfig,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Run managed OpenCV video inference/tracking with Lotus-aligned preprocessing."""
    config.validate()
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path: Path | None = None
    if isinstance(weights_or_model, (str, Path)):
        weights_path = Path(weights_or_model).resolve()
        model = load_detector(str(weights_path))
    else:
        model = weights_or_model

    if model.names != LOTUS_CLASS_NAMES:
        raise ValueError(f'Unexpected class order: {model.names}')

    resolved_device = resolve_device(config.device)
    _reset_tracker(model)

    info = get_video_info(video_path)
    orig_w, orig_h = info['width'], info['height']
    fps_in = info['fps'] if info['fps'] > 0 else 25.0
    stride=max(1,round(fps_in/config.sample_fps)) if config.sample_fps is not None else config.frame_stride
    fps_out = fps_in / stride

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video_path}')

    out_video_path = output_dir / f'{video_path.stem}_{config.input_size}.mp4'
    writer = None
    video_codec = None
    if config.save_video:
        try:
            writer, video_codec = _open_video_writer(out_video_path, fps_out, (orig_w, orig_h))
        except BaseException:
            cap.release()
            raise

    max_source_frames = info['frame_count'] if info['frame_count'] > 0 else 0
    if config.max_duration_seconds is not None and fps_in > 0:
        dur_frames = int(math.ceil(config.max_duration_seconds * fps_in))
        max_source_frames = min(max_source_frames, dur_frames) if max_source_frames > 0 else dur_frames
    estimated_total = math.ceil(max_source_frames / stride) if max_source_frames > 0 else None
    if config.max_frames is not None:
        estimated_total = min(estimated_total, config.max_frames) if estimated_total is not None else config.max_frames

    labels_dir = output_dir / 'labels'
    if config.save_labels:
        labels_dir.mkdir(parents=True, exist_ok=True)

    aggregator = TrackAggregator(
        class_names=LOTUS_CLASS_NAMES,
        count_mode=config.count_mode,
        min_track_frames=config.min_track_frames,
        vote_strategy=config.vote_strategy,
        counting_line=config.counting_line,
        trail_len=config.trail_len,
        vote_window=config.vote_window,min_vote_share=config.min_vote_share,
        min_track_seconds=config.min_track_seconds,source_fps=fps_in,
    ) if config.mode == 'track' else None

    frame_counts_path = output_dir / 'frame_counts.jsonl'
    raw_frame_idx = 0
    processed_frames = 0
    total_box_detections = 0
    total_infer_ms = 0.0
    wb_ema_gains: np.ndarray | None = None
    t_start = time.perf_counter()

    try:
        with frame_counts_path.open('w', encoding='utf-8') as stream:
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                if config.max_duration_seconds is not None and raw_frame_idx/fps_in>=config.max_duration_seconds:
                    break
                if raw_frame_idx % stride != 0:
                    raw_frame_idx += 1
                    continue

                if config.color_balance == 'auto_paper_wb':
                    inst_gains = estimate_paper_wb_gains(frame_bgr)
                    wb_ema_gains = inst_gains if wb_ema_gains is None else (0.85 * wb_ema_gains + 0.15 * inst_gains)

                model_input_bgr, plan = preprocess_frame_bgr(
                    frame_bgr,
                    input_size=config.input_size,
                    preprocess_mode=config.preprocess_mode,
                    color_balance=config.color_balance,
                    wb_gains_bgr=wb_ema_gains,
                )
                t0 = time.perf_counter()
                result = _run_model_step(
                    model,
                    model_input_bgr,
                    config,
                    resolved_device,
                    use_track=(config.mode == 'track'),
                )
                infer_ms = (time.perf_counter() - t0) * 1000.0
                total_infer_ms += infer_ms

                dets = _extract_detections(result, plan, orig_w, orig_h, LOTUS_CLASS_NAMES)
                total_box_detections += len(dets)
                if aggregator is not None:
                    aggregator.update(raw_frame_idx, dets)

                frame_counts = {name: 0 for name in LOTUS_CLASS_NAMES.values()}
                for d in dets:
                    frame_counts[d['raw_class']] += 1
                confirmed_counts = aggregator.confirmed_counts() if aggregator is not None else frame_counts

                stream.write(json.dumps({
                    'video': video_path.name,
                    'frame': raw_frame_idx,
                    'timestamp_sec': raw_frame_idx/fps_in,
                    'infer_ms': round(infer_ms, 2),
                    'frame_counts': frame_counts,
                    'confirmed_counts': confirmed_counts,
                    'detections': [dict(d,stable_class=(LOTUS_CLASS_NAMES[aggregator.resolved_class_id(d['track_id'])]
                        if aggregator is not None and d['track_id'] in aggregator.tracks else d['raw_class']),
                        vote_share=(aggregator.vote_share(d['track_id']) if aggregator is not None and d['track_id'] in aggregator.tracks else None),
                        accepted=(aggregator.is_confirmed(d['track_id']) if aggregator is not None and d['track_id'] in aggregator.tracks else config.mode=='predict')) for d in dets],
                }) + '\n')

                if config.save_labels:
                    _write_yolo_labels(labels_dir / f'{video_path.stem}_{raw_frame_idx:06d}.txt', dets, orig_w, orig_h)

                if writer is not None:
                    annotated = draw_frame_annotations(
                        frame_bgr,
                        dets,
                        aggregator,
                        config,
                        frame_counts,
                        confirmed_counts,
                        infer_ms,
                        LOTUS_CLASS_NAMES,
                    )
                    writer.write(annotated)

                processed_frames += 1
                if progress_callback is not None:
                    progress_callback({
                        'processed_frames': processed_frames,
                        'estimated_total_frames': estimated_total,
                        'source_frame': raw_frame_idx,
                        'timestamp_sec': round(raw_frame_idx / fps_in, 3),
                        'infer_ms': round(infer_ms, 2),
                        'frame_counts': dict(frame_counts),
                        'confirmed_counts': dict(confirmed_counts),
                    })
                if processed_frames==1 or processed_frames%25==0:
                    print(f'{video_path.name}: processed={processed_frames}, source_frame={raw_frame_idx}, sample_rate={fps_out:.2f} fps',flush=True)
                raw_frame_idx += 1
                if config.max_frames is not None and processed_frames >= config.max_frames:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    elapsed_sec = time.perf_counter() - t_start
    final_counts = aggregator.confirmed_counts() if aggregator is not None else {name: 0 for name in LOTUS_CLASS_NAMES.values()}
    tracks_export = aggregator.export_tracks() if aggregator is not None else []
    (output_dir / 'tracks_summary.json').write_text(
        json.dumps(tracks_export, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    meta = {
        'run_label': config.model_label or (weights_path.parent.parent.name if weights_path else 'in_memory_model'),
        'video': video_path.name,
        'video_path': str(video_path),
        'video_sha256': hashlib.sha256(video_path.read_bytes()).hexdigest(),
        'video_info': info,
        'weights': str(weights_path) if weights_path else None,
        'config': asdict(config),
        'device_resolved': resolved_device,
        'frames_processed': processed_frames,
        'source_frame_stride': stride,
        'source_sampling_fps': fps_out,
        'timestamp_basis': 'source frame index / declared FPS; CFR approximation, no VFR presentation timestamps',
        'weights_sha256': hashlib.sha256(weights_path.read_bytes()).hexdigest() if weights_path else None,
        'counting_limit': 'Track IDs may fragment; unique-track count is not guaranteed unique physical objects.',
        'elapsed_sec': round(elapsed_sec, 3),
        'effective_fps': round(processed_frames / elapsed_sec, 2) if elapsed_sec > 0 else 0.0,
        'mean_infer_ms': round(total_infer_ms / processed_frames, 2) if processed_frames > 0 else 0.0,
        'mean_boxes_per_frame': round(total_box_detections / processed_frames, 2) if processed_frames > 0 else 0.0,
        'unique_tracks_total': len(tracks_export),
        'confirmed_counts': final_counts,
        'confirmed_total': sum(final_counts.values()),
        'class_switches': aggregator.class_switches if aggregator is not None else 0,
        'stable_class_switches': aggregator.stable_class_switches if aggregator is not None else 0,
        'raw_detection_scope': 'tracker-associated detections before temporal vote; not a separate detector-only run',
        'output_video': str(out_video_path) if config.save_video else None,
        'output_video_codec': video_codec,
        'wb_final_gains_bgr': [round(float(x), 4) for x in wb_ema_gains.tolist()] if wb_ema_gains is not None else None,
    }
    try:
        meta.update(detector_metadata(model))
    except Exception:
        pass
    (output_dir / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'meta': meta, 'confirmed_counts': final_counts, 'tracks': tracks_export}


def build_comparison_tables(run_results: list[dict[str, Any]]):
    """Build count-comparison and speed/stability DataFrames across multiple runs (e.g. 1280 vs 2048)."""
    import pandas as pd

    count_rows = []
    speed_rows = []
    for item in run_results:
        meta = item['meta']
        counts = meta['confirmed_counts']
        row = {
            'run_label': meta['run_label'],
            'video': meta['video'],
            'input_size': meta['config']['input_size'],
            'preprocess_mode': meta['config']['preprocess_mode'],
            'immature': counts.get('immature', 0),
            'mature': counts.get('mature', 0),
            'overripe': counts.get('overripe', 0),
            'TOTAL': meta['confirmed_total'],
            'raw_tracks': meta['unique_tracks_total'],
            'class_switches': meta['class_switches'],
            'stable_class_switches': meta.get('stable_class_switches'),
            'mean_boxes_per_frame': meta['mean_boxes_per_frame'],
        }
        count_rows.append(row)
        speed_rows.append({
            'run_label': meta['run_label'],
            'video': meta['video'],
            'input_size': meta['config']['input_size'],
            'preprocess_mode': meta['config']['preprocess_mode'],
            'frames_processed': meta['frames_processed'],
            'elapsed_sec': meta['elapsed_sec'],
            'effective_fps': meta['effective_fps'],
            'mean_infer_ms': meta['mean_infer_ms'],
            'output_video': meta['output_video'],
        })
    return pd.DataFrame(count_rows), pd.DataFrame(speed_rows)
