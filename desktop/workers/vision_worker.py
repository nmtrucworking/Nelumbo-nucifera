"""Dedicated background QThread for frame capture, YOLO inference, tracking & counting.

Uses clean, high-contrast annotations and optionally runs the REAL loaded YOLO11n
model on both video/camera streams AND real-seed simulated conveyor frames.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from automation.calibration.profile import CalibrationProfile
from scripts.lotus_video import LOTUS_CLASS_NAMES, preprocess_frame_bgr
from simulation.conveyor.engine import ConveyorSimulator
from vision.capture.sources import FrameSource, OpenCVCameraSource, VideoFileSource
from vision.classification.labels import CLASS_COLORS_BGR
from vision.inference.detector import LotusDetectorService
from vision.tracking.temporal import FinalizedSeedEvent, TemporalTrackManager

SHORT_LABELS = {
    'immature': 'Tuoi',
    'mature': 'Gia',
    'overripe': 'Den',
    'recheck': 'Xem lai',
}


class VisionWorker(QThread):
    frame_ready = Signal(object, dict)
    seed_finalized = Signal(object, dict)
    status_changed = Signal(str, str)
    log_event = Signal(str, str, str)

    def __init__(
        self,
        simulator: ConveyorSimulator,
        detector: LotusDetectorService,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.simulator = simulator
        self.detector = detector
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._lock = threading.RLock()

        self.mode = 'inspection'
        self.source_type = 'video'
        self.camera_index = 0
        self.video_path = ''
        self.loop_video = True
        self.use_real_model_on_sim = True
        self.inference_cfg: dict[str, Any] = {
            'imgsz': 1280,
            'conf': 0.25,
            'iou': 0.70,
            'max_det': 1000,
            'preprocess_mode': 'lotus_letterbox',
            'color_balance': 'none',
            'tracker': 'bytetrack.yaml',
            'sample_fps': 12.0,
        }
        self.temporal_cfg: dict[str, Any] = {
            'count_mode': 'counting_line',
            'vote_strategy': 'confidence_sum',
            'min_track_frames': 3,
            'vote_window': 15,
            'min_vote_share': 0.65,
            'min_track_seconds': 0.2,
            'cross_direction': 'any',
            'route_uncertain_to_recheck': True,
        }
        self.calibration = CalibrationProfile()
        self.show_trails = False
        self.show_roi = False
        self.last_raw_frame: np.ndarray | None = None
        self.tracker = TemporalTrackManager()

    def configure(
        self,
        mode: str,
        source_type: str,
        camera_index: int,
        video_path: str,
        loop_video: bool,
        inference_cfg: dict[str, Any],
        temporal_cfg: dict[str, Any],
        calibration: CalibrationProfile,
    ) -> None:
        with self._lock:
            self.mode = mode
            self.source_type = source_type
            self.camera_index = int(camera_index)
            self.video_path = str(video_path)
            self.loop_video = bool(loop_video)
            self.inference_cfg = dict(inference_cfg)
            self.temporal_cfg = dict(temporal_cfg)
            self.calibration = calibration

    def reset_counts(self) -> None:
        with self._lock:
            self.tracker.reset()

    def request_pause(self, paused: bool) -> None:
        if paused:
            self._pause_event.set()
            self.status_changed.emit('paused', 'Đã tạm dừng')
        else:
            self._pause_event.clear()
            self.status_changed.emit('running', 'Đang chạy')

    def request_stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()

    def _build_tracker(self, fps: float, frame_w: int, frame_h: int) -> TemporalTrackManager:
        line_px = self.calibration.counting_line_pixels(frame_w, frame_h)
        tcfg = self.temporal_cfg
        return TemporalTrackManager(
            class_names=LOTUS_CLASS_NAMES,
            count_mode=str(tcfg.get('count_mode', 'counting_line')),
            min_track_frames=int(tcfg.get('min_track_frames', 3)),
            vote_strategy=str(tcfg.get('vote_strategy', 'confidence_sum')),
            counting_line=line_px,
            trail_len=20,
            vote_window=int(tcfg.get('vote_window', 15)),
            min_vote_share=float(tcfg.get('min_vote_share', 0.65)),
            min_track_seconds=float(tcfg.get('min_track_seconds', 0.2)),
            source_fps=max(fps, 1.0),
            cross_direction=str(tcfg.get('cross_direction', 'any')),
            route_uncertain_to_recheck=bool(tcfg.get('route_uncertain_to_recheck', True)),
        )

    def _draw_overlay(
        self,
        frame_bgr: np.ndarray,
        dets: list[dict[str, Any]],
        infer_ms: float,
        fps: float,
        source_label: str,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        if self.show_roi:
            rx1, ry1, rx2, ry2 = self.calibration.roi_pixels(w, h)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (77, 92, 15), 2, cv2.LINE_AA)

        if self.temporal_cfg.get('count_mode', 'counting_line') == 'counting_line':
            p1, p2 = self.calibration.counting_line_pixels(w, h)
            cv2.line(canvas, p1, p2, (6, 119, 217), 3, cv2.LINE_AA)
            cv2.circle(canvas, p1, 5, (6, 119, 217), -1)
            cv2.circle(canvas, p2, 5, (6, 119, 217), -1)

        for det in dets:
            x1, y1, x2, y2 = (int(round(v)) for v in det['xyxy'])
            tid = det.get('track_id')
            if tid is not None and tid in self.tracker.aggregator.tracks:
                dec, vote_share, finalized = self.tracker.get_track_decision(int(tid))
            else:
                dec = det.get('raw_class', 'immature')
                vote_share = float(det.get('conf', 0.0))
                finalized = False

            color = CLASS_COLORS_BGR.get(dec, (80, 80, 80))
            thickness = 2 if finalized else 1
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

            cls_lbl = SHORT_LABELS.get(dec, dec)
            id_txt = f'#{tid} ' if tid is not None else ''
            label = f'{id_txt}{cls_lbl} {int(round(vote_share * 100))}%'
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            ty = max(th + 6, y1 - 3)
            cv2.rectangle(canvas, (x1, ty - th - 5), (x1 + tw + 8, ty + 2), color, -1)
            cv2.putText(canvas, label, (x1 + 4, ty - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

            if self.show_trails and tid is not None and tid in self.tracker.aggregator.tracks:
                pts = list(self.tracker.aggregator.tracks[tid]['trail'])
                for i in range(1, len(pts)):
                    pp = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                    pc = (int(round(pts[i][0])), int(round(pts[i][1])))
                    cv2.line(canvas, pp, pc, color, 2, cv2.LINE_AA)

        return canvas

    def _infer_frame(self, frame_bgr: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        fw, fh = frame_bgr.shape[1], frame_bgr.shape[0]
        icfg = self.inference_cfg
        t0 = time.perf_counter()
        if not self.detector.is_loaded:
            return [], 0.0
        model_in, plan = preprocess_frame_bgr(
            frame_bgr,
            input_size=int(icfg.get('imgsz', 1280)),
            preprocess_mode=str(icfg.get('preprocess_mode', 'lotus_letterbox')),
            color_balance=str(icfg.get('color_balance', 'none')),
        )
        dets = self.detector.detect_or_track(
            model_in,
            plan,
            fw,
            fh,
            imgsz=int(icfg.get('imgsz', 1280)),
            conf=float(icfg.get('conf', 0.25)),
            iou=float(icfg.get('iou', 0.70)),
            max_det=int(icfg.get('max_det', 1000)),
            tracker=str(icfg.get('tracker', 'bytetrack.yaml')),
            use_track=True,
            preprocess_mode=str(icfg.get('preprocess_mode', 'lotus_letterbox')),
        )
        return dets, (time.perf_counter() - t0) * 1000.0

    def run(self) -> None:
        self._stop_event.clear()
        self._pause_event.clear()
        source: FrameSource | None = None
        frame_idx = 0
        fps_ema = 0.0
        target_interval = 1.0 / max(1.0, float(self.inference_cfg.get('sample_fps', 12.0)))

        try:
            with self._lock:
                src_type = self.source_type
                cam_idx = self.camera_index
                vid_path = self.video_path
                loop_vid = self.loop_video

            if src_type == 'camera':
                source = OpenCVCameraSource(cam_idx)
                source.open()
                src_fps = source.fps
                fw, fh = source.frame_size
                src_label = f'Camera #{cam_idx}'
                self.detector.reset_tracker()
            elif src_type == 'video':
                if not vid_path or not Path(vid_path).is_file():
                    raise FileNotFoundError(f'Chưa chọn tệp video hợp lệ: {vid_path}')
                source = VideoFileSource(vid_path, loop=loop_vid)
                source.open()
                src_fps = source.fps
                fw, fh = source.frame_size
                src_label = Path(vid_path).name
                self.detector.reset_tracker()
            else:
                src_fps = 15.0
                fw, fh = 960, 540
                src_label = 'Băng tải mô phỏng (hạt thật)'
                self.detector.reset_tracker()

            self.tracker = self._build_tracker(src_fps, fw, fh)
            self.status_changed.emit('running', f'Đang chạy · {src_label}')
            self.log_event.emit('INFO', 'VISION', f'Bắt đầu kiểm tra: {src_label}')

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.05)
                    continue

                t_loop0 = time.perf_counter()
                gt_map: dict[int, str] = {}

                if src_type == 'simulation':
                    frame_bgr, sim_dets = self.simulator.render_camera_frame(fw, fh)
                    for d in sim_dets:
                        if d.get('track_id') is not None and d.get('ground_truth'):
                            gt_map[int(d['track_id'])] = str(d['ground_truth'])
                    if self.use_real_model_on_sim and self.detector.is_loaded:
                        dets, infer_ms = self._infer_frame(frame_bgr)
                        ai_label = 'YOLO11n thật'
                    else:
                        dets = sim_dets
                        infer_ms = 0.0
                        ai_label = 'Nhãn ground-truth'
                else:
                    assert source is not None
                    ok, frame_bgr, meta = source.read()
                    if not ok or frame_bgr is None:
                        self.log_event.emit('INFO', 'VISION', 'Đã phát hết video.')
                        break
                    if meta.get('looped'):
                        self.detector.reset_tracker()
                    dets, infer_ms = self._infer_frame(frame_bgr)
                    ai_label = self.detector.meta.get('weights_name', 'Chưa nạp') if self.detector.is_loaded else 'Chưa nạp mô hình'

                self.last_raw_frame = frame_bgr
                with self._lock:
                    self.tracker.set_counting_line(
                        self.calibration.counting_line_pixels(frame_bgr.shape[1], frame_bgr.shape[0])
                    )
                    finalized_events: list[FinalizedSeedEvent] = self.tracker.update(frame_idx, dets)

                for ev in finalized_events:
                    self.seed_finalized.emit(
                        ev,
                        {
                            'ground_truth': gt_map.get(ev.track_id),
                            'infer_ms': infer_ms,
                            'source': src_label,
                        },
                    )

                elapsed_loop = time.perf_counter() - t_loop0
                inst_fps = 1.0 / max(elapsed_loop, 1e-4)
                fps_ema = inst_fps if fps_ema == 0.0 else (0.82 * fps_ema + 0.18 * inst_fps)

                annotated = self._draw_overlay(frame_bgr, dets, infer_ms, fps_ema, src_label)
                stats = {
                    'fps': round(min(fps_ema, 60.0), 1),
                    'infer_ms': round(infer_ms, 1),
                    'active_boxes': len(dets),
                    'counts': dict(self.tracker.counts),
                    'class_switches': self.tracker.class_switches,
                    'stable_class_switches': self.tracker.stable_class_switches,
                    'frame_idx': frame_idx,
                    'source_label': src_label,
                    'ai_label': ai_label,
                }
                self.frame_ready.emit(annotated, stats)
                frame_idx += 1

                sleep_for = target_interval - (time.perf_counter() - t_loop0)
                if sleep_for > 0.002:
                    time.sleep(min(sleep_for, 0.1))
        except Exception as exc:
            self.log_event.emit('ERROR', 'VISION', f'Lỗi: {exc}')
            self.status_changed.emit('error', str(exc))
        finally:
            if source is not None:
                source.close()
            self.status_changed.emit('stopped', 'Sẵn sàng')
            self.log_event.emit('INFO', 'VISION', 'Đã dừng kiểm tra.')
