"""Dedicated background QThread for frame capture, YOLO inference, tracking & counting.

Supports native macOS QtMultimedia cameras (including iPhone Continuity Camera),
OpenCV AVFoundation/USB cameras, RTSP/HTTP IP streams, video files, and real-seed
conveyor simulation.
"""
from __future__ import annotations

import sys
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
from vision.capture.sources import (
    FrameSource,
    OpenCVCameraSource,
    QtCameraFrameSource,
    VideoFileSource,
    parse_resolution,
)
from vision.classification.labels import CLASS_COLORS_BGR
from vision.inference.detector import LotusDetectorService
from vision.preprocessing.frame_stabilizer import FrameStabilizer, StabilizationConfig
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
        qt_camera_bridge: Any | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.simulator = simulator
        self.detector = detector
        self.qt_camera_bridge = qt_camera_bridge
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._lock = threading.RLock()

        self.mode = 'inspection'
        self.source_type = 'camera'
        self.camera_index = 0
        self.camera_cfg: dict[str, Any] = {
            'source_type': 'camera',
            'backend': 'auto',
            'device_id': '',
            'device_name': '',
            'camera_index': 0,
            'stream_url': '',
            'resolution': '1280x720',
            'fps': 30,
            'rotation': 0,
            'mirror': False,
            'warmup_timeout_sec': 8.0,
        }
        self.video_path = ''
        self.loop_video = True
        self.use_real_model_on_sim = True
        self.ai_enabled = True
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
        self.stabilization_cfg: dict[str, Any] = {}
        self.stabilizer = FrameStabilizer()
        self.show_trails = False
        self.show_roi = False
        self.use_roi_filter = False
        self.last_raw_frame: np.ndarray | None = None
        self.tracker = TemporalTrackManager()
        self._initial_counts: dict[str, int] = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}

    def set_roi_filter(self, enabled: bool) -> None:
        with self._lock:
            self.use_roi_filter = bool(enabled)
            self.calibration.use_roi_filter = bool(enabled)

    def set_stabilization_config(self, stab_cfg: dict[str, Any]) -> None:
        with self._lock:
            self.stabilization_cfg = dict(stab_cfg)
            cfg = StabilizationConfig.from_dict(self.stabilization_cfg)
            self.stabilizer.update_config(cfg)
            self.tracker.switch_hysteresis = cfg.switch_hysteresis
            self.tracker.box_ema_alpha = cfg.box_ema_alpha

    def set_wb_locked(self, locked: bool) -> tuple[float, float, float]:
        with self._lock:
            if locked:
                gains = self.stabilizer.lock_white_balance(self.last_raw_frame)
                self.stabilization_cfg['wb_locked'] = True
                return gains
            self.stabilizer.unlock_white_balance()
            self.stabilization_cfg['wb_locked'] = False
            return (1.0, 1.0, 1.0)

    def set_initial_counts(self, counts: dict[str, int] | None) -> None:
        with self._lock:
            base = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}
            if counts:
                for k in base:
                    base[k] = int(counts.get(k, 0))
            self._initial_counts = base
            self.tracker.counts = dict(base)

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
        camera_cfg: dict[str, Any] | None = None,
        stabilization_cfg: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self.mode = mode
            self.source_type = source_type
            self.camera_index = int(camera_index)
            self.video_path = str(video_path)
            self.loop_video = bool(loop_video)
            if camera_cfg is not None:
                self.camera_cfg = {**self.camera_cfg, **camera_cfg}
            self.camera_cfg['source_type'] = source_type
            self.camera_cfg['camera_index'] = int(camera_index)
            self.inference_cfg = dict(inference_cfg)
            self.temporal_cfg = dict(temporal_cfg)
            self.calibration = calibration
            self.use_roi_filter = bool(getattr(calibration, 'use_roi_filter', self.use_roi_filter))
            if stabilization_cfg is not None:
                self.stabilization_cfg = dict(stabilization_cfg)
                scfg = StabilizationConfig.from_dict(self.stabilization_cfg)
                self.stabilizer.update_config(scfg)
                self.tracker.switch_hysteresis = scfg.switch_hysteresis
                self.tracker.box_ema_alpha = scfg.box_ema_alpha
            self.tracker.aggregator.count_mode = str(self.temporal_cfg.get('count_mode', 'counting_line'))

    def set_camera_transform(self, rotation: int, mirror: bool) -> None:
        with self._lock:
            self.camera_cfg['rotation'] = int(rotation) % 360
            self.camera_cfg['mirror'] = bool(mirror)

    def set_quick_params(
        self,
        conf: float | None = None,
        count_mode: str | None = None,
        ai_enabled: bool | None = None,
    ) -> None:
        with self._lock:
            if conf is not None:
                self.inference_cfg['conf'] = float(conf)
            if count_mode is not None:
                self.temporal_cfg['count_mode'] = str(count_mode)
                self.tracker.aggregator.count_mode = str(count_mode)
            if ai_enabled is not None:
                self.ai_enabled = bool(ai_enabled)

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
        if self.qt_camera_bridge is not None:
            try:
                self.qt_camera_bridge.close_sync()
            except Exception:
                pass

    def _build_tracker(self, fps: float, frame_w: int, frame_h: int) -> TemporalTrackManager:
        line_px = self.calibration.counting_line_pixels(frame_w, frame_h)
        tcfg = self.temporal_cfg
        scfg = self.stabilizer.cfg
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
            switch_hysteresis=scfg.switch_hysteresis if scfg.enabled else 0.0,
            box_ema_alpha=scfg.box_ema_alpha if scfg.enabled else 1.0,
        )

    def _build_camera_source(self, cam_cfg: dict[str, Any]) -> tuple[FrameSource, str]:
        backend = str(cam_cfg.get('backend', 'auto') or 'auto').lower()
        device_id = str(cam_cfg.get('device_id', '') or '').strip()
        device_name = str(cam_cfg.get('device_name', '') or '').strip()
        cam_idx = int(cam_cfg.get('camera_index', self.camera_index))
        stream_url = str(cam_cfg.get('stream_url', '') or '').strip()
        req_w, req_h = parse_resolution(cam_cfg.get('resolution', '1280x720'))
        req_fps = float(cam_cfg.get('fps', 30) or 30)
        rotation = int(cam_cfg.get('rotation', 0) or 0) % 360
        mirror = bool(cam_cfg.get('mirror', False))
        warmup_sec = float(cam_cfg.get('warmup_timeout_sec', 8.0) or 8.0)

        if backend == 'url' or (device_id == '__url__' and stream_url):
            if not stream_url:
                raise RuntimeError('Chưa nhập đường dẫn camera mạng (RTSP / HTTP URL).')
            src = OpenCVCameraSource(
                camera_index=stream_url,
                width=req_w,
                height=req_h,
                fps=req_fps,
                rotation=rotation,
                mirror=mirror,
                warmup_timeout_sec=warmup_sec,
                label=f'Camera mạng',
                backend='any',
            )
            return src, 'Camera mạng'

        use_qt = (
            self.qt_camera_bridge is not None
            and getattr(self.qt_camera_bridge, 'is_available', False)
            and (backend == 'qt' or (backend == 'auto' and sys.platform == 'darwin'))
        )
        if use_qt:
            label = device_name or f'Camera #{cam_idx}'
            src = QtCameraFrameSource(
                bridge=self.qt_camera_bridge,
                device_id=device_id,
                device_name=device_name,
                camera_index=cam_idx,
                width=req_w,
                height=req_h,
                fps=req_fps,
                rotation=rotation,
                mirror=mirror,
                warmup_timeout_sec=warmup_sec,
            )
            return src, label

        label = device_name or f'Camera #{cam_idx}'
        src = OpenCVCameraSource(
            camera_index=cam_idx,
            width=req_w,
            height=req_h,
            fps=req_fps,
            rotation=rotation,
            mirror=mirror,
            warmup_timeout_sec=warmup_sec,
            label=label,
            backend=backend,
        )
        return src, label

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

        if self.show_roi or self.use_roi_filter:
            rx1, ry1, rx2, ry2 = self.calibration.roi_pixels(w, h)
            roi_color = (15, 118, 92) if self.use_roi_filter else (77, 92, 15)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), roi_color, 2, cv2.LINE_AA)
            tag = 'ROI (dang loc)' if self.use_roi_filter else 'ROI'
            cv2.putText(
                canvas,
                tag,
                (rx1 + 6, max(18, ry1 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                roi_color,
                1,
                cv2.LINE_AA,
            )

        if self.temporal_cfg.get('count_mode', 'counting_line') == 'counting_line':
            p1, p2 = self.calibration.counting_line_pixels(w, h)
            cv2.line(canvas, p1, p2, (6, 119, 217), 3, cv2.LINE_AA)
            cv2.circle(canvas, p1, 5, (6, 119, 217), -1)
            cv2.circle(canvas, p2, 5, (6, 119, 217), -1)

        for det in dets:
            tid = det.get('track_id')
            smooth_xyxy = self.tracker.get_smoothed_box(tid, det['xyxy'])
            x1, y1, x2, y2 = (int(round(v)) for v in smooth_xyxy)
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
            lock_mark = ' *' if finalized else ''
            label = f'{id_txt}{cls_lbl} {int(round(vote_share * 100))}%{lock_mark}'
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 6, y1 - 3)
            cv2.rectangle(canvas, (x1, ty - th - 5), (x1 + tw + 8, ty + 2), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            if self.show_trails and tid is not None and tid in self.tracker.aggregator.tracks:
                pts = list(self.tracker.aggregator.tracks[tid]['trail'])
                for i in range(1, len(pts)):
                    pp = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                    pc = (int(round(pts[i][0])), int(round(pts[i][1])))
                    cv2.line(canvas, pp, pc, color, 2, cv2.LINE_AA)

        return canvas

    def _infer_frame(self, frame_bgr: np.ndarray, apply_color_balance: bool = False) -> tuple[list[dict[str, Any]], float]:
        with self._lock:
            if not self.ai_enabled or not self.detector.is_loaded:
                return [], 0.0
            icfg = dict(self.inference_cfg)
        fw, fh = frame_bgr.shape[1], frame_bgr.shape[0]
        t0 = time.perf_counter()
        cb_mode = str(icfg.get('color_balance', 'none')) if apply_color_balance else 'none'
        model_in, plan = preprocess_frame_bgr(
            frame_bgr,
            input_size=int(icfg.get('imgsz', 1280)),
            preprocess_mode=str(icfg.get('preprocess_mode', 'lotus_letterbox')),
            color_balance=cb_mode,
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
        had_error = False

        try:
            with self._lock:
                src_type = self.source_type
                cam_cfg = dict(self.camera_cfg)
                vid_path = self.video_path
                loop_vid = self.loop_video

            if src_type == 'camera':
                source, pending_label = self._build_camera_source(cam_cfg)
                self.status_changed.emit('connecting', f'Đang kết nối {pending_label}…')
                self.log_event.emit('INFO', 'VISION', f'Đang mở nguồn camera: {pending_label}')
                source.open()
                src_fps = source.fps
                fw, fh = source.frame_size
                src_label = source.source_label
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

            self.stabilizer.reset()
            self.tracker = self._build_tracker(src_fps, fw, fh)
            with self._lock:
                self.tracker.counts = dict(self._initial_counts)
            self.status_changed.emit('running', f'Đang chạy · {src_label}')
            self.log_event.emit('INFO', 'VISION', f'Bắt đầu kiểm tra: {src_label}')

            consecutive_drops = 0
            last_dets: list[dict[str, Any]] = []

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.05)
                    continue

                with self._lock:
                    sample_fps = max(1.0, float(self.inference_cfg.get('sample_fps', 12.0)))
                    ai_on = bool(self.ai_enabled)
                    rot = int(self.camera_cfg.get('rotation', 0)) % 360
                    mir = bool(self.camera_cfg.get('mirror', False))
                    cb_mode = str(self.inference_cfg.get('color_balance', 'none'))
                target_interval = 1.0 / (sample_fps if ai_on else 30.0)

                if source is not None and source.is_live_stream:
                    if hasattr(source, 'rotation'):
                        source.rotation = rot  # type: ignore[attr-defined]
                    if hasattr(source, 'mirror'):
                        source.mirror = mir  # type: ignore[attr-defined]

                t_loop0 = time.perf_counter()
                gt_map: dict[int, str] = {}
                blur_skipped = False

                if src_type == 'simulation':
                    frame_bgr, sim_dets = self.simulator.render_camera_frame(fw, fh)
                    self.last_raw_frame = frame_bgr
                    roi_px = self.calibration.roi_pixels(frame_bgr.shape[1], frame_bgr.shape[0]) if self.use_roi_filter else None
                    stab_bgr, quality, _ = self.stabilizer.process_frame(frame_bgr, color_balance=cb_mode, roi_pixels=roi_px)
                    for d in sim_dets:
                        if d.get('track_id') is not None and d.get('ground_truth'):
                            gt_map[int(d['track_id'])] = str(d['ground_truth'])
                    if not ai_on:
                        dets, infer_ms = [], 0.0
                        ai_label = 'Chỉ xem hình (AI tắt)'
                    elif self.use_real_model_on_sim and self.detector.is_loaded:
                        dets, infer_ms = self._infer_frame(stab_bgr, apply_color_balance=False)
                        ai_label = 'YOLO11n thật'
                    else:
                        dets = sim_dets
                        infer_ms = 0.0
                        ai_label = 'Nhãn ground-truth'
                else:
                    assert source is not None
                    ok, frame_bgr, meta = source.read()
                    if self._stop_event.is_set():
                        break
                    if meta.get('error'):
                        raise RuntimeError(str(meta['error']))
                    if not ok or frame_bgr is None:
                        if source.is_live_stream:
                            consecutive_drops += 1
                            if consecutive_drops == 2:
                                self.status_changed.emit('connecting', f'Đang chờ tín hiệu từ {src_label}…')
                                if self.qt_camera_bridge is not None:
                                    self.qt_camera_bridge.request_soft_restart()
                            if consecutive_drops >= 10:
                                raise RuntimeError(
                                    f'Mất tín hiệu từ {src_label}. '
                                    'Kiểm tra lại kết nối iPhone / cáp USB hoặc nhấn "Bắt đầu" để kết nối lại.'
                                )
                            time.sleep(0.15)
                            continue
                        self.log_event.emit('INFO', 'VISION', 'Đã phát hết video.')
                        break
                    if consecutive_drops >= 2:
                        self.status_changed.emit('running', f'Đang chạy · {src_label}')
                    consecutive_drops = 0
                    if meta.get('looped'):
                        self.detector.reset_tracker()

                    self.last_raw_frame = frame_bgr
                    fh_cur, fw_cur = frame_bgr.shape[:2]
                    roi_px = self.calibration.roi_pixels(fw_cur, fh_cur) if self.use_roi_filter else None
                    stab_bgr, quality, _ = self.stabilizer.process_frame(frame_bgr, color_balance=cb_mode, roi_pixels=roi_px)

                    if (
                        ai_on
                        and self.stabilizer.cfg.enabled
                        and self.stabilizer.cfg.skip_blurry_frames
                        and quality.is_blurry
                    ):
                        # Skip noisy blurry frame from classification/voting while keeping smooth display
                        self.stabilizer.note_blur_skip()
                        blur_skipped = True
                        dets, infer_ms = last_dets, 0.0
                        ai_label = 'Bỏ qua frame mờ'
                    else:
                        dets, infer_ms = self._infer_frame(stab_bgr, apply_color_balance=False)
                        if not ai_on:
                            ai_label = 'Chỉ xem camera (AI tắt)'
                        else:
                            ai_label = (
                                self.detector.meta.get('weights_name', 'Chưa nạp')
                                if self.detector.is_loaded
                                else 'Chưa nạp mô hình'
                            )

                finalized_events: list[FinalizedSeedEvent] = []
                if not blur_skipped:
                    with self._lock:
                        fh_cur, fw_cur = stab_bgr.shape[:2]
                        if self.use_roi_filter and dets:
                            filtered: list[dict[str, Any]] = []
                            for d in dets:
                                x1, y1, x2, y2 = d['xyxy']
                                cx = 0.5 * (float(x1) + float(x2))
                                cy = 0.5 * (float(y1) + float(y2))
                                if self.calibration.point_in_roi(cx, cy, fw_cur, fh_cur):
                                    filtered.append(d)
                            dets = filtered
                        if src_type != 'simulation' or (self.use_real_model_on_sim and self.detector.is_loaded):
                            dets = self.stabilizer.filter_and_weight_detections(
                                dets, fw_cur, fh_cur, quality, frame_bgr=stab_bgr
                            )
                        self.tracker.set_counting_line(
                            self.calibration.counting_line_pixels(fw_cur, fh_cur)
                        )
                        finalized_events = self.tracker.update(frame_idx, dets)
                    last_dets = dets

                for ev in finalized_events:
                    self.seed_finalized.emit(
                        ev,
                        {
                            'ground_truth': gt_map.get(ev.track_id),
                            'infer_ms': infer_ms,
                            'source': src_label,
                        },
                    )

                live_counts = {'immature': 0, 'mature': 0, 'overripe': 0}
                for d in dets:
                    tid = d.get('track_id')
                    if tid is not None and tid in self.tracker.aggregator.tracks:
                        cls_key, _, _ = self.tracker.get_track_decision(int(tid))
                    else:
                        cls_key = str(d.get('raw_class', ''))
                    if cls_key in live_counts:
                        live_counts[cls_key] += 1

                elapsed_loop = time.perf_counter() - t_loop0
                inst_fps = 1.0 / max(elapsed_loop, 1e-4)
                fps_ema = inst_fps if fps_ema == 0.0 else (0.82 * fps_ema + 0.18 * inst_fps)

                annotated = self._draw_overlay(stab_bgr, dets, infer_ms, fps_ema, src_label)
                stats = {
                    'fps': round(min(fps_ema, 60.0), 1),
                    'infer_ms': round(infer_ms, 1),
                    'active_boxes': len(dets),
                    'live_counts': live_counts,
                    'counts': dict(self.tracker.counts),
                    'class_switches': self.tracker.class_switches,
                    'stable_class_switches': self.tracker.stable_class_switches,
                    'frame_idx': frame_idx,
                    'source_label': src_label,
                    'ai_label': ai_label,
                    'frame_resolution': f'{stab_bgr.shape[1]}×{stab_bgr.shape[0]}',
                    'frame_quality': {
                        'sharpness': quality.sharpness,
                        'brightness': quality.brightness,
                        'status_code': quality.status_code,
                        'status_label': quality.status_label,
                        'wb_locked': quality.wb_locked,
                        'wb_gains': quality.wb_gains,
                        'blur_skipped': blur_skipped,
                        'skipped_blur_frames': self.stabilizer.skipped_blur_frames,
                        'rejected_geometry_boxes': self.stabilizer.rejected_geometry_boxes,
                    },
                }
                self.frame_ready.emit(annotated, stats)
                frame_idx += 1

                sleep_for = target_interval - (time.perf_counter() - t_loop0)
                if sleep_for > 0.002:
                    time.sleep(min(sleep_for, 0.1))
        except Exception as exc:
            had_error = True
            self.log_event.emit('ERROR', 'VISION', f'Lỗi: {exc}')
            self.status_changed.emit('error', str(exc))
        finally:
            if source is not None:
                source.close()
            if not had_error:
                self.status_changed.emit('stopped', 'Sẵn sàng')
            self.log_event.emit('INFO', 'VISION', 'Đã dừng kiểm tra.')
