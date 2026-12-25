"""Central application controller orchestrating vision, automation, storage, and safety."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
from PySide6.QtCore import QObject, Signal

from automation.calibration.profile import CalibrationProfile
from automation.devices.base import DeviceInterface
from automation.devices.hardware_stubs import MqttESP32Controller, SerialESP32Controller
from automation.devices.simulated import SimulatedDeviceController
from automation.safety.estop import SafetyController
from automation.scheduler.actuation import ActuationScheduler
from desktop.workers.automation_worker import AutomationWorker
from desktop.workers.vision_worker import VisionWorker
from simulation.conveyor.engine import ConveyorSimulator
from storage.config_store import ConfigStore
from storage.database import LotusDatabase
from vision.inference.detector import LotusDetectorService, discover_models, load_benchmark_csv
from vision.tracking.temporal import FinalizedSeedEvent

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class AppController(QObject):
    """Connects all backend subsystems to the PySide6 UI via signals."""

    frame_ready = Signal(object, dict)
    vision_state_changed = Signal(str, str)
    telemetry_updated = Signal(dict)
    analytics_sample = Signal(float, float, dict, int, dict)
    sessions_updated = Signal(list, object)
    seed_events_updated = Signal(list, int)
    logs_updated = Signal(list)
    models_updated = Signal(list, list)
    active_model_changed = Signal(str, bool)
    device_feedback = Signal(bool, str)
    estop_changed = Signal(bool, str)
    mode_changed = Signal(str)

    def __init__(self, config_path: Path | None = None, db_path: Path | None = None, start_workers: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.root = REPO_ROOT
        self.config_store = ConfigStore(config_path or (self.root / 'configs' / 'lotus_studio.json'))
        self.config = self.config_store.load()

        resolved_db = db_path or (self.root / self.config.get('database_path', 'storage/lotus_studio.db'))
        self.db = LotusDatabase(resolved_db)

        self.calibration = CalibrationProfile.from_dict(self.config.get('calibration', {}))
        self.mode = str(self.config.get('default_mode', 'simulation'))
        self.simulator = ConveyorSimulator()
        self.simulator.set_params(
            belt_speed_cms=self.calibration.belt_speed_cms,
            camera_to_pusher_cm=self.calibration.camera_to_pusher_cm,
            encoder_pulses_per_cm=self.calibration.encoder_pulses_per_cm,
        )
        self.scheduler = ActuationScheduler()
        self.safety = SafetyController(float(self.config.get('safety', {}).get('heartbeat_timeout_ms', 2000.0)))
        self.device: DeviceInterface = SimulatedDeviceController(self.simulator)
        self.detector = LotusDetectorService()

        self.active_session_id: int | None = None
        self._session_start_mono: float = time.monotonic()
        self._last_infer_ms: float = 0.0
        self._last_counts: dict[str, int] = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}
        self._last_switches: int = 0
        self._last_telemetry_emit = 0.0
        self._last_db_telemetry = 0.0
        self._log_filter = ('ALL', 'ALL', '')

        self.vision_worker = VisionWorker(self.simulator, self.detector)
        self.vision_worker.frame_ready.connect(self._on_frame_ready)
        self.vision_worker.seed_finalized.connect(self._on_seed_finalized)
        self.vision_worker.status_changed.connect(self.vision_state_changed.emit)
        self.vision_worker.log_event.connect(self.log)

        self.automation_worker = AutomationWorker(self.simulator, self.scheduler, lambda: self.device)
        self.automation_worker.telemetry_updated.connect(self._on_telemetry)
        self.automation_worker.actuation_fired.connect(self._on_actuation_fired)
        self.automation_worker.log_event.connect(self.log)

        self._sync_worker_flags()
        if start_workers:
            self.automation_worker.start()

        self.log('INFO', 'SYSTEM', 'Khởi động Lotus AI Studio thành công.')

    def auto_load_default_model(self) -> None:
        """Silently load the configured or verified YOLO11n Parent checkpoint so the app works immediately."""
        if self.detector.is_loaded:
            return
        configured = str(self.config.get('active_model_path', '')).strip()
        if configured and Path(configured).is_file():
            self.load_model(configured, str(self.config.get('inference', {}).get('device', 'auto')))
            return
        models = discover_models(self.root)
        target = next((m for m in models if m.is_parent_selected), models[0] if models else None)
        if target is not None:
            self.load_model(target.path, str(self.config.get('inference', {}).get('device', 'auto')))

    def set_sim_use_real_ai(self, enabled: bool) -> None:
        self.vision_worker.use_real_model_on_sim = bool(enabled)
        self.log('INFO', 'VISION', f"Chế độ mô phỏng dùng {'model YOLO11n thật' if enabled else 'nhãn ground-truth'}.")

    def _sync_worker_flags(self) -> None:
        self.automation_worker.sorting_enabled = (self.mode in {'simulation', 'sorting'}) and not self.safety.estop_active

    def refresh_all(self) -> None:
        self.refresh_models()
        self.refresh_sessions()
        self.refresh_logs()
        self.mode_changed.emit(self.mode)
        self.auto_load_default_model()

    def log(self, level: str, category: str, message: str, details: dict[str, Any] | None = None) -> None:
        self.db.add_log(level, category, message, details)
        self.refresh_logs()

    def refresh_logs(self) -> None:
        lvl, cat, q = self._log_filter
        self.logs_updated.emit(self.db.list_logs(level=lvl, category=cat, search=q, limit=400))

    def set_log_filter(self, level: str, category: str, search: str) -> None:
        self._log_filter = (level, category, search)
        self.refresh_logs()

    def clear_logs(self) -> None:
        self.db.clear_logs()
        self.log('INFO', 'SYSTEM', 'Đã xóa nhật ký hệ thống.')

    def export_logs_csv(self, path: str, level: str, category: str) -> None:
        out = self.db.export_logs_csv(path, level=level, category=category)
        self.log('INFO', 'SYSTEM', f'Đã xuất nhật ký CSV: {out.name}')

    # ---------- Operating Mode & Safety ----------
    def set_mode(self, mode: str) -> None:
        if mode not in {'simulation', 'inspection', 'sorting'}:
            return
        self.mode = mode
        self._sync_worker_flags()
        self.mode_changed.emit(mode)
        self.log('INFO', 'SYSTEM', f'Chuyển chế độ vận hành sang: {mode.upper()}')

    def toggle_estop(self, active: bool) -> None:
        if active:
            self.safety.trigger_estop()
            self.device.set_estop(True)
            dropped = self.scheduler.clear()
            self.vision_worker.request_pause(True)
            self._sync_worker_flags()
            self.log('CRITICAL', 'SAFETY', f'KÍCH HOẠT E-STOP — Hủy {dropped} lệnh chờ gạt.')
            self.estop_changed.emit(True, 'E-STOP ĐANG KHÓA')
        else:
            self.safety.reset_estop()
            self.device.set_estop(False)
            self.vision_worker.request_pause(False)
            self._sync_worker_flags()
            self.log('WARN', 'SAFETY', 'Đã mở khóa E-STOP phần mềm. Kiểm tra phần cứng trước khi chạy lại.')
            self.estop_changed.emit(False, 'AN TOÀN')

    # ---------- Models & Params ----------
    def refresh_models(self) -> None:
        models = discover_models(self.root)
        bench = load_benchmark_csv(self.root)
        self.models_updated.emit(models, bench)

    def load_model(self, weights_path: str, device: str = 'auto') -> None:
        try:
            meta = self.detector.load(weights_path, device=device)
            label = f"{meta.get('weights_name', Path(weights_path).name)} ({meta.get('device', device)}, {meta.get('size_mb', 0):.1f} MB)"
            self.config['active_model_path'] = str(weights_path)
            self.config_store.save(self.config)
            self.active_model_changed.emit(f'Đang nạp: {label}', True)
            self.log('INFO', 'MODEL', f'Đã nạp mô hình {label}')
        except Exception as exc:
            self.active_model_changed.emit(f'Lỗi nạp mô hình: {exc}', False)
            self.log('ERROR', 'MODEL', f'Lỗi nạp mô hình {weights_path}: {exc}')

    def apply_model_params(self, inference_cfg: dict, temporal_cfg: dict) -> None:
        self.config['inference'] = dict(inference_cfg)
        self.config['temporal'] = dict(temporal_cfg)
        self.config_store.save(self.config)
        cam = self.config.get('camera', {})
        self.vision_worker.configure(
            mode=self.mode,
            source_type=cam.get('source_type', 'simulation'),
            camera_index=int(cam.get('camera_index', 0)),
            video_path=cam.get('video_path', ''),
            loop_video=bool(cam.get('loop_video', True)),
            inference_cfg=self.config['inference'],
            temporal_cfg=self.config['temporal'],
            calibration=self.calibration,
        )
        self.log('INFO', 'MODEL', 'Đã cập nhật tham số suy luận & Temporal Aggregation.')

    # ---------- Vision Control ----------
    def update_source_config(self, src_cfg: dict) -> None:
        self.config['camera'] = dict(src_cfg)
        self.config_store.save(self.config)

    def set_overlay_options(self, show_trails: bool, show_roi: bool) -> None:
        self.vision_worker.show_trails = bool(show_trails)
        self.vision_worker.show_roi = bool(show_roi)

    def start_inspection(self, source_cfg: dict | None = None) -> None:
        if self.safety.estop_active:
            self.log('WARN', 'SAFETY', 'Không thể khởi động khi E-STOP đang khóa.')
            return
        if source_cfg is not None:
            self.config['camera'] = dict(source_cfg)
            self.config_store.save(self.config)
        cam = self.config.get('camera', {})
        if self.active_session_id is None:
            self.create_session(f'Phiên {datetime.now():%d/%m %H:%M}', '', 'Tự động tạo khi bắt đầu chạy')

        src_type = str(cam.get('source_type', 'simulation'))
        if src_type == 'simulation':
            self.simulator.running = True

        vid_raw = str(cam.get('video_path', ''))
        vid_resolved = str((self.root / vid_raw).resolve()) if vid_raw and not Path(vid_raw).is_absolute() and (self.root / vid_raw).is_file() else vid_raw
        self.vision_worker.configure(
            mode=self.mode,
            source_type=src_type,
            camera_index=int(cam.get('camera_index', 0)),
            video_path=vid_resolved,
            loop_video=bool(cam.get('loop_video', True)),
            inference_cfg=self.config.get('inference', {}),
            temporal_cfg=self.config.get('temporal', {}),
            calibration=self.calibration,
        )
        if not self.vision_worker.isRunning():
            self.vision_worker.start()

    def pause_inspection(self, paused: bool) -> None:
        self.vision_worker.request_pause(paused)
        if self.config.get('camera', {}).get('source_type') == 'simulation':
            self.simulator.running = not paused and not self.safety.estop_active

    def stop_inspection(self) -> None:
        self.vision_worker.request_stop()
        if self.vision_worker.isRunning():
            self.vision_worker.wait(2500)
        if self.config.get('camera', {}).get('source_type') == 'simulation':
            self.simulator.running = False

    def reset_counts(self) -> None:
        self.vision_worker.reset_counts()
        self._last_counts = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}
        self._last_switches = 0
        self.log('INFO', 'VISION', 'Đã đặt lại bộ đếm hạt.')

    def save_snapshot(self, out_dir: Path | None = None) -> Path | None:
        frame = self.vision_worker.last_raw_frame
        if frame is None:
            self.log('WARN', 'VISION', 'Chưa có frame để chụp ảnh.')
            return None
        target_dir = out_dir or (self.root / 'outputs' / 'studio_snapshots')
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f'snapshot_{datetime.now():%Y%m%d_%H%M%S}.jpg'
        cv2.imwrite(str(path), frame)
        self.log('INFO', 'VISION', f'Đã lưu ảnh chụp tại: {path.name}')
        return path

    # ---------- Sessions ----------
    def create_session(self, name: str, operator: str = '', notes: str = '') -> dict:
        model_label = self.detector.meta.get('weights_name', 'Simulation' if not self.detector.is_loaded else 'Loaded')
        sess = self.db.create_session(name=name, mode=self.mode, model_name=model_label, operator=operator, notes=notes)
        self.active_session_id = int(sess['id'])
        self._session_start_mono = time.monotonic()
        self.vision_worker.reset_counts()
        self.log('INFO', 'SESSION', f"Mở phiên mới: {sess['code']} — {sess['name']}")
        self.refresh_sessions()
        return sess

    def refresh_sessions(self) -> None:
        self.sessions_updated.emit(self.db.list_sessions(), self.active_session_id)

    def load_session_events(self, session_id: int) -> None:
        self.seed_events_updated.emit(self.db.list_seed_events(session_id, limit=300), session_id)

    def close_session(self, session_id: int) -> None:
        dur = (time.monotonic() - self._session_start_mono) if session_id == self.active_session_id else None
        self.db.close_session(session_id, status='completed', duration_sec=dur)
        if self.active_session_id == session_id:
            self.active_session_id = None
        self.log('INFO', 'SESSION', f'Đã đóng phiên #{session_id}')
        self.refresh_sessions()

    def delete_session(self, session_id: int) -> None:
        self.db.delete_session(session_id)
        if self.active_session_id == session_id:
            self.active_session_id = None
        self.log('WARN', 'SESSION', f'Đã xóa phiên #{session_id}')
        self.refresh_sessions()

    def export_session_csv(self, session_id: int, path: str) -> None:
        out = self.db.export_session_csv(session_id, path)
        self.log('INFO', 'SESSION', f'Đã xuất CSV phiên #{session_id}: {out.name}')

    def export_session_json(self, session_id: int, path: str) -> None:
        out = self.db.export_session_json(session_id, path)
        self.log('INFO', 'SESSION', f'Đã xuất JSON phiên #{session_id}: {out.name}')

    # ---------- Devices & Simulation ----------
    def switch_device(self, backend: str, params: dict) -> None:
        self.device.disconnect()
        if backend == 'serial':
            self.device = SerialESP32Controller(port=params.get('port', '/dev/ttyUSB0'), baudrate=int(params.get('baudrate', 115200)))
        elif backend == 'mqtt':
            self.device = MqttESP32Controller(
                host=params.get('host', 'localhost'),
                port=int(params.get('mqtt_port', 1883)),
                topic_cmd=params.get('topic_cmd', 'lotus/sorter/cmd'),
                topic_telemetry=params.get('topic_telemetry', 'lotus/sorter/telemetry'),
            )
        else:
            self.device = SimulatedDeviceController(self.simulator)
        ok = self.device.connect()
        msg = self.device.read_status().message
        self.device_feedback.emit(ok, msg)
        self.log('INFO' if ok else 'WARN', 'DEVICE', f'Chuyển thiết bị ({backend}): {msg}')

    def disconnect_device(self) -> None:
        self.device.disconnect()
        msg = self.device.read_status().message
        self.device_feedback.emit(False, msg)
        self.log('WARN', 'DEVICE', msg)

    def ping_device(self) -> None:
        ok, msg = self.device.ping()
        self.device_feedback.emit(ok, msg)
        self.log('INFO' if ok else 'WARN', 'DEVICE', f'PING: {msg}')

    def test_actuate(self, tray: str) -> None:
        ok = self.device.actuate(tray=tray, track_id=None, sync_mode=self.calibration.sync_mode)
        self.log('INFO' if ok else 'WARN', 'AUTOMATION', f'Test cơ cấu gạt khay "{tray}": {"OK" if ok else "THẤT BẠI"}')

    def start_simulation(self) -> None:
        if self.safety.estop_active:
            self.log('WARN', 'SAFETY', 'E-STOP đang khóa, không thể chạy băng tải.')
            return
        self.simulator.running = True
        self.log('INFO', 'AUTOMATION', 'Bắt đầu chạy băng tải mô phỏng.')

    def stop_simulation(self) -> None:
        self.simulator.running = False
        self.log('INFO', 'AUTOMATION', 'Đã dừng băng tải mô phỏng.')

    def reset_simulation(self) -> None:
        self.simulator.reset()
        self.scheduler.reset_stats()
        self.log('INFO', 'AUTOMATION', 'Đã đặt lại mô phỏng băng tải và hàng đợi gạt.')

    def spawn_sim_seed(self) -> None:
        s = self.simulator.spawn_seed()
        self.log('INFO', 'AUTOMATION', f'Thả hạt mô phỏng #{s.seed_id} ({s.ground_truth}).')

    def update_sim_params(self, speed_cms: float, dist_cm: float, latency_ms: float, spawn_spm: float) -> None:
        self.calibration.belt_speed_cms = speed_cms
        self.calibration.camera_to_pusher_cm = dist_cm
        self.calibration.processing_latency_ms = latency_ms
        self.simulator.set_params(belt_speed_cms=speed_cms, camera_to_pusher_cm=dist_cm, spawn_rate_spm=spawn_spm)

    # ---------- Calibration & Settings ----------
    def save_calibration(self, profile: CalibrationProfile) -> None:
        self.calibration = profile
        self.config['calibration'] = profile.to_dict()
        self.config_store.save(self.config)
        self.db.save_calibration_profile(profile.name, profile.to_dict(), set_active=True)
        self.simulator.set_params(
            belt_speed_cms=profile.belt_speed_cms,
            camera_to_pusher_cm=profile.camera_to_pusher_cm,
            encoder_pulses_per_cm=profile.encoder_pulses_per_cm,
        )
        self.vision_worker.calibration = profile
        self.log('INFO', 'CALIBRATION', f'Đã lưu hồ sơ hiệu chỉnh "{profile.name}" (d={profile.camera_to_pusher_cm}cm, v={profile.belt_speed_cms}cm/s)')

    def save_settings(self, cfg: dict) -> None:
        self.config = cfg
        self.config_store.save(cfg)
        self.safety.heartbeat_timeout_ms = float(cfg.get('safety', {}).get('heartbeat_timeout_ms', 2000.0))
        self.log('INFO', 'SYSTEM', 'Đã lưu cấu hình configs/lotus_studio.json')

    # ---------- Worker Signal Handlers ----------
    def _on_frame_ready(self, frame_bgr, stats: dict) -> None:
        self._last_infer_ms = float(stats.get('infer_ms', 0.0))
        self._last_counts = dict(stats.get('counts', self._last_counts))
        self._last_switches = int(stats.get('class_switches', 0))
        self.frame_ready.emit(frame_bgr, stats)

    def _on_seed_finalized(self, ev: FinalizedSeedEvent, meta: dict) -> None:
        infer_ms = float(meta.get('infer_ms', 0.0))
        gt = meta.get('ground_truth')
        if self.active_session_id is not None:
            self.db.record_seed_event(
                session_id=self.active_session_id,
                track_id=ev.track_id,
                predicted_class=ev.predicted_class,
                final_decision=ev.final_decision,
                vote_share=ev.vote_share,
                mean_conf=ev.mean_conf,
                frames_seen=ev.frames_seen,
                ground_truth_class=gt,
                routed_tray=ev.final_decision if self.mode in {'simulation', 'sorting'} else None,
                latency_ms=infer_ms,
            )
            c = self.vision_worker.tracker.counts
            dur = time.monotonic() - self._session_start_mono
            self.db.update_session_counts(
                self.active_session_id,
                immature=c.get('immature', 0),
                mature=c.get('mature', 0),
                overripe=c.get('overripe', 0),
                recheck=c.get('recheck', 0),
                duration_sec=dur,
                id_switches=self.vision_worker.tracker.class_switches,
            )
            self.refresh_sessions()

        if self.mode in {'simulation', 'sorting'} and not self.safety.estop_active:
            status = self.device.read_status()
            item = self.scheduler.schedule(
                track_id=ev.track_id,
                tray=ev.final_decision,
                distance_cm=self.calibration.camera_to_pusher_cm,
                belt_speed_cms=self.calibration.belt_speed_cms,
                latency_ms=self.calibration.processing_latency_ms + infer_ms,
                current_encoder_cm=status.encoder_cm if status.connected else self.simulator.encoder_cm,
                sync_mode=self.calibration.sync_mode,
            )
            self.db.record_actuation_event(
                session_id=self.active_session_id,
                track_id=item.track_id,
                target_class=ev.predicted_class,
                tray=item.tray,
                sync_mode=item.sync_mode,
                delay_ms=item.delay_ms,
                target_encoder_cm=item.target_encoder_cm,
                status='scheduled',
            )

    def _on_actuation_fired(self, info: dict) -> None:
        self.db.record_actuation_event(
            session_id=self.active_session_id,
            track_id=info.get('track_id'),
            target_class=str(info.get('tray', '')),
            tray=str(info.get('tray', '')),
            sync_mode=str(info.get('sync_mode', 'encoder')),
            delay_ms=float(info.get('delay_ms', 0.0)),
            target_encoder_cm=float(info.get('target_encoder_cm', 0.0)),
            status='fired' if info.get('ok') else 'failed',
        )

    def _on_telemetry(self, snap: dict) -> None:
        self.telemetry_updated.emit(snap)
        now = time.monotonic()
        if now - self._last_telemetry_emit >= 0.6:
            self._last_telemetry_emit = now
            dur_min = max(1.0 / 60.0, (now - self._session_start_mono) / 60.0)
            tot = sum(self._last_counts.values())
            spm = tot / dur_min if self.active_session_id is not None else float(snap.get('spawn_rate_spm', 0.0) if snap.get('running') else 0.0)
            self.analytics_sample.emit(self._last_infer_ms, spm, self._last_counts, self._last_switches, snap)
            if now - self._last_db_telemetry >= 2.5 and self.active_session_id is not None:
                self._last_db_telemetry = now
                self.db.record_telemetry(
                    session_id=self.active_session_id,
                    throughput_spm=spm,
                    infer_ms=self._last_infer_ms,
                    e2e_latency_ms=self._last_infer_ms + self.calibration.processing_latency_ms,
                    fps=0.0,
                    belt_speed_cms=float(snap.get('belt_speed_cms', 0.0)),
                    encoder_cm=float(snap.get('encoder_cm', 0.0)),
                    counts=self._last_counts,
                )

    def shutdown(self) -> None:
        self.stop_inspection()
        self.automation_worker.request_stop()
        if self.automation_worker.isRunning():
            self.automation_worker.wait(2000)
        self.device.disconnect()
        self.db.close()
