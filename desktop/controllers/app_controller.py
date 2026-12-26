"""Central application controller orchestrating vision, automation, storage, and safety."""
from __future__ import annotations

import copy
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
from desktop.workers.qt_camera import QtCameraBridge, open_macos_camera_privacy_settings
from desktop.workers.vision_worker import VisionWorker
from simulation.conveyor.engine import ConveyorSimulator
from storage.config_store import ConfigStore, _deep_merge
from storage.database import LotusDatabase
from vision.capture.sources import CameraDeviceInfo, discover_cameras
from vision.inference.detector import LotusDetectorService, discover_models, load_benchmark_csv
from vision.tracking.temporal import FinalizedSeedEvent

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class AppController(QObject):
    """Connects all backend subsystems to the PySide6 UI via signals."""

    frame_ready = Signal(object, dict)
    vision_state_changed = Signal(str, str)
    telemetry_updated = Signal(dict)
    analytics_sample = Signal(float, float, dict, int, dict, float)
    sessions_updated = Signal(list, object)
    session_completed = Signal(dict)
    seed_events_updated = Signal(list, int)
    logs_updated = Signal(list)
    models_updated = Signal(list, list)
    active_model_changed = Signal(str, bool)
    device_feedback = Signal(bool, str)
    estop_changed = Signal(bool, str)
    mode_changed = Signal(str)
    cameras_updated = Signal(list)           # list[CameraDeviceInfo]
    camera_permission_changed = Signal(str)  # 'granted' | 'denied' | 'undetermined' | 'unsupported'
    config_updated = Signal(dict)
    flow_notice_changed = Signal(str, str, str)  # (level, message, action_key)
    counts_synced = Signal(dict)                 # {'immature':..., 'mature':..., 'overripe':..., 'recheck':...}
    quality_alarm_changed = Signal(str, str)     # ('none'|'warn', message)
    calibration_profiles_updated = Signal(list, object)  # (profiles, active_profile)

    def __init__(
        self,
        config_path: Path | None = None,
        db_path: Path | None = None,
        start_workers: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.root = REPO_ROOT
        self.config_store = ConfigStore(config_path or (self.root / 'configs' / 'lotus_studio.json'))
        self.config = self.config_store.load()

        resolved_db = db_path or (self.root / self.config.get('database_path', 'storage/lotus_studio.db'))
        self.db = LotusDatabase(resolved_db)
        self.db.mark_stale_active_sessions(status='interrupted')

        self.calibration = CalibrationProfile.from_dict(self.config.get('calibration', {}))
        self.mode = str(self.config.get('default_mode', 'inspection'))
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
        self._session_base_duration_sec: float = 0.0
        self._last_infer_ms: float = 0.0
        self._last_fps: float = 0.0
        self._high_latency_streak: int = 0
        self._last_latency_warn_mono: float = 0.0
        self._last_quality_log_mono: float = 0.0
        self._auto_paused_on_loss: bool = False
        self._fault_started_mono: float | None = None
        self._last_recovery_sec: float | None = None
        self._last_counts: dict[str, int] = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}
        self._last_switches: int = 0
        self._last_stable_switches: int = 0
        self._last_telemetry_emit = 0.0
        self._last_db_telemetry = 0.0
        self._log_filter = ('ALL', 'ALL', '')
        self.discovered_cameras: list[CameraDeviceInfo] = []

        self.qt_camera_bridge = QtCameraBridge(parent=self)
        self.qt_camera_bridge.devices_changed.connect(self._on_cameras_changed)
        self.qt_camera_bridge.permission_changed.connect(self.camera_permission_changed.emit)

        self.vision_worker = VisionWorker(
            self.simulator,
            self.detector,
            qt_camera_bridge=self.qt_camera_bridge,
        )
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
        if configured:
            candidate = Path(configured)
            if not candidate.is_absolute():
                candidate = self.root / candidate
            if candidate.is_file():
                self.load_model(str(candidate), str(self.config.get('inference', {}).get('device', 'auto')))
                return
        models = discover_models(self.root)
        target = next((m for m in models if m.is_parent_selected), models[0] if models else None)
        if target is not None:
            self.load_model(target.path, str(self.config.get('inference', {}).get('device', 'auto')))

    def set_sim_use_real_ai(self, enabled: bool) -> None:
        self.vision_worker.use_real_model_on_sim = bool(enabled)
        self.log('INFO', 'VISION', f"Chế độ mô phỏng dùng {'model YOLO11n thật' if enabled else 'nhãn ground-truth'}.")

    def _is_hardware_device(self) -> bool:
        return not isinstance(self.device, SimulatedDeviceController)

    def _sync_worker_flags(self) -> None:
        if self.safety.estop_active:
            self.automation_worker.sorting_enabled = False
        elif self.mode == 'simulation':
            self.automation_worker.sorting_enabled = isinstance(self.device, SimulatedDeviceController) and self.device.is_connected()
        elif self.mode == 'sorting':
            # Safety interlock: never fire sorting actuation commands unless real ESP32 hardware is connected
            self.automation_worker.sorting_enabled = self._is_hardware_device() and self.device.is_connected()
        else:
            self.automation_worker.sorting_enabled = False

    def refresh_all(self) -> None:
        self.refresh_cameras(silent=True)
        self.camera_permission_changed.emit(self.check_camera_permission())
        self.refresh_models()
        self.refresh_sessions()
        self.refresh_calibration_profiles()
        self.refresh_logs()
        self.mode_changed.emit(self.mode)
        self.config_updated.emit(copy.deepcopy(self.config))
        self._evaluate_flow_notice()
        self.auto_load_default_model()

    def _evaluate_quality_alarm(self) -> None:
        safe = self.config.get('safety', {})
        min_sample = max(1, int(safe.get('min_lot_sample_for_alarm', 10) or 10))
        max_ovr = float(safe.get('max_overripe_warn_pct', 15.0) or 15.0)
        max_rec = float(safe.get('max_recheck_warn_pct', 10.0) or 10.0)
        c = self._last_counts
        tot = int(c.get('immature', 0)) + int(c.get('mature', 0)) + int(c.get('overripe', 0)) + int(c.get('recheck', 0))
        if tot < min_sample:
            self.quality_alarm_changed.emit('none', '')
            return
        ovr_pct = 100.0 * int(c.get('overripe', 0)) / tot
        rec_pct = 100.0 * int(c.get('recheck', 0)) / tot
        alerts: list[str] = []
        if ovr_pct > max_ovr:
            alerts.append(f'Hạt đen {ovr_pct:.1f}% (> {max_ovr:.0f}%)')
        if rec_pct > max_rec:
            alerts.append(f'Cần xem lại {rec_pct:.1f}% (> {max_rec:.0f}%)')
        if alerts:
            msg = '⚠ Cảnh báo chất lượng lô: ' + ' · '.join(alerts)
            self.quality_alarm_changed.emit('warn', msg)
            now = time.monotonic()
            if now - self._last_quality_log_mono >= 30.0:
                self._last_quality_log_mono = now
                self.log('WARN', 'SESSION', msg)
        else:
            self.quality_alarm_changed.emit('none', '')

    def _evaluate_flow_notice(self) -> None:
        if self.safety.estop_active:
            self.flow_notice_changed.emit(
                'error',
                'Dừng khẩn cấp (E-STOP) đang kích hoạt — đã dừng nhận diện và khóa cơ cấu gạt. Kiểm tra an toàn trước khi mở khóa.',
                'estop',
            )
            return
        if self.mode == 'sorting':
            if not self._is_hardware_device():
                self.flow_notice_changed.emit(
                    'warn',
                    'Chế độ "Phân loại tự động (phần cứng)" đang khóa lệnh gạt vì chưa kết nối ESP32 thật. Mở "Thiết bị kết nối" để chọn Serial/MQTT, hoặc đổi về "Chỉ kiểm tra".',
                    'devices',
                )
                return
            if not self.device.is_connected():
                self.flow_notice_changed.emit(
                    'warn',
                    'Chế độ "Phân loại tự động (phần cứng)" đang mất kết nối ESP32 (đã khóa lệnh gạt). Kiểm tra cổng Serial/MQTT tại "Thiết bị kết nối".',
                    'devices',
                )
                return
        elif self.mode == 'simulation':
            src_type = str(self.config.get('camera', {}).get('source_type', 'camera'))
            if src_type != 'simulation':
                self.flow_notice_changed.emit(
                    'info',
                    'Đang ở chế độ "Mô phỏng phân loại" — bạn có thể chuyển nguồn sang "Mô phỏng" để chạy thử đồng bộ băng tải & tay gạt ảo.',
                    'use_sim_source',
                )
                return
        self.flow_notice_changed.emit('none', '', '')

    # ---------- Camera Discovery & macOS Continuity Camera ----------
    def refresh_cameras(self, silent: bool = False) -> list[CameraDeviceInfo]:
        devices = self.qt_camera_bridge.list_devices() if self.qt_camera_bridge.is_available else discover_cameras()
        self._on_cameras_changed(devices, silent=silent)
        return devices

    def _on_cameras_changed(self, devices: list[CameraDeviceInfo], silent: bool = False) -> None:
        prev_ids = {d.device_id for d in self.discovered_cameras}
        self.discovered_cameras = list(devices)
        cam_cfg = dict(self.config.get('camera', {}))
        changed = False

        if devices and cam_cfg.get('backend') != 'url' and cam_cfg.get('device_id') != '__url__':
            saved_id = str(cam_cfg.get('device_id', '') or '').strip()
            saved_name = str(cam_cfg.get('device_name', '') or '').strip()
            saved_idx = int(cam_cfg.get('camera_index', 0) or 0)
            prefer_phone = bool(cam_cfg.get('prefer_continuity_camera', True))

            # Check if a Continuity Camera iPhone just reconnected!
            new_phone = next((d for d in devices if d.is_continuity_phone and d.device_id not in prev_ids), None)
            match = None
            if new_phone is not None and prefer_phone:
                match = new_phone
            elif saved_id:
                match = next((d for d in devices if d.device_id == saved_id), None)
            if match is None and saved_name:
                match = next((d for d in devices if d.name == saved_name), None)
            if match is None and 0 <= saved_idx < len(devices) and not saved_id:
                match = devices[saved_idx]
            if match is None:
                if prefer_phone:
                    match = next((d for d in devices if d.is_continuity_phone), None)
                if match is None:
                    match = next((d for d in devices if d.is_default), devices[0])

            if match is not None:
                if (
                    cam_cfg.get('device_id') != match.device_id
                    or cam_cfg.get('device_name') != match.name
                    or int(cam_cfg.get('camera_index', -1)) != match.index
                ):
                    cam_cfg['device_id'] = match.device_id
                    cam_cfg['device_name'] = match.name
                    cam_cfg['camera_index'] = match.index
                    self.config['camera'] = cam_cfg
                    self.config_store.save(self.config)
                    changed = True

            if new_phone is not None and prev_ids:
                self.log('INFO', 'VISION', f'Đã phát hiện lại camera điện thoại: {new_phone.name} (Continuity Camera).')
                if not self.vision_worker.isRunning() and not self.safety.estop_active:
                    self.flow_notice_changed.emit(
                        'info',
                        f'Đã phát hiện lại {new_phone.name} (iPhone · Continuity Camera). Nhấn "Bắt đầu" để kết nối lại ngay.',
                        'reconnect_camera',
                    )

        self.cameras_updated.emit(self.discovered_cameras)
        if changed:
            self.config_updated.emit(copy.deepcopy(self.config))
        if not silent:
            names = ', '.join(d.name for d in devices) if devices else 'không tìm thấy camera nào'
            self.log('INFO', 'VISION', f'Quét camera hoàn tất ({len(devices)} thiết bị): {names}')

    def check_camera_permission(self) -> str:
        return self.qt_camera_bridge.check_permission()

    def request_camera_permission(self) -> None:
        def _cb(status: str) -> None:
            self.camera_permission_changed.emit(status)
            if status == 'granted':
                self.log('INFO', 'VISION', 'Quyền truy cập Camera đã được cấp trên macOS.')
                self.refresh_cameras(silent=True)
            elif status == 'denied':
                self.log(
                    'WARN',
                    'VISION',
                    'macOS đang từ chối quyền Camera. Hãy mở Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Camera.',
                )
        self.qt_camera_bridge.request_permission(_cb)

    def open_camera_privacy_settings(self) -> bool:
        ok = open_macos_camera_privacy_settings()
        if ok:
            self.log('INFO', 'SYSTEM', 'Đã mở Cài đặt quyền riêng tư Camera trên macOS.')
        return ok

    # ---------- Logging ----------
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
        self.vision_worker.mode = mode
        if mode == 'simulation' and not isinstance(self.device, SimulatedDeviceController) and not self.device.is_connected():
            self.device = SimulatedDeviceController(self.simulator)
            self.device.connect()
        self._sync_worker_flags()
        self.mode_changed.emit(mode)
        self._evaluate_flow_notice()
        self.log('INFO', 'SYSTEM', f'Chuyển chế độ vận hành sang: {mode.upper()}')

    def toggle_estop(self, active: bool) -> None:
        if active:
            if self._fault_started_mono is None:
                self._fault_started_mono = time.monotonic()
            self.safety.trigger_estop()
            self.device.set_estop(True)
            dropped = self.scheduler.clear()
            self.stop_inspection()
            self.simulator.running = False
            self._sync_worker_flags()
            self.log('CRITICAL', 'SAFETY', f'KÍCH HOẠT E-STOP — Hủy {dropped} lệnh chờ gạt.')
            self.estop_changed.emit(True, 'E-STOP ĐANG KHÓA')
            self._evaluate_flow_notice()
        else:
            if self._fault_started_mono is not None:
                self._last_recovery_sec = round(time.monotonic() - self._fault_started_mono, 2)
                self._fault_started_mono = None
            self.safety.reset_estop()
            self.device.set_estop(False)
            self._sync_worker_flags()
            self.log('WARN', 'SAFETY', 'Đã mở khóa E-STOP phần mềm. Kiểm tra phần cứng trước khi nhấn Bắt đầu.')
            self.estop_changed.emit(False, 'AN TOÀN — Sẵn sàng')
            self._evaluate_flow_notice()

    # ---------- Models & Params ----------
    def refresh_models(self) -> None:
        models = discover_models(self.root)
        bench = load_benchmark_csv(self.root)
        self.models_updated.emit(models, bench)

    def load_model(self, weights_path: str, device: str = 'auto') -> None:
        try:
            meta = self.detector.load(weights_path, device=device)
            label = f"{meta.get('weights_name', Path(weights_path).name)} ({meta.get('device', device)}, {meta.get('size_mb', 0):.1f} MB)"
            stored_path = str(weights_path)
            try:
                stored_path = Path(weights_path).resolve().relative_to(self.root.resolve()).as_posix()
            except ValueError:
                pass
            self.config['active_model_path'] = stored_path
            self.config_store.save(self.config)
            self.config_updated.emit(copy.deepcopy(self.config))
            self.active_model_changed.emit(f'Đang nạp: {label}', True)
            self.log('INFO', 'MODEL', f'Đã nạp mô hình {label}')
        except Exception as exc:
            self.active_model_changed.emit(f'Lỗi nạp mô hình: {exc}', False)
            self.log('ERROR', 'MODEL', f'Lỗi nạp mô hình {weights_path}: {exc}')

    def apply_model_params(
        self,
        inference_cfg: dict,
        temporal_cfg: dict,
        stabilization_cfg: dict | None = None,
    ) -> None:
        self.config['inference'] = _deep_merge(self.config.get('inference', {}), dict(inference_cfg))
        self.config['temporal'] = _deep_merge(self.config.get('temporal', {}), dict(temporal_cfg))
        if stabilization_cfg is not None:
            self.config['stabilization'] = _deep_merge(self.config.get('stabilization', {}), dict(stabilization_cfg))
        self.config_store.save(self.config)
        self._push_worker_config()
        self.config_updated.emit(copy.deepcopy(self.config))
        self.log('INFO', 'MODEL', 'Đã cập nhật tham số suy luận, Temporal & Ổn định khung hình.')

    def toggle_wb_lock(self, locked: bool) -> None:
        gains = self.vision_worker.set_wb_locked(bool(locked))
        self.config.setdefault('stabilization', {})['wb_locked'] = bool(locked)
        self.config_store.save(self.config)
        self.config_updated.emit(copy.deepcopy(self.config))
        if locked:
            self.log('INFO', 'VISION', f'Đã khóa cân bằng trắng (WB gains BGR={gains}).')
        else:
            self.log('INFO', 'VISION', 'Đã mở khóa cân bằng trắng tự động.')

    def update_quick_vision_params(
        self,
        conf: float | None = None,
        count_mode: str | None = None,
        ai_enabled: bool | None = None,
    ) -> None:
        changed = False
        if conf is not None:
            self.config.setdefault('inference', {})['conf'] = round(float(conf), 2)
            changed = True
        if count_mode is not None and count_mode in {'counting_line', 'unique_track'}:
            self.config.setdefault('temporal', {})['count_mode'] = count_mode
            changed = True
        self.vision_worker.set_quick_params(conf=conf, count_mode=count_mode, ai_enabled=ai_enabled)
        if changed:
            self.config_store.save(self.config)
            self.config_updated.emit(copy.deepcopy(self.config))

    def _resolve_video_path(self, vid_raw: str) -> str:
        if vid_raw and not Path(vid_raw).is_absolute() and (self.root / vid_raw).is_file():
            return str((self.root / vid_raw).resolve())
        return vid_raw

    def _push_worker_config(self) -> None:
        cam = dict(self.config.get('camera', {}))
        self.vision_worker.configure(
            mode=self.mode,
            source_type=str(cam.get('source_type', 'camera')),
            camera_index=int(cam.get('camera_index', 0)),
            video_path=self._resolve_video_path(str(cam.get('video_path', ''))),
            loop_video=bool(cam.get('loop_video', True)),
            inference_cfg=self.config.get('inference', {}),
            temporal_cfg=self.config.get('temporal', {}),
            calibration=self.calibration,
            camera_cfg=cam,
            stabilization_cfg=self.config.get('stabilization', {}),
        )

    # ---------- Vision Control ----------
    @staticmethod
    def _stream_identity(cam_cfg: dict[str, Any]) -> tuple:
        return (
            str(cam_cfg.get('source_type', 'camera')),
            str(cam_cfg.get('backend', 'auto')),
            str(cam_cfg.get('device_id', '')),
            int(cam_cfg.get('camera_index', 0) or 0),
            str(cam_cfg.get('stream_url', '')),
            str(cam_cfg.get('video_path', '')),
            str(cam_cfg.get('resolution', '1280x720')),
            int(cam_cfg.get('fps', 30) or 30),
        )

    def update_source_config(self, src_cfg: dict) -> None:
        old_id = self._stream_identity(self.config.get('camera', {}))
        merged_cam = _deep_merge(self.config.get('camera', {}), dict(src_cfg))
        new_id = self._stream_identity(merged_cam)
        self.config['camera'] = merged_cam
        self.config_store.save(self.config)
        self.vision_worker.set_camera_transform(
            int(merged_cam.get('rotation', 0)),
            bool(merged_cam.get('mirror', False)),
        )
        self.config_updated.emit(copy.deepcopy(self.config))
        self._evaluate_flow_notice()
        # If inspection is currently active and user switched camera/video/sim, immediately switch the live stream!
        if self.vision_worker.isRunning() and new_id != old_id and not self.safety.estop_active:
            is_empty_url = (
                merged_cam.get('source_type') == 'camera'
                and (merged_cam.get('backend') == 'url' or merged_cam.get('device_id') == '__url__')
                and not str(merged_cam.get('stream_url', '')).strip()
            )
            if is_empty_url:
                self.stop_inspection()
                self.log('INFO', 'VISION', 'Đã dừng camera cũ — nhập đường dẫn RTSP/HTTP rồi nhấn Bắt đầu.')
            else:
                self.log('INFO', 'VISION', f"Chuyển nguồn đang chạy sang: {merged_cam.get('device_name') or merged_cam.get('source_type')}")
                self.start_inspection()

    def set_roi_filter(self, enabled: bool) -> None:
        self.calibration.use_roi_filter = bool(enabled)
        self.config.setdefault('calibration', {})['use_roi_filter'] = bool(enabled)
        self.config_store.save(self.config)
        self.vision_worker.set_roi_filter(bool(enabled))
        self.config_updated.emit(copy.deepcopy(self.config))
        self.log('INFO', 'VISION', f"{'Bật' if enabled else 'Tắt'} lọc nhận diện trong vùng ROI.")

    def update_camera_transform(self, rotation: int, mirror: bool) -> None:
        cam = self.config.setdefault('camera', {})
        cam['rotation'] = int(rotation) % 360
        cam['mirror'] = bool(mirror)
        self.config_store.save(self.config)
        self.vision_worker.set_camera_transform(cam['rotation'], cam['mirror'])
        self.config_updated.emit(copy.deepcopy(self.config))

    def set_overlay_options(self, show_trails: bool, show_roi: bool) -> None:
        self.vision_worker.show_trails = bool(show_trails)
        self.vision_worker.show_roi = bool(show_roi)

    def start_inspection(self, source_cfg: dict | None = None) -> None:
        if self.safety.estop_active:
            self.log('WARN', 'SAFETY', 'Không thể khởi động khi E-STOP đang khóa.')
            self._evaluate_flow_notice()
            return
        if source_cfg is not None:
            self.config['camera'] = _deep_merge(self.config.get('camera', {}), dict(source_cfg))
            self.config_store.save(self.config)
            self.config_updated.emit(copy.deepcopy(self.config))

        if self.vision_worker.isRunning():
            self.stop_inspection()

        cam = self.config.get('camera', {})
        if self.active_session_id is None:
            self.create_session(f'Phiên {datetime.now():%d/%m %H:%M}', '', 'Tự động tạo khi bắt đầu chạy')

        src_type = str(cam.get('source_type', 'camera'))
        if src_type == 'simulation':
            self.simulator.running = True

        self._auto_paused_on_loss = False
        self._sync_worker_flags()
        self._push_worker_config()
        self.vision_worker.set_initial_counts(self._last_counts)
        if not self.vision_worker.isRunning():
            self.vision_worker.start()

    def pause_inspection(self, paused: bool) -> None:
        if self.safety.estop_active:
            return
        self.vision_worker.request_pause(paused)
        if self.config.get('camera', {}).get('source_type') == 'simulation':
            self.simulator.running = not paused and not self.safety.estop_active

    def stop_inspection(self) -> None:
        self.vision_worker.request_stop()
        if self.vision_worker.isRunning():
            self.vision_worker.wait(3000)
        if self.config.get('camera', {}).get('source_type') == 'simulation':
            self.simulator.running = False

    def reset_counts(self) -> None:
        self.vision_worker.reset_counts()
        self.vision_worker.set_initial_counts(None)
        self._last_counts = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}
        self._last_switches = 0
        if self.mode == 'simulation' or self.config.get('camera', {}).get('source_type') == 'simulation':
            self.simulator.reset()
            self.scheduler.reset_stats()
        if self.active_session_id is not None:
            dur = self._current_session_duration_sec()
            self.db.update_session_counts(
                self.active_session_id,
                immature=0,
                mature=0,
                overripe=0,
                recheck=0,
                duration_sec=dur,
                id_switches=0,
            )
            self.refresh_sessions()
        self._last_counts = dict(self.vision_worker.tracker.counts)
        self._evaluate_quality_alarm()
        self.counts_synced.emit(dict(self._last_counts))
        self._evaluate_quality_alarm()
        self.log('INFO', 'VISION', 'Đã đặt lại bộ đếm hạt về 0.')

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

    def grab_calibration_frame(self):
        """Return latest captured frame, or first frame of configured video, or simulated belt frame."""
        frame = self.vision_worker.last_raw_frame
        if frame is not None:
            return frame.copy()
        cam = self.config.get('camera', {})
        if cam.get('source_type') == 'video':
            vpath = self._resolve_video_path(str(cam.get('video_path', '')))
            if vpath and Path(vpath).is_file():
                cap = cv2.VideoCapture(vpath)
                ok, vid_frame = cap.read()
                cap.release()
                if ok and vid_frame is not None:
                    return vid_frame
        sim_frame, _ = self.simulator.render_camera_frame(960, 540)
        return sim_frame

    # ---------- Sessions ----------
    def _current_session_duration_sec(self) -> float:
        return self._session_base_duration_sec + max(0.0, time.monotonic() - self._session_start_mono)

    def create_session(self, name: str, operator: str = '', notes: str = '') -> dict:
        # Close any currently active session cleanly before opening a new lot
        if self.active_session_id is not None:
            prev_id = self.active_session_id
            self.db.close_session(prev_id, status='completed', duration_sec=self._current_session_duration_sec())
            self.log('INFO', 'SESSION', f'Tự động chốt phiên trước #{prev_id} trước khi mở lô mới.')
        model_label = self.detector.meta.get('weights_name', 'Simulation' if not self.detector.is_loaded else 'Loaded')
        sess = self.db.create_session(name=name, mode=self.mode, model_name=model_label, operator=operator, notes=notes)
        self.active_session_id = int(sess['id'])
        self._session_start_mono = time.monotonic()
        self._session_base_duration_sec = 0.0
        self._last_counts = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}
        self._last_switches = 0
        self.vision_worker.set_initial_counts(None)
        self.vision_worker.reset_counts()
        if self.mode == 'simulation' or self.config.get('camera', {}).get('source_type') == 'simulation':
            self.simulator.reset()
            self.scheduler.reset_stats()
        self.counts_synced.emit(dict(self._last_counts))
        self._evaluate_quality_alarm()
        self.log('INFO', 'SESSION', f"Mở phiên mới: {sess['code']} — {sess['name']}")
        self.refresh_sessions()
        return sess

    def resume_session(self, session_id: int) -> dict | None:
        """Resume a non-completed session as the active production lot and restore its counts."""
        sess = self.db.get_session(session_id)
        if sess is None:
            return None
        if self.active_session_id is not None and self.active_session_id != session_id:
            self.db.close_session(self.active_session_id, status='interrupted', duration_sec=self._current_session_duration_sec())
        sess = self.db.reopen_session(session_id)
        if sess is None:
            return None
        self.active_session_id = int(sess['id'])
        self._session_base_duration_sec = float(sess.get('duration_sec', 0.0) or 0.0)
        self._session_start_mono = time.monotonic()
        self._last_counts = {
            'immature': int(sess.get('immature_count', 0) or 0),
            'mature': int(sess.get('mature_count', 0) or 0),
            'overripe': int(sess.get('overripe_count', 0) or 0),
            'recheck': int(sess.get('recheck_count', 0) or 0),
        }
        self._last_switches = int(sess.get('id_switches', 0) or 0)
        self.vision_worker.set_initial_counts(self._last_counts)
        self.counts_synced.emit(dict(self._last_counts))
        self.log('INFO', 'SESSION', f"Tiếp tục phiên: {sess['code']} ({sess.get('total_count', 0)} hạt)")
        self.refresh_sessions()
        return sess

    def complete_active_session(self) -> dict | None:
        """Stop live inspection, finalize the active production lot, and emit batch report summary."""
        if self.active_session_id is None:
            return None
        sid = self.active_session_id
        if self.vision_worker.isRunning():
            self.stop_inspection()
        dur = self._current_session_duration_sec()
        self.db.update_session_counts(
            sid,
            immature=self._last_counts.get('immature', 0),
            mature=self._last_counts.get('mature', 0),
            overripe=self._last_counts.get('overripe', 0),
            recheck=self._last_counts.get('recheck', 0),
            duration_sec=dur,
            id_switches=self._last_switches,
        )
        self.db.close_session(sid, status='completed', duration_sec=dur)
        summary = self.db.get_session(sid)
        self.active_session_id = None
        self._session_base_duration_sec = 0.0
        self._last_counts = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}
        self._last_switches = 0
        self.vision_worker.set_initial_counts(None)
        self.vision_worker.reset_counts()
        self.counts_synced.emit(dict(self._last_counts))
        self._evaluate_quality_alarm()
        self.refresh_sessions()
        if summary is not None:
            self.log(
                'INFO',
                'SESSION',
                f"Đã chốt lô {summary['code']}: Tổng {summary.get('total_count', 0)} hạt "
                f"(Tươi {summary.get('immature_count', 0)} · Già {summary.get('mature_count', 0)} · "
                f"Đen {summary.get('overripe_count', 0)} · Xem lại {summary.get('recheck_count', 0)}).",
            )
            self.session_completed.emit(summary)
        return summary

    def refresh_sessions(self) -> None:
        self.sessions_updated.emit(self.db.list_sessions(), self.active_session_id)

    def load_session_events(self, session_id: int) -> None:
        self.seed_events_updated.emit(self.db.list_seed_events(session_id, limit=300), session_id)

    def close_session(self, session_id: int) -> None:
        dur = self._current_session_duration_sec() if session_id == self.active_session_id else None
        self.db.close_session(session_id, status='completed', duration_sec=dur)
        if self.active_session_id == session_id:
            self.active_session_id = None
            self._session_base_duration_sec = 0.0
            self._last_counts = {'immature': 0, 'mature': 0, 'overripe': 0, 'recheck': 0}
            self.vision_worker.set_initial_counts(None)
            self.vision_worker.reset_counts()
            self.counts_synced.emit(dict(self._last_counts))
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
        hb_ms = float(self.config.get('safety', {}).get('heartbeat_timeout_ms', 2000.0))
        if backend == 'serial':
            self.device = SerialESP32Controller(
                port=params.get('port', self.config.get('serial', {}).get('port', '/dev/cu.usbserial-0001')),
                baudrate=int(params.get('baudrate', 115200)),
                heartbeat_timeout_ms=hb_ms,
            )
        elif backend == 'mqtt':
            self.device = MqttESP32Controller(
                host=params.get('host', 'localhost'),
                port=int(params.get('mqtt_port', 1883)),
                topic_cmd=params.get('topic_cmd', 'lotus/sorter/cmd'),
                topic_telemetry=params.get('topic_telemetry', 'lotus/sorter/telemetry'),
                heartbeat_timeout_ms=hb_ms,
            )
        else:
            self.device = SimulatedDeviceController(self.simulator)
        ok = self.device.connect()
        msg = self.device.read_status().message
        self._sync_worker_flags()
        self.device_feedback.emit(ok, msg)
        self._evaluate_flow_notice()
        self.log('INFO' if ok else 'WARN', 'DEVICE', f'Chuyển thiết bị ({backend}): {msg}')

    def disconnect_device(self) -> None:
        self.device.disconnect()
        msg = self.device.read_status().message
        self._sync_worker_flags()
        self.device_feedback.emit(False, msg)
        self._evaluate_flow_notice()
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
    def refresh_calibration_profiles(self) -> list[dict[str, Any]]:
        profiles = self.db.list_calibration_profiles()
        if not profiles:
            self.db.save_calibration_profile(self.calibration.name, self.calibration.to_dict(), set_active=True)
            profiles = self.db.list_calibration_profiles()
        self.calibration_profiles_updated.emit(profiles, self.calibration)
        return profiles

    def load_calibration_profile(self, name: str) -> CalibrationProfile | None:
        profiles = self.db.list_calibration_profiles()
        match = next((p for p in profiles if p.get('name') == name), None)
        if match is None:
            return None
        prof = CalibrationProfile.from_dict(match.get('profile', {}))
        prof.name = str(match.get('name') or prof.name)
        self.save_calibration(prof)
        self.log('INFO', 'CALIBRATION', f'Đã nạp hồ sơ hiệu chỉnh "{prof.name}".')
        return prof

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
        self.vision_worker.use_roi_filter = bool(profile.use_roi_filter)
        self.config_updated.emit(copy.deepcopy(self.config))
        self.refresh_calibration_profiles()
        self.log('INFO', 'CALIBRATION', f'Đã lưu hồ sơ hiệu chỉnh "{profile.name}" (d={profile.camera_to_pusher_cm}cm, v={profile.belt_speed_cms}cm/s)')

    def save_settings(self, partial_cfg: dict) -> None:
        """Deep-merge updated settings into the live config so other tabs' changes are never overwritten."""
        old_id = self._stream_identity(self.config.get('camera', {}))
        self.config = _deep_merge(self.config, copy.deepcopy(partial_cfg))
        new_id = self._stream_identity(self.config.get('camera', {}))
        self.config_store.save(self.config)
        hb_ms = float(self.config.get('safety', {}).get('heartbeat_timeout_ms', 2000.0))
        self.safety.heartbeat_timeout_ms = hb_ms
        if hasattr(self.device, 'heartbeat_timeout_ms'):
            self.device.heartbeat_timeout_ms = hb_ms  # type: ignore[attr-defined]
        cam = self.config.get('camera', {})
        self.vision_worker.set_camera_transform(
            int(cam.get('rotation', 0)),
            bool(cam.get('mirror', False)),
        )
        self._push_worker_config()
        self.config_updated.emit(copy.deepcopy(self.config))
        self._evaluate_quality_alarm()
        if self.vision_worker.isRunning() and new_id != old_id and not self.safety.estop_active:
            self.start_inspection()
        self.log('INFO', 'SYSTEM', 'Đã lưu cấu hình configs/lotus_studio.json')

    # ---------- Worker Signal Handlers ----------
    def _on_frame_ready(self, frame_bgr, stats: dict) -> None:
        self._last_infer_ms = float(stats.get('infer_ms', 0.0))
        self._last_fps = float(stats.get('fps', 0.0))
        self._last_counts = dict(stats.get('counts', self._last_counts))
        self._last_switches = int(stats.get('class_switches', 0))
        self._last_stable_switches = int(stats.get('stable_class_switches', 0))

        max_lat = float(self.config.get('safety', {}).get('max_latency_warn_ms', 180.0))
        if self._last_infer_ms > max_lat:
            self._high_latency_streak += 1
            stats['latency_warning'] = True
            now = time.monotonic()
            if self._high_latency_streak >= 5 and (now - self._last_latency_warn_mono >= 30.0):
                self._last_latency_warn_mono = now
                self.log(
                    'WARN',
                    'VISION',
                    f'Độ trễ AI cao ({self._last_infer_ms:.0f} ms > {max_lat:.0f} ms). Nên giảm kích thước ảnh (imgsz) hoặc tốc độ băng tải.',
                )
        else:
            self._high_latency_streak = 0
            stats['latency_warning'] = False

        self.frame_ready.emit(frame_bgr, stats)

    def _on_seed_finalized(self, ev: FinalizedSeedEvent, meta: dict) -> None:
        infer_ms = float(meta.get('infer_ms', 0.0))
        gt = meta.get('ground_truth')
        can_actuate = self.automation_worker.sorting_enabled and not self.safety.estop_active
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
                routed_tray=ev.final_decision if can_actuate else None,
                latency_ms=infer_ms,
            )
            c = self.vision_worker.tracker.counts
            dur = self._current_session_duration_sec()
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
        self._last_counts = dict(self.vision_worker.tracker.counts)
        self._evaluate_quality_alarm()

        if can_actuate:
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
        dev = snap.get('device', {})
        connected = bool(dev.get('connected', False))
        healthy = bool(dev.get('healthy', connected))
        dev_estop = bool(dev.get('estop_active', False))

        # 1. Propagate physical hardware E-STOP immediately into software safety lock
        if dev_estop and not self.safety.estop_active:
            self.toggle_estop(True)

        # 2. Enforce auto_pause_on_device_loss when real hardware disconnects or misses heartbeat
        auto_pause = bool(self.config.get('safety', {}).get('auto_pause_on_device_loss', True))
        if (
            self.mode == 'sorting'
            and self._is_hardware_device()
            and (not connected or not healthy)
            and auto_pause
            and self.vision_worker.isRunning()
            and not self._auto_paused_on_loss
        ):
            self._auto_paused_on_loss = True
            if self._fault_started_mono is None:
                self._fault_started_mono = time.monotonic()
            self._sync_worker_flags()
            dropped = self.scheduler.clear()
            self.pause_inspection(True)
            self.log(
                'WARN',
                'SAFETY',
                f'Tự động tạm dừng do mất kết nối / quá hạn heartbeat ESP32 — đã hủy {dropped} lệnh chờ gạt.',
            )
            self._evaluate_flow_notice()
        elif connected and healthy and self._auto_paused_on_loss:
            self._auto_paused_on_loss = False
            if self._fault_started_mono is not None:
                self._last_recovery_sec = round(time.monotonic() - self._fault_started_mono, 2)
                self._fault_started_mono = None
            self._sync_worker_flags()
            self._evaluate_flow_notice()

        if self._last_recovery_sec is not None:
            snap['recovery_time_sec'] = self._last_recovery_sec
        snap['stable_class_switches'] = self._last_stable_switches
        self.telemetry_updated.emit(snap)
        now = time.monotonic()
        if now - self._last_telemetry_emit >= 0.6:
            self._last_telemetry_emit = now
            dur_min = max(1.0 / 60.0, self._current_session_duration_sec() / 60.0)
            tot = sum(self._last_counts.values())
            spm = tot / dur_min if self.active_session_id is not None else float(snap.get('spawn_rate_spm', 0.0) if snap.get('running') else 0.0)
            e2e_ms = self._last_infer_ms + self.calibration.processing_latency_ms
            self.analytics_sample.emit(self._last_infer_ms, spm, self._last_counts, self._last_switches, snap, e2e_ms)
            if now - self._last_db_telemetry >= 2.5 and self.active_session_id is not None:
                self._last_db_telemetry = now
                self.db.record_telemetry(
                    session_id=self.active_session_id,
                    throughput_spm=spm,
                    infer_ms=self._last_infer_ms,
                    e2e_latency_ms=e2e_ms,
                    fps=self._last_fps,
                    belt_speed_cms=float(snap.get('belt_speed_cms', 0.0)),
                    encoder_cm=float(snap.get('encoder_cm', 0.0)),
                    counts=self._last_counts,
                )

    def shutdown(self) -> None:
        self.stop_inspection()
        if self.active_session_id is not None:
            dur = self._current_session_duration_sec()
            tot = sum(self._last_counts.values())
            self.db.close_session(
                self.active_session_id,
                status='completed' if tot > 0 else 'interrupted',
                duration_sec=dur,
            )
            self.active_session_id = None
        try:
            self.qt_camera_bridge.close_sync()
        except Exception:
            pass
        self.automation_worker.request_stop()
        if self.automation_worker.isRunning():
            self.automation_worker.wait(2000)
        self.device.disconnect()
        self.db.close()
