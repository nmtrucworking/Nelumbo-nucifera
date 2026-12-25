"""Main Window for Lotus AI Studio — Clean, calm light industrial interface."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from desktop.controllers.app_controller import AppController
from desktop.ui.theme import APP_STYLESHEET
from desktop.ui.views.analytics_view import AnalyticsView
from desktop.ui.views.calibration_view import CalibrationView
from desktop.ui.views.device_management_view import DeviceManagementView
from desktop.ui.views.live_inspection_view import LiveInspectionView
from desktop.ui.views.machine_simulation_view import MachineSimulationView
from desktop.ui.views.model_management_view import ModelManagementView
from desktop.ui.views.production_sessions_view import ProductionSessionsView
from desktop.ui.views.settings_view import SettingsView
from desktop.ui.views.system_logs_view import SystemLogsView


NAV_SECTIONS = [
    ('VẬN HÀNH', [
        ('live', 'Kiểm tra trực tiếp'),
        ('sessions', 'Lô sản xuất'),
        ('analytics', 'Báo cáo thống kê'),
    ]),
    ('MÔ PHỎNG & THIẾT BỊ', [
        ('simulation', 'Mô phỏng băng tải'),
        ('devices', 'Thiết bị kết nối'),
    ]),
    ('HỆ THỐNG', [
        ('models', 'Mô hình AI'),
        ('calibration', 'Hiệu chỉnh vùng đếm'),
        ('logs', 'Nhật ký'),
        ('settings', 'Cài đặt'),
    ]),
]

# Flat ordered list matching QStackedWidget order
NAV_ITEMS = [
    ('live', 'Kiểm tra trực tiếp'),
    ('sessions', 'Lô sản xuất'),
    ('analytics', 'Báo cáo thống kê'),
    ('simulation', 'Mô phỏng băng tải'),
    ('devices', 'Thiết bị kết nối'),
    ('models', 'Mô hình AI'),
    ('calibration', 'Hiệu chỉnh vùng đếm'),
    ('logs', 'Nhật ký'),
    ('settings', 'Cài đặt'),
]


class MainWindow(QMainWindow):
    def __init__(self, controller: AppController | None = None) -> None:
        super().__init__()
        self.controller = controller or AppController()
        self.setWindowTitle('Lotus AI Studio — Kiểm tra & phân loại hạt sen')
        self.resize(1360, 840)
        self.setMinimumSize(1060, 680)
        self.setStyleSheet(APP_STYLESHEET)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- Sidebar ----
        sidebar = QFrame()
        sidebar.setObjectName('Sidebar')
        sidebar.setFixedWidth(218)
        slay = QVBoxLayout(sidebar)
        slay.setContentsMargins(12, 18, 12, 14)
        slay.setSpacing(2)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(8, 0, 6, 4)
        brand_row.setSpacing(8)
        mark = QFrame()
        mark.setFixedSize(12, 12)
        mark.setStyleSheet('background-color: #0F5C4D; border-radius: 6px; border: none;')
        brand_row.addWidget(mark)
        b_text = QVBoxLayout()
        b_text.setSpacing(0)
        brand = QLabel('Lotus AI Studio')
        brand.setObjectName('BrandTitle')
        sub = QLabel('Phân loại hạt sen')
        sub.setObjectName('BrandSub')
        b_text.addWidget(brand)
        b_text.addWidget(sub)
        brand_row.addLayout(b_text, 1)
        slay.addLayout(brand_row)
        slay.addSpacing(8)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: dict[str, QPushButton] = {}
        key_to_idx = {k: i for i, (k, _) in enumerate(NAV_ITEMS)}

        for section_title, items in NAV_SECTIONS:
            sec = QLabel(section_title)
            sec.setObjectName('NavSection')
            slay.addWidget(sec)
            for key, label in items:
                btn = QPushButton(label)
                btn.setObjectName('NavButton')
                btn.setCheckable(True)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                self._nav_group.addButton(btn, key_to_idx[key])
                self._nav_buttons[key] = btn
                slay.addWidget(btn)

        slay.addStretch(1)
        foot = QLabel('Chạy ngoại tuyến · Dữ liệu lưu trên máy')
        foot.setWordWrap(True)
        foot.setStyleSheet('color: #8A93A2; font-size: 11px; padding: 6px 10px;')
        slay.addWidget(foot)
        root.addWidget(sidebar)

        # ---- Right Area ----
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName('TopBar')
        topbar.setFixedHeight(52)
        tlay = QHBoxLayout(topbar)
        tlay.setContentsMargins(20, 0, 20, 0)
        tlay.setSpacing(12)

        lbl_m = QLabel('Chế độ vận hành:')
        lbl_m.setStyleSheet('color: #6B7280; font-size: 12px; font-weight: 500;')
        tlay.addWidget(lbl_m)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem('Chỉ kiểm tra (không gạt)', 'inspection')
        self.cmb_mode.addItem('Mô phỏng phân loại', 'simulation')
        self.cmb_mode.addItem('Phân loại tự động (phần cứng)', 'sorting')
        self.cmb_mode.setMinimumWidth(210)
        tlay.addWidget(self.cmb_mode)

        tlay.addStretch(1)

        self.lbl_device_pill = QLabel('Thiết bị: Bộ mô phỏng')
        self.lbl_device_pill.setStyleSheet('color: #0F5C4D; font-size: 12px; font-weight: 500; background: #E6F2EF; padding: 4px 10px; border-radius: 12px;')
        tlay.addWidget(self.lbl_device_pill)

        self.lbl_session_pill = QLabel('Chưa mở phiên')
        self.lbl_session_pill.setStyleSheet('color: #4B5563; font-size: 12px; font-weight: 500; background: #F0F2F5; padding: 4px 10px; border-radius: 12px;')
        tlay.addWidget(self.lbl_session_pill)

        self.btn_estop = QPushButton('Dừng khẩn cấp')
        self.btn_estop.setObjectName('EStopButton')
        self.btn_estop.setCheckable(True)
        self.btn_estop.setCursor(Qt.CursorShape.PointingHandCursor)
        tlay.addWidget(self.btn_estop)
        right.addWidget(topbar)

        # Views stack matching NAV_ITEMS order
        self.stack = QStackedWidget()
        cam_cfg = self.controller.config.get('camera', {})
        self.view_live = LiveInspectionView(default_video=str(cam_cfg.get('video_path', '')))
        self.view_live.set_source_config(
            cam_cfg.get('source_type', 'video'),
            int(cam_cfg.get('camera_index', 0)),
            str(cam_cfg.get('video_path', '')),
            bool(cam_cfg.get('loop_video', True)),
        )
        self.view_sessions = ProductionSessionsView()
        self.view_analytics = AnalyticsView()
        self.view_simulation = MachineSimulationView()
        self.view_simulation.set_params_silent(
            self.controller.calibration.belt_speed_cms,
            self.controller.calibration.camera_to_pusher_cm,
            self.controller.calibration.processing_latency_ms,
        )
        self.view_devices = DeviceManagementView(
            mqtt_cfg=self.controller.config.get('mqtt'),
            serial_cfg=self.controller.config.get('serial'),
        )
        self.view_models = ModelManagementView(
            inference_cfg=self.controller.config.get('inference'),
            temporal_cfg=self.controller.config.get('temporal'),
        )
        self.view_calibration = CalibrationView(profile=self.controller.calibration)
        self.view_logs = SystemLogsView()
        self.view_settings = SettingsView(config=self.controller.config)

        for v in (
            self.view_live,
            self.view_sessions,
            self.view_analytics,
            self.view_simulation,
            self.view_devices,
            self.view_models,
            self.view_calibration,
            self.view_logs,
            self.view_settings,
        ):
            self.stack.addWidget(v)
        right.addWidget(self.stack, 1)
        root.addLayout(right, 1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage('Sẵn sàng')

        self._wire_signals()
        self._nav_buttons['live'].setChecked(True)
        self.stack.setCurrentIndex(0)
        self.controller.refresh_all()

    def switch_to(self, key: str) -> None:
        keys = [k for k, _ in NAV_ITEMS]
        if key in keys:
            self._nav_buttons[key].setChecked(True)
            self.stack.setCurrentIndex(keys.index(key))

    def _wire_signals(self) -> None:
        c = self.controller
        self._nav_group.idClicked.connect(self.stack.setCurrentIndex)
        self.cmb_mode.currentIndexChanged.connect(lambda: c.set_mode(self.cmb_mode.currentData()))
        self.btn_estop.clicked.connect(c.toggle_estop)

        # Live Inspection
        self.view_live.start_requested.connect(lambda: c.start_inspection(self.view_live.get_source_config()))
        self.view_live.pause_toggled.connect(c.pause_inspection)
        self.view_live.stop_requested.connect(c.stop_inspection)
        self.view_live.reset_counts_requested.connect(c.reset_counts)
        self.view_live.snapshot_requested.connect(self._on_snapshot)
        self.view_live.source_changed.connect(c.update_source_config)
        self.view_live.overlay_options_changed.connect(c.set_overlay_options)
        self.view_live.sim_ai_toggled.connect(c.set_sim_use_real_ai)

        # Sessions
        self.view_sessions.create_session_requested.connect(c.create_session)
        self.view_sessions.refresh_requested.connect(c.refresh_sessions)
        self.view_sessions.session_selected.connect(c.load_session_events)
        self.view_sessions.close_session_requested.connect(c.close_session)
        self.view_sessions.delete_session_requested.connect(c.delete_session)
        self.view_sessions.export_csv_requested.connect(c.export_session_csv)
        self.view_sessions.export_json_requested.connect(c.export_session_json)

        # Devices
        self.view_devices.switch_device_requested.connect(c.switch_device)
        self.view_devices.disconnect_requested.connect(c.disconnect_device)
        self.view_devices.ping_requested.connect(c.ping_device)
        self.view_devices.test_actuate_requested.connect(c.test_actuate)

        # Simulation
        self.view_simulation.sim_start_requested.connect(c.start_simulation)
        self.view_simulation.sim_stop_requested.connect(c.stop_simulation)
        self.view_simulation.sim_reset_requested.connect(c.reset_simulation)
        self.view_simulation.spawn_seed_requested.connect(c.spawn_sim_seed)
        self.view_simulation.params_changed.connect(c.update_sim_params)

        # Models
        self.view_models.rescan_requested.connect(c.refresh_models)
        self.view_models.load_model_requested.connect(c.load_model)
        self.view_models.params_applied.connect(c.apply_model_params)

        # Calibration
        self.view_calibration.capture_frame_requested.connect(self._on_calib_grab)
        self.view_calibration.save_profile_requested.connect(c.save_calibration)

        # Logs & Settings
        self.view_logs.filter_changed.connect(c.set_log_filter)
        self.view_logs.export_csv_requested.connect(c.export_logs_csv)
        self.view_logs.clear_logs_requested.connect(c.clear_logs)
        self.view_settings.save_settings_requested.connect(c.save_settings)

        # Controller -> UI
        c.frame_ready.connect(self.view_live.update_frame)
        c.vision_state_changed.connect(self._on_vision_state)
        c.telemetry_updated.connect(self._on_telemetry)
        c.analytics_sample.connect(self.view_analytics.push_sample)
        c.sessions_updated.connect(self._on_sessions_updated)
        c.seed_events_updated.connect(self.view_sessions.set_seed_events)
        c.logs_updated.connect(self.view_logs.set_logs)
        c.models_updated.connect(lambda models, bench: (self.view_models.set_models(models), self.view_models.set_benchmarks(bench)))
        c.active_model_changed.connect(self._on_model_changed)
        c.device_feedback.connect(self.view_devices.set_ping_message)
        c.estop_changed.connect(self._on_estop_changed)
        c.mode_changed.connect(self._on_mode_changed)

    def _on_snapshot(self) -> None:
        path = self.controller.save_snapshot()
        if path:
            self.status_bar.showMessage(f'Đã lưu ảnh: {path}')

    def _on_calib_grab(self) -> None:
        frame = self.controller.vision_worker.last_raw_frame
        if frame is None:
            frame, _ = self.controller.simulator.render_camera_frame(960, 540)
        self.view_calibration.set_frame_bgr(frame)

    def _on_vision_state(self, state: str, msg: str) -> None:
        self.view_live.set_running_state(state, msg)
        self.status_bar.showMessage(msg)

    def _on_telemetry(self, snap: dict) -> None:
        self.view_simulation.update_telemetry(snap)
        self.view_devices.update_telemetry(snap)
        dev = snap.get('device', {})
        ok = bool(dev.get('connected', False))
        name = dev.get('name', 'Thiết bị')
        if ok:
            self.lbl_device_pill.setText(f'Thiết bị: {name}')
            self.lbl_device_pill.setStyleSheet('color: #0F5C4D; font-size: 12px; font-weight: 500; background: #E6F2EF; padding: 4px 10px; border-radius: 12px;')
        else:
            self.lbl_device_pill.setText('Mất kết nối thiết bị')
            self.lbl_device_pill.setStyleSheet('color: #B91C1C; font-size: 12px; font-weight: 500; background: #FEF2F2; padding: 4px 10px; border-radius: 12px;')

    def _on_sessions_updated(self, sessions: list, active_id) -> None:
        self.view_sessions.set_sessions(sessions, active_id)
        if active_id is not None:
            match = next((s for s in sessions if s.get('id') == active_id), None)
            if match:
                self.lbl_session_pill.setText(f"Phiên: {match.get('code')} ({match.get('total_count', 0)} hạt)")
                return
        self.lbl_session_pill.setText('Chưa mở phiên')

    def _on_model_changed(self, text: str, ok: bool) -> None:
        self.view_models.set_active_model(text, ok)
        short = text.replace('Đang nạp: ', 'Mô hình: ')
        self.view_live.set_model_label(short)
        self.status_bar.showMessage(text)

    def _on_estop_changed(self, active: bool, text: str) -> None:
        self.btn_estop.setChecked(active)
        self.btn_estop.setText('Mở khóa khẩn cấp' if active else 'Dừng khẩn cấp')
        self.status_bar.showMessage(text)

    def _on_mode_changed(self, mode: str) -> None:
        idx = self.cmb_mode.findData(mode)
        if idx >= 0:
            self.cmb_mode.blockSignals(True)
            self.cmb_mode.setCurrentIndex(idx)
            self.cmb_mode.blockSignals(False)

    def closeEvent(self, event) -> None:
        self.controller.shutdown()
        super().closeEvent(event)
