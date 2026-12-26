"""Main Window for Lotus AI Studio — Clean, calm light industrial interface optimized for macOS."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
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
from desktop.ui.components.lot_dialogs import LotSummaryDialog, NewLotDialog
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
    ('CẤU HÌNH', [
        ('models', 'Mô hình AI'),
        ('calibration', 'Vùng && vạch đếm'),
        ('logs', 'Nhật ký'),
        ('settings', 'Cài đặt && Camera'),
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
    ('calibration', 'Vùng && vạch đếm'),
    ('logs', 'Nhật ký'),
    ('settings', 'Cài đặt && Camera'),
]


class MainWindow(QMainWindow):
    def __init__(self, controller: AppController | None = None) -> None:
        super().__init__()
        self.controller = controller or AppController()
        self.setWindowTitle('Lotus AI Studio — Kiểm tra & phân loại hạt sen')
        # Sized to fit cleanly on 13"/14" MacBook Air/Pro screens without clipping
        self.resize(1240, 760)
        self.setMinimumSize(980, 640)
        self.setStyleSheet(APP_STYLESHEET)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- Sidebar ----
        sidebar = QFrame()
        sidebar.setObjectName('Sidebar')
        sidebar.setFixedWidth(206)
        slay = QVBoxLayout(sidebar)
        slay.setContentsMargins(12, 16, 12, 12)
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
        slay.addSpacing(6)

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
        foot = QLabel('Chạy ngoại tuyến · Hỗ trợ Camera MacBook & iPhone')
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
        topbar.setFixedHeight(50)
        tlay = QHBoxLayout(topbar)
        tlay.setContentsMargins(18, 0, 18, 0)
        tlay.setSpacing(10)

        lbl_m = QLabel('Chế độ:')
        lbl_m.setStyleSheet('color: #6B7280; font-size: 12px; font-weight: 500;')
        tlay.addWidget(lbl_m)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem('Chỉ kiểm tra (không gạt)', 'inspection')
        self.cmb_mode.addItem('Mô phỏng phân loại', 'simulation')
        self.cmb_mode.addItem('Phân loại tự động (phần cứng)', 'sorting')
        self.cmb_mode.setMinimumWidth(200)
        tlay.addWidget(self.cmb_mode)

        tlay.addStretch(1)

        self.btn_device_pill = QPushButton('Thiết bị: Bộ mô phỏng')
        self.btn_device_pill.setObjectName('PillButton')
        self.btn_device_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_device_pill.setToolTip('Nhấn để mở trang Thiết bị kết nối')
        tlay.addWidget(self.btn_device_pill)

        self.btn_session_pill = QPushButton('Chưa mở phiên')
        self.btn_session_pill.setObjectName('PillButton')
        self.btn_session_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_session_pill.setToolTip('Nhấn để mở trang Lô sản xuất')
        tlay.addWidget(self.btn_session_pill)

        self.btn_estop = QPushButton('Dừng khẩn cấp')
        self.btn_estop.setObjectName('EStopButton')
        self.btn_estop.setCheckable(True)
        self.btn_estop.setCursor(Qt.CursorShape.PointingHandCursor)
        tlay.addWidget(self.btn_estop)
        right.addWidget(topbar)

        # Views stack matching NAV_ITEMS order
        self.stack = QStackedWidget()
        cam_cfg = self.controller.config.get('camera', {})
        inf_cfg = self.controller.config.get('inference', {})
        tmp_cfg = self.controller.config.get('temporal', {})

        self.view_live = LiveInspectionView(default_video=str(cam_cfg.get('video_path', '')))
        self.view_live.set_source_config(
            cam_cfg.get('source_type', 'camera'),
            int(cam_cfg.get('camera_index', 0)),
            str(cam_cfg.get('video_path', '')),
            bool(cam_cfg.get('loop_video', True)),
            camera_cfg=cam_cfg,
        )
        self.view_live.set_quick_params(
            float(inf_cfg.get('conf', 0.25)),
            str(tmp_cfg.get('count_mode', 'counting_line')),
        )
        self.view_live.set_roi_filter(bool(self.controller.calibration.use_roi_filter))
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
            inference_cfg=inf_cfg,
            temporal_cfg=tmp_cfg,
            stabilization_cfg=self.controller.config.get('stabilization'),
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
        self.status_bar.showMessage('Sẵn sàng · Phím Space: Bắt đầu/Tạm dừng · Cmd+S: Chụp ảnh')

        self._wire_signals()
        self._wire_shortcuts()
        self._nav_buttons['live'].setChecked(True)
        self.stack.setCurrentIndex(0)
        self.controller.refresh_all()

    def switch_to(self, key: str) -> None:
        keys = [k for k, _ in NAV_ITEMS]
        if key in keys:
            self._nav_buttons[key].setChecked(True)
            self.stack.setCurrentIndex(keys.index(key))

    def _wire_shortcuts(self) -> None:
        sc_snap = QShortcut(QKeySequence.StandardKey.Save, self)
        sc_snap.activated.connect(self._on_snapshot)

        sc_space = QShortcut(QKeySequence(Qt.Key.Key_Space), self.view_live)
        sc_space.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        sc_space.activated.connect(self._on_space_shortcut)

    def _on_space_shortcut(self) -> None:
        # Avoid hijacking Space when typing inside a text input
        focused = self.focusWidget()
        if focused is not None and focused.inherits('QLineEdit'):
            return
        if self.stack.currentWidget() is self.view_live:
            self.view_live.toggle_start_pause()

    def _wire_signals(self) -> None:
        c = self.controller
        self._nav_group.idClicked.connect(self.stack.setCurrentIndex)
        self.cmb_mode.currentIndexChanged.connect(lambda: c.set_mode(self.cmb_mode.currentData()))
        self.btn_estop.clicked.connect(c.toggle_estop)
        self.btn_device_pill.clicked.connect(lambda: self.switch_to('devices'))
        self.btn_session_pill.clicked.connect(lambda: self.switch_to('sessions'))

        # Live Inspection
        self.view_live.start_requested.connect(lambda: c.start_inspection(self.view_live.get_source_config()))
        self.view_live.pause_toggled.connect(c.pause_inspection)
        self.view_live.stop_requested.connect(c.stop_inspection)
        self.view_live.reset_counts_requested.connect(c.reset_counts)
        self.view_live.snapshot_requested.connect(self._on_snapshot)
        self.view_live.source_changed.connect(c.update_source_config)
        self.view_live.overlay_options_changed.connect(c.set_overlay_options)
        self.view_live.sim_ai_toggled.connect(c.set_sim_use_real_ai)
        self.view_live.refresh_cameras_requested.connect(lambda: c.refresh_cameras(silent=False))
        self.view_live.camera_transform_changed.connect(c.update_camera_transform)
        self.view_live.quick_params_changed.connect(c.update_quick_vision_params)
        self.view_live.open_camera_settings_requested.connect(lambda: self.switch_to('settings'))
        self.view_live.open_calibration_requested.connect(self._open_calibration_with_frame)
        self.view_live.open_privacy_settings_requested.connect(c.open_camera_privacy_settings)
        self.view_live.open_simulation_requested.connect(lambda: self.switch_to('simulation'))
        self.view_live.open_devices_requested.connect(lambda: self.switch_to('devices'))
        self.view_live.unlock_estop_requested.connect(lambda: c.toggle_estop(False))
        self.view_live.new_lot_requested.connect(self._on_new_lot_dialog)
        self.view_live.complete_lot_requested.connect(c.complete_active_session)
        self.view_live.roi_filter_toggled.connect(c.set_roi_filter)
        self.view_live.wb_lock_toggled.connect(c.toggle_wb_lock)

        # Sessions
        self.view_sessions.create_session_requested.connect(self._on_create_session)
        self.view_sessions.resume_session_requested.connect(self._on_resume_session)
        self.view_sessions.view_summary_requested.connect(self._on_view_session_summary)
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
        self.view_calibration.load_profile_requested.connect(c.load_calibration_profile)

        # Logs & Settings
        self.view_logs.filter_changed.connect(c.set_log_filter)
        self.view_logs.export_csv_requested.connect(c.export_logs_csv)
        self.view_logs.clear_logs_requested.connect(c.clear_logs)
        self.view_settings.save_settings_requested.connect(c.save_settings)
        self.view_settings.refresh_cameras_requested.connect(lambda: c.refresh_cameras(silent=False))
        self.view_settings.request_camera_permission_requested.connect(c.request_camera_permission)
        self.view_settings.open_privacy_settings_requested.connect(c.open_camera_privacy_settings)

        # Controller -> UI
        c.frame_ready.connect(self.view_live.update_frame)
        c.vision_state_changed.connect(self._on_vision_state)
        c.telemetry_updated.connect(self._on_telemetry)
        c.analytics_sample.connect(self.view_analytics.push_sample)
        c.sessions_updated.connect(self._on_sessions_updated)
        c.session_completed.connect(self._on_session_completed)
        c.seed_events_updated.connect(self.view_sessions.set_seed_events)
        c.logs_updated.connect(self.view_logs.set_logs)
        c.models_updated.connect(lambda models, bench: (self.view_models.set_models(models), self.view_models.set_benchmarks(bench)))
        c.active_model_changed.connect(self._on_model_changed)
        c.device_feedback.connect(self.view_devices.set_ping_message)
        c.estop_changed.connect(self._on_estop_changed)
        c.mode_changed.connect(self._on_mode_changed)
        c.cameras_updated.connect(self._on_cameras_updated)
        c.camera_permission_changed.connect(self._on_camera_permission_changed)
        c.config_updated.connect(self._on_config_updated)
        c.flow_notice_changed.connect(self.view_live.set_flow_notice)
        c.counts_synced.connect(self.view_live.set_counts)
        c.quality_alarm_changed.connect(self.view_live.set_quality_alarm)
        c.calibration_profiles_updated.connect(self._on_calibration_profiles_updated)

    def _open_calibration_with_frame(self) -> None:
        self._on_calib_grab()
        self.switch_to('calibration')

    def _on_snapshot(self) -> None:
        path = self.controller.save_snapshot()
        if path:
            self.status_bar.showMessage(f'Đã lưu ảnh: {path}')

    def _on_calib_grab(self) -> None:
        frame = self.controller.grab_calibration_frame()
        if frame is not None:
            self.view_calibration.set_frame_bgr(frame)

    def _on_cameras_updated(self, devices: list) -> None:
        self.view_live.set_cameras(devices)
        self.view_settings.set_cameras(devices)

    def _on_camera_permission_changed(self, status: str) -> None:
        self.view_live.set_camera_permission(status)
        self.view_settings.set_camera_permission(status)

    def _on_new_lot_dialog(self) -> None:
        dlg = NewLotDialog(parent=self)
        if dlg.exec():
            name, op, notes = dlg.get_values()
            self._on_create_session(name, op, notes)

    def _on_create_session(self, name: str, operator: str, notes: str) -> None:
        self.controller.create_session(name, operator, notes)
        self.view_analytics.reset_charts()

    def _on_resume_session(self, session_id: int) -> None:
        sess = self.controller.resume_session(session_id)
        if sess is not None:
            self.switch_to('live')
            self.status_bar.showMessage(f"Đã kích hoạt lại phiên {sess.get('code')}")

    def _on_view_session_summary(self, session_id: int) -> None:
        sess = self.controller.db.get_session(session_id)
        if sess is not None:
            dlg = LotSummaryDialog(
                sess,
                on_export_csv=self.controller.export_session_csv,
                on_export_json=self.controller.export_session_json,
                parent=self,
            )
            dlg.exec()

    def _on_session_completed(self, summary: dict) -> None:
        self.status_bar.showMessage(f"Đã chốt lô {summary.get('code')} ({summary.get('total_count', 0)} hạt)")
        dlg = LotSummaryDialog(
            summary,
            on_export_csv=self.controller.export_session_csv,
            on_export_json=self.controller.export_session_json,
            parent=self,
        )
        dlg.exec()

    def _on_calibration_profiles_updated(self, profiles: list, active_profile) -> None:
        self.view_calibration.set_profiles(profiles, active_profile)
        self.view_simulation.set_params_silent(
            active_profile.belt_speed_cms,
            active_profile.camera_to_pusher_cm,
            active_profile.processing_latency_ms,
        )

    def _on_config_updated(self, cfg: dict) -> None:
        self.view_settings.set_config(cfg)
        cam = cfg.get('camera', {})
        self.view_live.set_source_config(
            cam.get('source_type', 'camera'),
            int(cam.get('camera_index', 0)),
            str(cam.get('video_path', '')),
            bool(cam.get('loop_video', True)),
            camera_cfg=cam,
        )
        inf = cfg.get('inference', {})
        tmp = cfg.get('temporal', {})
        self.view_live.set_quick_params(
            float(inf.get('conf', 0.25)),
            str(tmp.get('count_mode', 'counting_line')),
        )
        use_roi = bool(cfg.get('calibration', {}).get('use_roi_filter', False))
        self.view_live.set_roi_filter(use_roi)
        self.view_calibration.set_roi_filter(use_roi)
        stab = cfg.get('stabilization', {})
        self.view_live.set_wb_locked(bool(stab.get('wb_locked', False)))
        if hasattr(self.view_models, 'set_params'):
            self.view_models.set_params(inf, tmp, stab)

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
            self.btn_device_pill.setText(f'Thiết bị: {name}')
            self.btn_device_pill.setStyleSheet(
                'QPushButton#PillButton { color: #0F5C4D; background: #E6F2EF; border: 1px solid #C6E2DB; }'
                'QPushButton#PillButton:hover { background: #D7EBE6; }'
            )
        else:
            self.btn_device_pill.setText('Mất kết nối thiết bị')
            self.btn_device_pill.setStyleSheet(
                'QPushButton#PillButton { color: #B91C1C; background: #FEF2F2; border: 1px solid #FECACA; }'
                'QPushButton#PillButton:hover { background: #FEE2E2; }'
            )

    def _on_sessions_updated(self, sessions: list, active_id) -> None:
        self.view_sessions.set_sessions(sessions, active_id)
        if active_id is not None:
            match = next((s for s in sessions if s.get('id') == active_id), None)
            if match:
                self.btn_session_pill.setText(f"Phiên: {match.get('code')} ({match.get('total_count', 0)} hạt)")
                self.view_live.set_active_session_info(match)
                return
        self.btn_session_pill.setText('Chưa mở phiên')
        self.view_live.set_active_session_info(None)

    def _on_model_changed(self, text: str, ok: bool) -> None:
        self.view_models.set_active_model(text, ok)
        short = text.replace('Đang nạp: ', 'Mô hình: ')
        self.view_live.set_model_label(short)
        self.status_bar.showMessage(text)

    def _on_estop_changed(self, active: bool, text: str) -> None:
        self.btn_estop.setChecked(active)
        self.btn_estop.setText('Mở khóa khẩn cấp' if active else 'Dừng khẩn cấp')
        self.view_live.set_estop_locked(active)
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
