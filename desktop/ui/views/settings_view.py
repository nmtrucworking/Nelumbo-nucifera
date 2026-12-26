"""Module 9: Settings — macOS Camera & Continuity Camera, protocols, database, and safety configuration."""
from __future__ import annotations

import copy

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from vision.capture.sources import CameraDeviceInfo, list_serial_ports


class SettingsView(QWidget):
    save_settings_requested = Signal(dict)
    refresh_cameras_requested = Signal()
    request_camera_permission_requested = Signal()
    open_privacy_settings_requested = Signal()

    def __init__(self, config: dict, parent=None) -> None:
        super().__init__(parent)
        self._config = copy.deepcopy(config)
        self._cameras: list[CameraDeviceInfo] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        tbox.setSpacing(2)
        t = QLabel('Cài đặt hệ thống')
        t.setObjectName('PageTitle')
        s = QLabel('Cấu hình Camera MacBook / iPhone Continuity Camera, chế độ mặc định và kết nối phần cứng.')
        s.setObjectName('PageSubtitle')
        tbox.addWidget(t)
        tbox.addWidget(s)
        hdr.addLayout(tbox, 1)
        self.btn_save = QPushButton('Lưu cấu hình')
        self.btn_save.setObjectName('PrimaryButton')
        hdr.addWidget(self.btn_save)
        root.addLayout(hdr)

        scroll = QScrollArea()
        scroll.setObjectName('CleanScroll')
        scroll.setWidgetResizable(True)
        content = QWidget()
        clay = QVBoxLayout(content)
        clay.setContentsMargins(0, 0, 6, 8)
        clay.setSpacing(12)

        # ---- Camera & macOS Continuity Camera (Full-width primary card) ----
        g_cam = QGroupBox('Camera && macOS Continuity Camera (iPhone)')
        cam_outer = QHBoxLayout(g_cam)
        cam_outer.setSpacing(18)

        f_cam = QFormLayout()
        f_cam.setVerticalSpacing(8)
        cam_row = QHBoxLayout()
        cam_row.setSpacing(6)
        self.cmb_cam_device = QComboBox()
        self.cmb_cam_device.setMinimumWidth(240)
        self.btn_scan_cam = QPushButton('Quét lại')
        self.btn_scan_cam.setObjectName('CompactButton')
        cam_row.addWidget(self.cmb_cam_device, 1)
        cam_row.addWidget(self.btn_scan_cam)

        self.cmb_cam_backend = QComboBox()
        self.cmb_cam_backend.addItem('Tự động (Khuyến nghị macOS & iPhone)', 'auto')
        self.cmb_cam_backend.addItem('QtMultimedia Native (AVFoundation)', 'qt')
        self.cmb_cam_backend.addItem('OpenCV (AVFoundation / Index)', 'opencv')
        self.cmb_cam_backend.addItem('Camera mạng (RTSP / HTTP URL)', 'url')

        self.cmb_cam_res = QComboBox()
        for res_val, res_lbl in (
            ('640x480', '640 × 480 (Nhanh)'),
            ('1280x720', '1280 × 720 (HD — Khuyến nghị)'),
            ('1920x1080', '1920 × 1080 (Full HD — Chi tiết cao)'),
        ):
            self.cmb_cam_res.addItem(res_lbl, res_val)

        self.cmb_cam_fps = QComboBox()
        for fval in (15, 24, 30, 60):
            self.cmb_cam_fps.addItem(f'{fval} fps', fval)

        orient_row = QHBoxLayout()
        orient_row.setSpacing(10)
        self.cmb_cam_rot = QComboBox()
        for deg in (0, 90, 180, 270):
            self.cmb_cam_rot.addItem(f'{deg}°', deg)
        self.chk_cam_mirror = QCheckBox('Lật ngang (Mirror)')
        orient_row.addWidget(self.cmb_cam_rot)
        orient_row.addWidget(self.chk_cam_mirror)
        orient_row.addStretch(1)

        self.spin_cam_warmup = QDoubleSpinBox()
        self.spin_cam_warmup.setRange(2.0, 25.0)
        self.spin_cam_warmup.setSingleStep(1.0)
        self.spin_cam_warmup.setSuffix(' giây')
        self.spin_cam_warmup.setToolTip('Thời gian chờ iPhone Continuity Camera đánh thức khi kết nối qua Wi-Fi')

        self.chk_prefer_phone = QCheckBox('Ưu tiên tự chọn iPhone Continuity Camera khi phát hiện')

        self.txt_stream_url = QLineEdit()
        self.txt_stream_url.setPlaceholderText('rtsp://... hoặc http://192.168.1.x:8080/video (tùy chọn)')

        f_cam.addRow('Thiết bị camera:', cam_row)
        f_cam.addRow('Backend kết nối:', self.cmb_cam_backend)
        f_cam.addRow('Độ phân giải:', self.cmb_cam_res)
        f_cam.addRow('FPS camera:', self.cmb_cam_fps)
        f_cam.addRow('Góc xoay & Lật:', orient_row)
        f_cam.addRow('Chờ kết nối iPhone:', self.spin_cam_warmup)
        f_cam.addRow('', self.chk_prefer_phone)
        f_cam.addRow('URL camera mạng:', self.txt_stream_url)
        cam_outer.addLayout(f_cam, 3)

        # Right side: macOS Permission & Continuity Camera Checklist
        perm_card = QFrame()
        perm_card.setObjectName('InfoBanner')
        p_lay = QVBoxLayout(perm_card)
        p_lay.setContentsMargins(14, 12, 14, 12)
        p_lay.setSpacing(8)

        lbl_p_title = QLabel('Quyền Camera & Continuity Camera (macOS)')
        lbl_p_title.setStyleSheet('font-size: 13px; font-weight: 700; color: #0F5C4D;')
        p_lay.addWidget(lbl_p_title)

        self.lbl_perm_status = QLabel('Trạng thái quyền: Đang kiểm tra…')
        self.lbl_perm_status.setStyleSheet('font-size: 12px; font-weight: 600; color: #374151;')
        p_lay.addWidget(self.lbl_perm_status)

        p_btns = QHBoxLayout()
        p_btns.setSpacing(6)
        self.btn_req_perm = QPushButton('Kiểm tra / Xin quyền')
        self.btn_req_perm.setObjectName('CompactButton')
        self.btn_open_privacy = QPushButton('Mở Cài đặt Camera macOS')
        self.btn_open_privacy.setObjectName('CompactButton')
        p_btns.addWidget(self.btn_req_perm)
        p_btns.addWidget(self.btn_open_privacy)
        p_lay.addLayout(p_btns)

        guide = QLabel(
            '<b>Cách dùng Camera iPhone trên MacBook:</b><br>'
            '1. MacBook và iPhone cùng <b>Apple ID</b>, bật <b>Wi-Fi &amp; Bluetooth</b> (hoặc cắm cáp USB cho ổn định nhất).<br>'
            '2. Trên iPhone: <b>Cài đặt → Cài đặt chung → AirPlay &amp; Continuity → bật Camera Thông suốt</b>.<br>'
            '3. Trên MacBook: <b>Cài đặt hệ thống → Quyền riêng tư &amp; Bảo mật → Camera</b> → bật cho <b>Terminal</b> (ứng dụng mở Lotus AI Studio).<br>'
            '4. Nhấn <b>Quét lại</b> để nhận diện iPhone ngay lập tức.'
        )
        guide.setWordWrap(True)
        guide.setTextFormat(Qt.TextFormat.RichText)
        guide.setStyleSheet('font-size: 12px; color: #374151; line-height: 1.45;')
        p_lay.addWidget(guide)
        p_lay.addStretch(1)
        cam_outer.addWidget(perm_card, 2)
        clay.addWidget(g_cam)

        # ---- Lower 2 columns: General/Safety & Hardware Protocols ----
        cols = QHBoxLayout()
        cols.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(12)
        g_gen = QGroupBox('Cấu hình chung && Cơ sở dữ liệu')
        fg = QFormLayout(g_gen)
        fg.setVerticalSpacing(8)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem('Chỉ kiểm tra (Inspection — không gạt)', 'inspection')
        self.cmb_mode.addItem('Mô phỏng phân loại (Simulation)', 'simulation')
        self.cmb_mode.addItem('Phân loại tự động (Sorting — phần cứng)', 'sorting')
        self.txt_db = QLineEdit()
        fg.addRow('Chế độ mặc định:', self.cmb_mode)
        fg.addRow('Đường dẫn SQLite DB:', self.txt_db)
        left.addWidget(g_gen)

        g_safe = QGroupBox('Giám sát an toàn && Chất lượng lô (Safety / QC)')
        fs = QFormLayout(g_safe)
        fs.setVerticalSpacing(8)
        self.spin_hb = QSpinBox()
        self.spin_hb.setRange(200, 15000)
        self.spin_hb.setSuffix(' ms')
        self.spin_lat_warn = QDoubleSpinBox()
        self.spin_lat_warn.setRange(20.0, 2000.0)
        self.spin_lat_warn.setSuffix(' ms')
        self.spin_max_overripe = QDoubleSpinBox()
        self.spin_max_overripe.setRange(1.0, 100.0)
        self.spin_max_overripe.setSuffix(' %')
        self.spin_max_recheck = QDoubleSpinBox()
        self.spin_max_recheck.setRange(1.0, 100.0)
        self.spin_max_recheck.setSuffix(' %')
        self.spin_min_sample = QSpinBox()
        self.spin_min_sample.setRange(3, 500)
        self.spin_min_sample.setSuffix(' hạt')
        self.chk_auto_pause = QCheckBox('Tự động tạm dừng khi mất kết nối thiết bị')
        fs.addRow('Heartbeat timeout:', self.spin_hb)
        fs.addRow('Cảnh báo độ trễ tối đa:', self.spin_lat_warn)
        fs.addRow('Cảnh báo tỷ lệ hạt đen >:', self.spin_max_overripe)
        fs.addRow('Cảnh báo tỷ lệ xem lại >:', self.spin_max_recheck)
        fs.addRow('Cỡ mẫu tối thiểu cảnh báo:', self.spin_min_sample)
        fs.addRow('', self.chk_auto_pause)
        left.addWidget(g_safe)
        left.addStretch(1)
        cols.addLayout(left, 1)

        right = QVBoxLayout()
        right.setSpacing(12)
        g_mqtt = QGroupBox('MQTT Broker')
        fm = QFormLayout(g_mqtt)
        fm.setVerticalSpacing(8)
        self.txt_mqtt_host = QLineEdit()
        self.spin_mqtt_port = QSpinBox()
        self.spin_mqtt_port.setRange(1, 65535)
        self.txt_mqtt_cmd = QLineEdit()
        self.txt_mqtt_tel = QLineEdit()
        fm.addRow('Host:', self.txt_mqtt_host)
        fm.addRow('Port:', self.spin_mqtt_port)
        fm.addRow('Topic lệnh:', self.txt_mqtt_cmd)
        fm.addRow('Topic telemetry:', self.txt_mqtt_tel)
        right.addWidget(g_mqtt)

        g_ser = QGroupBox('Serial / UART && Modbus TCP')
        fse = QFormLayout(g_ser)
        fse.setVerticalSpacing(8)
        ser_row = QHBoxLayout()
        ser_row.setSpacing(6)
        self.txt_ser_port = QLineEdit()
        self.btn_scan_ser = QPushButton('Quét cổng')
        self.btn_scan_ser.setObjectName('CompactButton')
        ser_row.addWidget(self.txt_ser_port, 1)
        ser_row.addWidget(self.btn_scan_ser)
        self.spin_ser_baud = QSpinBox()
        self.spin_ser_baud.setRange(9600, 921600)
        self.txt_mb_host = QLineEdit()
        self.spin_mb_port = QSpinBox()
        self.spin_mb_port.setRange(1, 65535)
        fse.addRow('Serial port:', ser_row)
        fse.addRow('Baudrate:', self.spin_ser_baud)
        fse.addRow('Modbus host:', self.txt_mb_host)
        fse.addRow('Modbus port:', self.spin_mb_port)
        right.addWidget(g_ser)
        right.addStretch(1)
        cols.addLayout(right, 1)

        clay.addLayout(cols)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        self.lbl_saved = QLabel('')
        self.lbl_saved.setStyleSheet('color: #0F5C4D; font-weight: 600; font-size: 12px;')
        root.addWidget(self.lbl_saved)

        # Wire signals
        self.btn_save.clicked.connect(self._on_save)
        self.btn_scan_cam.clicked.connect(self.refresh_cameras_requested.emit)
        self.btn_req_perm.clicked.connect(self.request_camera_permission_requested.emit)
        self.btn_open_privacy.clicked.connect(self.open_privacy_settings_requested.emit)
        self.btn_scan_ser.clicked.connect(self._scan_serial_port)

        self.set_config(self._config)

    def _populate_camera_combo(self) -> None:
        cam = self._config.get('camera', {})
        saved_id = str(cam.get('device_id', '') or '')
        saved_idx = int(cam.get('camera_index', 0) or 0)

        self.cmb_cam_device.blockSignals(True)
        try:
            self.cmb_cam_device.clear()
            for dev in self._cameras:
                self.cmb_cam_device.addItem(dev.display_label, dev.device_id)
            if not self._cameras:
                self.cmb_cam_device.addItem(f'Camera mặc định (#{saved_idx})', '')
            self.cmb_cam_device.addItem('🌐 Camera mạng (RTSP / HTTP URL)', '__url__')

            if cam.get('backend') == 'url' or saved_id == '__url__':
                idx = self.cmb_cam_device.findData('__url__')
            else:
                idx = self.cmb_cam_device.findData(saved_id) if saved_id else -1
                if idx < 0 and 0 <= saved_idx < len(self._cameras):
                    idx = saved_idx
                elif idx < 0:
                    idx = 0
            if idx >= 0:
                self.cmb_cam_device.setCurrentIndex(idx)
        finally:
            self.cmb_cam_device.blockSignals(False)

    def set_cameras(self, devices: list[CameraDeviceInfo]) -> None:
        self._cameras = list(devices)
        self._populate_camera_combo()

    def set_camera_permission(self, status: str) -> None:
        if status == 'granted':
            self.lbl_perm_status.setText('Trạng thái quyền: ✓ Đã cấp quyền Camera')
            self.lbl_perm_status.setStyleSheet('font-size: 12px; font-weight: 600; color: #0F5C4D;')
        elif status == 'denied':
            self.lbl_perm_status.setText('Trạng thái quyền: ✕ Đang bị macOS chặn — cần bật trong Cài đặt hệ thống')
            self.lbl_perm_status.setStyleSheet('font-size: 12px; font-weight: 600; color: #B91C1C;')
        elif status == 'undetermined':
            self.lbl_perm_status.setText('Trạng thái quyền: Chưa cấp — nhấn "Kiểm tra / Xin quyền" hoặc "Bắt đầu"')
            self.lbl_perm_status.setStyleSheet('font-size: 12px; font-weight: 600; color: #B45309;')
        else:
            self.lbl_perm_status.setText('Trạng thái quyền: Theo cấu hình hệ điều hành')
            self.lbl_perm_status.setStyleSheet('font-size: 12px; font-weight: 500; color: #4B5563;')

    def set_config(self, config: dict) -> None:
        """Keep settings widgets synchronized with latest live AppController config."""
        self._config = copy.deepcopy(config)

        idx_m = self.cmb_mode.findData(self._config.get('default_mode', 'inspection'))
        if idx_m >= 0:
            self.cmb_mode.setCurrentIndex(idx_m)
        self.txt_db.setText(str(self._config.get('database_path', 'storage/lotus_studio.db')))

        cam = self._config.get('camera', {})
        self._populate_camera_combo()
        idx_b = self.cmb_cam_backend.findData(str(cam.get('backend', 'auto')))
        if idx_b >= 0:
            self.cmb_cam_backend.setCurrentIndex(idx_b)
        idx_r = self.cmb_cam_res.findData(str(cam.get('resolution', '1280x720')))
        if idx_r >= 0:
            self.cmb_cam_res.setCurrentIndex(idx_r)
        idx_f = self.cmb_cam_fps.findData(int(cam.get('fps', 30) or 30))
        if idx_f >= 0:
            self.cmb_cam_fps.setCurrentIndex(idx_f)
        idx_rot = self.cmb_cam_rot.findData(int(cam.get('rotation', 0) or 0) % 360)
        if idx_rot >= 0:
            self.cmb_cam_rot.setCurrentIndex(idx_rot)
        self.chk_cam_mirror.setChecked(bool(cam.get('mirror', False)))
        self.spin_cam_warmup.setValue(float(cam.get('warmup_timeout_sec', 8.0) or 8.0))
        self.chk_prefer_phone.setChecked(bool(cam.get('prefer_continuity_camera', True)))
        self.txt_stream_url.setText(str(cam.get('stream_url', '') or ''))

        safety = self._config.get('safety', {})
        self.spin_hb.setValue(int(safety.get('heartbeat_timeout_ms', 2000)))
        self.spin_lat_warn.setValue(float(safety.get('max_latency_warn_ms', 180.0)))
        self.spin_max_overripe.setValue(float(safety.get('max_overripe_warn_pct', 15.0)))
        self.spin_max_recheck.setValue(float(safety.get('max_recheck_warn_pct', 10.0)))
        self.spin_min_sample.setValue(int(safety.get('min_lot_sample_for_alarm', 10)))
        self.chk_auto_pause.setChecked(bool(safety.get('auto_pause_on_device_loss', True)))

        mqtt = self._config.get('mqtt', {})
        self.txt_mqtt_host.setText(str(mqtt.get('host', 'localhost')))
        self.spin_mqtt_port.setValue(int(mqtt.get('port', 1883)))
        self.txt_mqtt_cmd.setText(str(mqtt.get('topic_cmd', 'lotus/sorter/cmd')))
        self.txt_mqtt_tel.setText(str(mqtt.get('topic_telemetry', 'lotus/sorter/telemetry')))

        ser = self._config.get('serial', {})
        self.txt_ser_port.setText(str(ser.get('port', '/dev/cu.usbserial-0001')))
        self.spin_ser_baud.setValue(int(ser.get('baudrate', 115200)))

        mb = self._config.get('modbus', {})
        self.txt_mb_host.setText(str(mb.get('host', '127.0.0.1')))
        self.spin_mb_port.setValue(int(mb.get('port', 502)))

    def _scan_serial_port(self) -> None:
        ports = list_serial_ports()
        if ports:
            self.txt_ser_port.setText(ports[0])
            self.lbl_saved.setText(f'Tìm thấy cổng Serial: {", ".join(ports)}')
        else:
            self.lbl_saved.setText('Chưa phát hiện thiết bị ESP32 USB Serial (/dev/cu.usb*).')

    def _on_save(self) -> None:
        # Emit ONLY the sections managed by SettingsView so active_model_path,
        # calibration, inference, and temporal settings are never clobbered.
        sel_id = str(self.cmb_cam_device.currentData() or '')
        match = next((d for d in self._cameras if d.device_id == sel_id), None)
        backend = str(self.cmb_cam_backend.currentData() or 'auto')
        if sel_id == '__url__':
            backend = 'url'

        cam_update = {
            'backend': backend,
            'device_id': sel_id,
            'device_name': match.name if match is not None else ('Camera mạng' if sel_id == '__url__' else ''),
            'camera_index': match.index if match is not None else int(self._config.get('camera', {}).get('camera_index', 0)),
            'resolution': str(self.cmb_cam_res.currentData() or '1280x720'),
            'fps': int(self.cmb_cam_fps.currentData() or 30),
            'rotation': int(self.cmb_cam_rot.currentData() or 0),
            'mirror': self.chk_cam_mirror.isChecked(),
            'warmup_timeout_sec': float(self.spin_cam_warmup.value()),
            'prefer_continuity_camera': self.chk_prefer_phone.isChecked(),
            'stream_url': self.txt_stream_url.text().strip(),
        }

        partial_cfg = {
            'default_mode': self.cmb_mode.currentData(),
            'database_path': self.txt_db.text().strip() or 'storage/lotus_studio.db',
            'camera': cam_update,
            'safety': {
                'heartbeat_timeout_ms': self.spin_hb.value(),
                'max_latency_warn_ms': self.spin_lat_warn.value(),
                'auto_pause_on_device_loss': self.chk_auto_pause.isChecked(),
                'max_overripe_warn_pct': self.spin_max_overripe.value(),
                'max_recheck_warn_pct': self.spin_max_recheck.value(),
                'min_lot_sample_for_alarm': self.spin_min_sample.value(),
            },
            'mqtt': {
                'host': self.txt_mqtt_host.text().strip(),
                'port': self.spin_mqtt_port.value(),
                'topic_cmd': self.txt_mqtt_cmd.text().strip(),
                'topic_telemetry': self.txt_mqtt_tel.text().strip(),
            },
            'serial': {
                'port': self.txt_ser_port.text().strip(),
                'baudrate': self.spin_ser_baud.value(),
            },
            'modbus': {
                'host': self.txt_mb_host.text().strip(),
                'port': self.spin_mb_port.value(),
            },
        }
        self.save_settings_requested.emit(partial_cfg)
        self.lbl_saved.setText('✓ Đã lưu và đồng bộ cấu hình vào configs/lotus_studio.json')
