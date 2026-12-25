"""Module 9: Settings — persisted system, protocol, database, and safety configuration."""
from __future__ import annotations

import copy

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class SettingsView(QWidget):
    save_settings_requested = Signal(dict)

    def __init__(self, config: dict, parent=None) -> None:
        super().__init__(parent)
        self._config = copy.deepcopy(config)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        t = QLabel('Cài đặt')
        t.setObjectName('PageTitle')
        s = QLabel('Cấu hình chế độ mặc định, cơ sở dữ liệu và giao thức kết nối ngoại tuyến.')
        s.setObjectName('PageSubtitle')
        tbox.addWidget(t)
        tbox.addWidget(s)
        hdr.addLayout(tbox, 1)
        self.btn_save = QPushButton('Lưu cấu hình')
        self.btn_save.setObjectName('PrimaryButton')
        hdr.addWidget(self.btn_save)
        root.addLayout(hdr)

        cols = QHBoxLayout()
        cols.setSpacing(12)

        left = QVBoxLayout()
        g_gen = QGroupBox('Cấu hình chung & Cơ sở dữ liệu')
        fg = QFormLayout(g_gen)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem('Simulation Mode (Mô phỏng)', 'simulation')
        self.cmb_mode.addItem('Inspection Mode (Kiểm tra không gạt)', 'inspection')
        self.cmb_mode.addItem('Automatic Sorting Mode (Phân loại tự động)', 'sorting')
        idx_m = self.cmb_mode.findData(self._config.get('default_mode', 'simulation'))
        if idx_m >= 0:
            self.cmb_mode.setCurrentIndex(idx_m)
        self.txt_db = QLineEdit(str(self._config.get('database_path', 'storage/lotus_studio.db')))
        fg.addRow('Chế độ mặc định:', self.cmb_mode)
        fg.addRow('Đường dẫn SQLite DB:', self.txt_db)
        left.addWidget(g_gen)

        g_safe = QGroupBox('Giám sát an toàn (Safety)')
        fs = QFormLayout(g_safe)
        safety = self._config.get('safety', {})
        self.spin_hb = QSpinBox()
        self.spin_hb.setRange(200, 15000)
        self.spin_hb.setValue(int(safety.get('heartbeat_timeout_ms', 2000)))
        self.spin_hb.setSuffix(' ms')
        self.spin_lat_warn = QDoubleSpinBox()
        self.spin_lat_warn.setRange(20.0, 2000.0)
        self.spin_lat_warn.setValue(float(safety.get('max_latency_warn_ms', 180.0)))
        self.spin_lat_warn.setSuffix(' ms')
        self.chk_auto_pause = QCheckBox('Tự động tạm dừng khi mất kết nối thiết bị')
        self.chk_auto_pause.setChecked(bool(safety.get('auto_pause_on_device_loss', True)))
        fs.addRow('Heartbeat timeout:', self.spin_hb)
        fs.addRow('Cảnh báo độ trễ tối đa:', self.spin_lat_warn)
        fs.addRow('', self.chk_auto_pause)
        left.addWidget(g_safe)
        left.addStretch(1)
        cols.addLayout(left, 1)

        right = QVBoxLayout()
        g_mqtt = QGroupBox('MQTT Broker')
        fm = QFormLayout(g_mqtt)
        mqtt = self._config.get('mqtt', {})
        self.txt_mqtt_host = QLineEdit(str(mqtt.get('host', 'localhost')))
        self.spin_mqtt_port = QSpinBox()
        self.spin_mqtt_port.setRange(1, 65535)
        self.spin_mqtt_port.setValue(int(mqtt.get('port', 1883)))
        self.txt_mqtt_cmd = QLineEdit(str(mqtt.get('topic_cmd', 'lotus/sorter/cmd')))
        self.txt_mqtt_tel = QLineEdit(str(mqtt.get('topic_telemetry', 'lotus/sorter/telemetry')))
        fm.addRow('Host:', self.txt_mqtt_host)
        fm.addRow('Port:', self.spin_mqtt_port)
        fm.addRow('Topic lệnh:', self.txt_mqtt_cmd)
        fm.addRow('Topic telemetry:', self.txt_mqtt_tel)
        right.addWidget(g_mqtt)

        g_ser = QGroupBox('Serial / UART & Modbus TCP')
        fse = QFormLayout(g_ser)
        ser = self._config.get('serial', {})
        mb = self._config.get('modbus', {})
        self.txt_ser_port = QLineEdit(str(ser.get('port', '/dev/ttyUSB0')))
        self.spin_ser_baud = QSpinBox()
        self.spin_ser_baud.setRange(9600, 921600)
        self.spin_ser_baud.setValue(int(ser.get('baudrate', 115200)))
        self.txt_mb_host = QLineEdit(str(mb.get('host', '127.0.0.1')))
        self.spin_mb_port = QSpinBox()
        self.spin_mb_port.setRange(1, 65535)
        self.spin_mb_port.setValue(int(mb.get('port', 502)))
        fse.addRow('Serial port:', self.txt_ser_port)
        fse.addRow('Baudrate:', self.spin_ser_baud)
        fse.addRow('Modbus host:', self.txt_mb_host)
        fse.addRow('Modbus port:', self.spin_mb_port)
        right.addWidget(g_ser)
        right.addStretch(1)
        cols.addLayout(right, 1)

        root.addLayout(cols, 1)
        self.lbl_saved = QLabel('')
        self.lbl_saved.setStyleSheet('color: #0F5C4D; font-weight: 500;')
        root.addWidget(self.lbl_saved)

        self.btn_save.clicked.connect(self._on_save)

    def _on_save(self) -> None:
        cfg = copy.deepcopy(self._config)
        cfg['default_mode'] = self.cmb_mode.currentData()
        cfg['database_path'] = self.txt_db.text().strip() or 'storage/lotus_studio.db'
        cfg['safety'] = {
            'heartbeat_timeout_ms': self.spin_hb.value(),
            'max_latency_warn_ms': self.spin_lat_warn.value(),
            'auto_pause_on_device_loss': self.chk_auto_pause.isChecked(),
        }
        cfg['mqtt'] = {
            **cfg.get('mqtt', {}),
            'host': self.txt_mqtt_host.text().strip(),
            'port': self.spin_mqtt_port.value(),
            'topic_cmd': self.txt_mqtt_cmd.text().strip(),
            'topic_telemetry': self.txt_mqtt_tel.text().strip(),
        }
        cfg['serial'] = {
            **cfg.get('serial', {}),
            'port': self.txt_ser_port.text().strip(),
            'baudrate': self.spin_ser_baud.value(),
        }
        cfg['modbus'] = {
            **cfg.get('modbus', {}),
            'host': self.txt_mb_host.text().strip(),
            'port': self.spin_mb_port.value(),
        }
        self._config = cfg
        self.save_settings_requested.emit(cfg)
        self.lbl_saved.setText('Đã lưu cấu hình vào configs/lotus_studio.json')
