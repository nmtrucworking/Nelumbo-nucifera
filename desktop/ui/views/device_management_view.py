"""Module 4: Device Management — unified Device Interface for Simulator, Serial, and MQTT."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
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

from desktop.ui.components.metric_card import MetricCard
from desktop.ui.theme import PALETTE
from vision.capture.sources import list_serial_ports


class DeviceManagementView(QWidget):
    switch_device_requested = Signal(str, dict)  # ('simulation'|'serial'|'mqtt', params)
    connect_requested = Signal()
    disconnect_requested = Signal()
    ping_requested = Signal()
    test_actuate_requested = Signal(str)

    def __init__(self, mqtt_cfg: dict | None = None, serial_cfg: dict | None = None, parent=None) -> None:
        super().__init__(parent)
        mqtt_cfg = mqtt_cfg or {}
        serial_cfg = serial_cfg or {}

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        t = QLabel('Thiết bị kết nối')
        t.setObjectName('PageTitle')
        s = QLabel('Chuyển đổi giữa bộ mô phỏng ảo và bộ điều khiển ESP32 thật (Serial hoặc MQTT).')
        s.setObjectName('PageSubtitle')
        root.addWidget(t)
        root.addWidget(s)

        kpi = QHBoxLayout()
        kpi.setSpacing(10)
        self.card_status = MetricCard('Trạng thái', 'Đã kết nối', 'ESP32 Virtual Simulator', PALETTE['immature'])
        self.card_encoder = MetricCard('Vị trí Encoder', '0.0 cm', 'Quãng đường băng tải', PALETTE['accent'])
        self.card_sensor = MetricCard('Cảm biến quang', 'Trống', 'Phát hiện hạt đầu vào', PALETTE['info'])
        self.card_estop = MetricCard('Dừng khẩn cấp', 'An toàn', 'Cần kèm nút cứng độc lập', PALETTE['immature'])
        for c in (self.card_status, self.card_encoder, self.card_sensor, self.card_estop):
            kpi.addWidget(c)
        root.addLayout(kpi)

        cols = QHBoxLayout()
        cols.setSpacing(12)

        # Left: Connection config
        grp_conn = QGroupBox('Cấu hình bộ điều khiển (ESP32 / Simulator)')
        form = QFormLayout(grp_conn)
        self.cmb_backend = QComboBox()
        self.cmb_backend.addItem('ESP32 Virtual Simulator (Không cần phần cứng)', 'simulation')
        self.cmb_backend.addItem('ESP32 qua Serial / UART (PySerial)', 'serial')
        self.cmb_backend.addItem('ESP32 qua MQTT Broker (paho-mqtt)', 'mqtt')
        form.addRow('Giao thức:', self.cmb_backend)

        ser_row = QHBoxLayout()
        ser_row.setSpacing(6)
        self.txt_serial_port = QLineEdit(str(serial_cfg.get('port', '/dev/cu.usbserial-0001')))
        self.btn_scan_serial = QPushButton('Quét cổng')
        self.btn_scan_serial.setObjectName('CompactButton')
        ser_row.addWidget(self.txt_serial_port, 1)
        ser_row.addWidget(self.btn_scan_serial)
        self.spin_baud = QSpinBox()
        self.spin_baud.setRange(9600, 921600)
        self.spin_baud.setValue(int(serial_cfg.get('baudrate', 115200)))
        form.addRow('Serial Port:', ser_row)
        form.addRow('Baudrate:', self.spin_baud)

        self.txt_mqtt_host = QLineEdit(str(mqtt_cfg.get('host', 'localhost')))
        self.spin_mqtt_port = QSpinBox()
        self.spin_mqtt_port.setRange(1, 65535)
        self.spin_mqtt_port.setValue(int(mqtt_cfg.get('port', 1883)))
        self.txt_topic_cmd = QLineEdit(str(mqtt_cfg.get('topic_cmd', 'lotus/sorter/cmd')))
        self.txt_topic_tel = QLineEdit(str(mqtt_cfg.get('topic_telemetry', 'lotus/sorter/telemetry')))
        form.addRow('MQTT Host:', self.txt_mqtt_host)
        form.addRow('MQTT Port:', self.spin_mqtt_port)
        form.addRow('Topic lệnh:', self.txt_topic_cmd)
        form.addRow('Topic telemetry:', self.txt_topic_tel)

        btn_row = QHBoxLayout()
        self.btn_apply = QPushButton('Áp dụng & Kết nối')
        self.btn_apply.setObjectName('PrimaryButton')
        self.btn_disconnect = QPushButton('Ngắt kết nối')
        self.btn_ping = QPushButton('Ping thiết bị')
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_disconnect)
        btn_row.addWidget(self.btn_ping)
        form.addRow('', btn_row)

        self.lbl_msg = QLabel('Sẵn sàng kết nối.')
        self.lbl_msg.setWordWrap(True)
        self.lbl_msg.setStyleSheet('color: #0F5C4D; font-size: 12px;')
        form.addRow('Phản hồi:', self.lbl_msg)
        cols.addWidget(grp_conn, 3)

        # Right: Manual actuator test
        grp_test = QGroupBox('Kiểm thử cơ cấu chấp hành (Servo / Van khí nén)')
        tlay = QVBoxLayout(grp_test)
        info = QLabel(
            'Gửi xung kiểm thử thủ công tới từng khay phân loại.\n'
            'Khi chạy Simulation Mode, lệnh kích hoạt trực tiếp cơ cấu ảo trên băng tải.'
        )
        info.setWordWrap(True)
        info.setStyleSheet('color: #4B5563;')
        tlay.addWidget(info)

        self.btn_test_imm = QPushButton('Test Tray A — Hạt tươi (immature)')
        self.btn_test_mat = QPushButton('Test Tray B — Hạt già (mature)')
        self.btn_test_ovr = QPushButton('Test Tray C — Hạt đen (overripe)')
        self.btn_test_rec = QPushButton('Test Tray R — Kiểm tra lại (recheck)')
        for btn, tray in (
            (self.btn_test_imm, 'immature'),
            (self.btn_test_mat, 'mature'),
            (self.btn_test_ovr, 'overripe'),
            (self.btn_test_rec, 'recheck'),
        ):
            btn.clicked.connect(lambda _=False, k=tray: self.test_actuate_requested.emit(k))
            tlay.addWidget(btn)
        tlay.addStretch(1)

        note = QLabel(
            'Lưu ý an toàn: Firmware mẫu đặt tại firmware/esp32/lotus_sorter_esp32.ino. '
            'Máy thực tế bắt buộc lắp công tắc dừng khẩn cấp phần cứng ngắt nguồn cơ cấu độc lập.'
        )
        note.setWordWrap(True)
        note.setStyleSheet('color: #92400E; font-size: 12px; padding: 8px 10px; background: #FEF3C7; border: 1px solid #FDE68A; border-radius: 6px;')
        tlay.addWidget(note)
        cols.addWidget(grp_test, 2)
        root.addLayout(cols, 1)

        self.btn_apply.clicked.connect(self._on_apply)
        self.btn_disconnect.clicked.connect(self.disconnect_requested.emit)
        self.btn_ping.clicked.connect(self.ping_requested.emit)
        self.btn_scan_serial.clicked.connect(self._scan_serial)

    def _scan_serial(self) -> None:
        ports = list_serial_ports()
        if ports:
            self.txt_serial_port.setText(ports[0])
            self.set_ping_message(True, f'Tìm thấy cổng Serial: {", ".join(ports)}')
        else:
            self.set_ping_message(False, 'Không tìm thấy cổng Serial USB (/dev/cu.usb*).')

    def _on_apply(self) -> None:
        backend = self.cmb_backend.currentData()
        params = {
            'port': self.txt_serial_port.text().strip(),
            'baudrate': self.spin_baud.value(),
            'host': self.txt_mqtt_host.text().strip(),
            'mqtt_port': self.spin_mqtt_port.value(),
            'topic_cmd': self.txt_topic_cmd.text().strip(),
            'topic_telemetry': self.txt_topic_tel.text().strip(),
        }
        self.switch_device_requested.emit(backend, params)

    def set_ping_message(self, ok: bool, msg: str) -> None:
        color = '#0F5C4D' if ok else '#B91C1C'
        self.lbl_msg.setStyleSheet(f'color: {color}; font-size: 12px;')
        self.lbl_msg.setText(msg)

    def update_telemetry(self, snap: dict) -> None:
        dev = snap.get('device', {})
        connected = bool(dev.get('connected', False))
        self.card_status.set_value('Đã kết nối' if connected else 'Mất kết nối', dev.get('name', ''))
        self.card_encoder.set_value(f"{snap.get('encoder_cm', 0.0):.1f} cm", f"{snap.get('encoder_pulses', 0)} xung")
        sensor = bool(snap.get('optical_sensor_triggered', False))
        self.card_sensor.set_value('PHÁT HIỆN' if sensor else 'TRỐNG', 'Cảm biến quang')
        estop = bool(dev.get('estop_active', snap.get('estop_active', False)))
        self.card_estop.set_value('E-STOP KHÓA' if estop else 'AN TOÀN')
        self.lbl_msg.setText(dev.get('message', ''))
