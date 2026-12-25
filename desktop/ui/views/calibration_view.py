"""Module 7: Calibration — interactive ROI zone, counting line, px/cm scale & physical sync."""
from __future__ import annotations

import cv2
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from automation.calibration.profile import CalibrationProfile
from desktop.ui.components.video_canvas import VideoCanvas


class CalibrationView(QWidget):
    capture_frame_requested = Signal()
    save_profile_requested = Signal(object)  # CalibrationProfile

    def __init__(self, profile: CalibrationProfile | None = None, parent=None) -> None:
        super().__init__(parent)
        self._profile = profile or CalibrationProfile()

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        t = QLabel('Hiệu chỉnh vùng đếm')
        t.setObjectName('PageTitle')
        s = QLabel('Lấy 1 khung hình từ video hoặc mở ảnh, sau đó kéo chuột để đặt đường đếm và vùng nhận diện.')
        s.setObjectName('PageSubtitle')
        tbox.addWidget(t)
        tbox.addWidget(s)
        hdr.addLayout(tbox, 1)

        self.btn_grab = QPushButton('Lấy khung hình')
        self.btn_open_img = QPushButton('Mở ảnh mẫu…')
        self.btn_mode_line = QPushButton('Vẽ đường đếm')
        self.btn_mode_line.setCheckable(True)
        self.btn_mode_roi = QPushButton('Vẽ vùng ROI')
        self.btn_mode_roi.setCheckable(True)
        self.btn_save = QPushButton('Lưu hiệu chỉnh')
        self.btn_save.setObjectName('PrimaryButton')
        for b in (self.btn_grab, self.btn_open_img, self.btn_mode_line, self.btn_mode_roi, self.btn_save):
            hdr.addWidget(b)
        root.addLayout(hdr)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.canvas = VideoCanvas('Nhấn "Lấy frame hiện tại" hoặc "Mở ảnh mẫu" để hiệu chỉnh')
        self.canvas.show_overlays = True
        self.canvas.roi_norm = list(self._profile.roi_norm)
        self.canvas.counting_line_norm = [list(p) for p in self._profile.counting_line_norm]
        body.addWidget(self.canvas, 3)

        grp = QGroupBox('Thông số hiệu chỉnh vật lý')
        form = QFormLayout(grp)
        self.txt_name = QLineEdit(self._profile.name)
        self.spin_px_cm = QDoubleSpinBox()
        self.spin_px_cm.setRange(1.0, 500.0)
        self.spin_px_cm.setValue(self._profile.px_per_cm)
        self.spin_px_cm.setSuffix(' px/cm')

        self.spin_dist = QDoubleSpinBox()
        self.spin_dist.setRange(1.0, 200.0)
        self.spin_dist.setValue(self._profile.camera_to_pusher_cm)
        self.spin_dist.setSuffix(' cm')

        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(1.0, 150.0)
        self.spin_speed.setValue(self._profile.belt_speed_cms)
        self.spin_speed.setSuffix(' cm/s')

        self.spin_enc = QDoubleSpinBox()
        self.spin_enc.setRange(0.5, 500.0)
        self.spin_enc.setValue(self._profile.encoder_pulses_per_cm)
        self.spin_enc.setSuffix(' xung/cm')

        self.spin_latency = QDoubleSpinBox()
        self.spin_latency.setRange(0.0, 500.0)
        self.spin_latency.setValue(self._profile.processing_latency_ms)
        self.spin_latency.setSuffix(' ms')

        self.cmb_sync = QComboBox()
        self.cmb_sync.addItem('Encoder Position Sync (Khuyến nghị)', 'encoder')
        self.cmb_sync.addItem('Time Delay Sync (d/v − latency)', 'time_delay')
        idx_sync = self.cmb_sync.findData(self._profile.sync_mode)
        if idx_sync >= 0:
            self.cmb_sync.setCurrentIndex(idx_sync)

        self.lbl_roi = QLabel(str(self._profile.roi_norm))
        self.lbl_line = QLabel(str(self._profile.counting_line_norm))
        self.lbl_delay = QLabel(f'{self._profile.trigger_delay_ms():.0f} ms')
        self.lbl_delay.setStyleSheet('color: #B45309; font-weight: 700;')

        form.addRow('Tên hồ sơ:', self.txt_name)
        form.addRow('Tỉ lệ hình ảnh:', self.spin_px_cm)
        form.addRow('Khoảng cách d:', self.spin_dist)
        form.addRow('Tốc độ băng tải v:', self.spin_speed)
        form.addRow('Độ phân giải encoder:', self.spin_enc)
        form.addRow('Độ trễ xử lý:', self.spin_latency)
        form.addRow('Chế độ đồng bộ:', self.cmb_sync)
        form.addRow('ROI chuẩn hóa:', self.lbl_roi)
        form.addRow('Count line:', self.lbl_line)
        form.addRow('t_delay tính toán:', self.lbl_delay)

        wrap = QWidget()
        wrap.setFixedWidth(340)
        wl = QVBoxLayout(wrap)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.addWidget(grp)
        wl.addStretch(1)
        body.addWidget(wrap, 0)
        root.addLayout(body, 1)

        self.btn_grab.clicked.connect(self.capture_frame_requested.emit)
        self.btn_open_img.clicked.connect(self._open_image)
        self.btn_mode_line.clicked.connect(lambda checked: self._set_mode('line' if checked else 'none'))
        self.btn_mode_roi.clicked.connect(lambda checked: self._set_mode('roi' if checked else 'none'))
        self.canvas.counting_line_changed.connect(self._on_line_changed)
        self.canvas.roi_changed.connect(self._on_roi_changed)
        self.btn_save.clicked.connect(self._on_save)
        for sp in (self.spin_dist, self.spin_speed, self.spin_latency):
            sp.valueChanged.connect(self._update_delay_label)

    def _set_mode(self, mode: str) -> None:
        self.canvas.interaction_mode = mode
        self.btn_mode_line.setChecked(mode == 'line')
        self.btn_mode_roi.setChecked(mode == 'roi')

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, 'Chọn ảnh hiệu chỉnh', '', 'Images (*.jpg *.jpeg *.png *.bmp);;All (*)')
        if path:
            img = cv2.imread(path)
            if img is not None:
                self.canvas.set_frame_bgr(img)

    def _on_line_changed(self, line: list) -> None:
        self._profile.counting_line_norm = line
        self.lbl_line.setText(str(line))

    def _on_roi_changed(self, roi: list) -> None:
        self._profile.roi_norm = roi
        self.lbl_roi.setText(str(roi))

    def _update_delay_label(self) -> None:
        p = self.build_profile()
        self.lbl_delay.setText(f'{p.trigger_delay_ms():.0f} ms (travel={p.travel_time_sec():.3f} s)')

    def build_profile(self) -> CalibrationProfile:
        return CalibrationProfile(
            name=self.txt_name.text().strip() or 'Active Profile',
            roi_norm=list(self.canvas.roi_norm or self._profile.roi_norm),
            counting_line_norm=[list(pt) for pt in (self.canvas.counting_line_norm or self._profile.counting_line_norm)],
            px_per_cm=self.spin_px_cm.value(),
            camera_to_pusher_cm=self.spin_dist.value(),
            belt_speed_cms=self.spin_speed.value(),
            encoder_pulses_per_cm=self.spin_enc.value(),
            processing_latency_ms=self.spin_latency.value(),
            sync_mode=self.cmb_sync.currentData(),
        )

    def _on_save(self) -> None:
        self._profile = self.build_profile()
        self.save_profile_requested.emit(self._profile)

    def set_frame_bgr(self, frame_bgr) -> None:
        self.canvas.set_frame_bgr(frame_bgr)
