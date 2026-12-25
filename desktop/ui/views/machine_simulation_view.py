"""Mô phỏng băng tải — Renders REAL lotus seed photographs on a food-grade light conveyor."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from desktop.ui.components.metric_card import MetricCard
from desktop.ui.theme import PALETTE
from simulation.conveyor.seed_assets import ASSETS_DIR, SeedSpriteLibrary


class ConveyorCanvas(QWidget):
    """Photorealistic 2D food-grade conveyor rendered with real lotus seed cutouts."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._snap: dict = {}
        self._lib = SeedSpriteLibrary(ASSETS_DIR)
        self._qpix_cache: dict[tuple[str, int, int], QPixmap] = {}
        self.setMinimumHeight(310)

    def _seed_pixmap(self, cls_name: str, variant_idx: int, angle_deg: float, size: int = 34) -> QPixmap | None:
        q_angle = int(round(angle_deg / 30.0) * 30) % 360
        key = (cls_name, variant_idx % max(1, self._lib.count(cls_name)), q_angle)
        cached = self._qpix_cache.get(key)
        if cached is not None:
            return cached
        bgra = self._lib.get_sprite(cls_name, variant_idx, target_size=size, angle_deg=q_angle)
        if bgra is None:
            return None
        rgba = bgra[..., [2, 1, 0, 3]].copy()
        h, w = rgba.shape[:2]
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        pix = QPixmap.fromImage(qimg)
        if len(self._qpix_cache) > 300:
            self._qpix_cache.clear()
        self._qpix_cache[key] = pix
        return pix

    def set_snapshot(self, snap: dict) -> None:
        self._snap = snap
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = self.rect().adjusted(1, 1, -1, -1)
        p.setBrush(QColor('#FFFFFF'))
        p.setPen(QPen(QColor('#E1E5EB'), 1))
        p.drawRoundedRect(rect, 10, 10)

        w, h = self.width(), self.height()
        pad_x = 54
        belt_len = max(10.0, float(self._snap.get('belt_length_cm', 80.0)))
        belt_y = h * 0.30
        belt_h = 104.0
        belt_w = w - 2 * pad_x

        def x_of(pos_cm: float) -> float:
            return pad_x + (pos_cm / belt_len) * belt_w

        # Outer aluminum conveyor frame
        p.setPen(QPen(QColor('#CBD2DC'), 1.5))
        p.setBrush(QColor('#D7DCE3'))
        p.drawRoundedRect(QRectF(pad_x - 12, belt_y - 10, belt_w + 24, belt_h + 20), 10, 10)

        # Clean matte white food-grade PU belt
        p.setPen(QPen(QColor('#B8C1CD'), 1))
        p.setBrush(QColor('#F2F4F7'))
        p.drawRoundedRect(QRectF(pad_x, belt_y, belt_w, belt_h), 4, 4)

        # Moving belt seams
        p.setPen(QPen(QColor('#DFE4EA'), 1.2))
        enc_cm = float(self._snap.get('encoder_cm', 0.0))
        step_cm = 5.0
        c = enc_cm % step_cm
        while c <= belt_len:
            xx = x_of(c)
            p.drawLine(QPointF(xx, belt_y + 2), QPointF(xx, belt_y + belt_h - 2))
            c += step_cm

        # Hopper label
        p.setPen(QColor('#4B5563'))
        p.setFont(QFont('Arial', 10, QFont.Weight.DemiBold))
        p.drawText(QRectF(pad_x - 30, belt_y - 38, 72, 22), Qt.AlignmentFlag.AlignCenter, 'Phễu cấp')

        # Optical sensor
        opt_x = x_of(float(self._snap.get('optical_sensor_cm', 12.0)))
        opt_on = bool(self._snap.get('optical_sensor_triggered', False))
        p.setPen(QPen(QColor('#0F5C4D' if opt_on else '#9CA3AF'), 2, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(opt_x, belt_y - 14), QPointF(opt_x, belt_y + belt_h + 14))
        p.setBrush(QColor('#0F5C4D' if opt_on else '#CBD2DC'))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(opt_x, belt_y - 17), 5, 5)
        p.setPen(QColor('#4B5563'))
        p.setFont(QFont('Arial', 10))
        p.drawText(QRectF(opt_x - 44, belt_y - 38, 88, 18), Qt.AlignmentFlag.AlignCenter, 'Cảm biến')

        # Camera + LED hood zone
        cam_cm = float(self._snap.get('camera_zone_cm', 20.0))
        cam_x1 = x_of(cam_cm - 7.5)
        cam_x2 = x_of(cam_cm + 7.5)
        p.setBrush(QColor(15, 92, 77, 18))
        p.setPen(QPen(QColor('#0F5C4D'), 1.8))
        p.drawRect(QRectF(cam_x1, belt_y, cam_x2 - cam_x1, belt_h))
        p.setPen(QColor('#0F5C4D'))
        p.setFont(QFont('Arial', 10, QFont.Weight.DemiBold))
        p.drawText(QRectF(cam_x1 - 6, belt_y - 38, cam_x2 - cam_x1 + 12, 18), Qt.AlignmentFlag.AlignCenter, 'Camera & LED')

        # Diverter arm
        push_cm = float(self._snap.get('pusher_zone_cm', 60.0))
        push_x = x_of(push_cm)
        active_tray = self._snap.get('active_pusher_tray')
        arm_col = QColor('#B45309') if active_tray else QColor('#6B7280')
        p.setPen(QPen(arm_col, 4))
        swing = 28.0 if active_tray else 0.0
        p.drawLine(QPointF(push_x, belt_y - 14), QPointF(push_x, belt_y + 20 + swing))
        p.setPen(QColor('#374151'))
        p.setFont(QFont('Arial', 10, QFont.Weight.DemiBold))
        p.drawText(QRectF(push_x - 48, belt_y - 38, 96, 18), Qt.AlignmentFlag.AlignCenter, 'Tay gạt')

        # Distance annotation
        cam_mid = x_of(cam_cm)
        arrow_y = belt_y + belt_h + 24
        p.setPen(QPen(QColor('#9CA3AF'), 1.4))
        p.drawLine(QPointF(cam_mid, arrow_y), QPointF(push_x, arrow_y))
        p.drawLine(QPointF(cam_mid, arrow_y - 4), QPointF(cam_mid, arrow_y + 4))
        p.drawLine(QPointF(push_x, arrow_y - 4), QPointF(push_x, arrow_y + 4))
        dist_cm = max(0.0, push_cm - cam_cm)
        p.setPen(QColor('#4B5563'))
        p.setFont(QFont('Arial', 10))
        p.drawText(
            QRectF(cam_mid, arrow_y + 4, max(60.0, push_x - cam_mid), 18),
            Qt.AlignmentFlag.AlignCenter,
            f'Khoảng cách d = {dist_cm:.1f} cm',
        )

        # Output Chutes / Trays
        tray_defs = [
            ('immature', 'Khay A · Hạt tươi', PALETTE['immature']),
            ('mature', 'Khay B · Hạt già', PALETTE['mature']),
            ('overripe', 'Khay C · Hạt đen', PALETTE['overripe']),
            ('recheck', 'Khay R · Xem lại', PALETTE['recheck']),
        ]
        counts = self._snap.get('tray_counts', {})
        tw = min(168.0, (belt_w - 42) / 4.0)
        start_x = (w - (tw * 4 + 36)) / 2.0
        tray_y = h - 78
        for i, (key, lbl, col) in enumerate(tray_defs):
            tx = start_x + i * (tw + 12)
            hl = (active_tray == key)
            p.setBrush(QColor('#F0F7F5' if hl else '#F9FAFB'))
            p.setPen(QPen(QColor(col), 2.2 if hl else 1.2))
            p.drawRoundedRect(QRectF(tx, tray_y, tw, 58), 8, 8)
            p.setPen(QColor('#4B5563'))
            p.setFont(QFont('Arial', 10, QFont.Weight.DemiBold))
            p.drawText(QRectF(tx + 6, tray_y + 8, tw - 12, 20), Qt.AlignmentFlag.AlignCenter, lbl)
            p.setPen(QColor('#111827'))
            p.setFont(QFont('Arial', 14, QFont.Weight.Bold))
            p.drawText(QRectF(tx + 6, tray_y + 28, tw - 12, 24), Qt.AlignmentFlag.AlignCenter, str(counts.get(key, 0)))

        # Real photographic lotus seeds moving along the conveyor!
        for s in self._snap.get('seeds', []):
            sx = x_of(float(s['position_cm']))
            lane = float(s.get('lane_offset', 0.0))
            defl = float(s.get('lateral_deflect', 0.0))
            sy = belt_y + belt_h * 0.5 + lane * 34.0 + defl * (tray_y - belt_y - 26.0)
            pix = self._seed_pixmap(
                s['ground_truth'],
                int(s.get('variant_idx', 0)),
                float(s.get('angle_deg', 0.0)),
                size=34,
            )
            if pix is not None:
                # Subtle shadow
                p.setBrush(QColor(17, 24, 39, 45))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(sx + 2, sy + 4), pix.width() * 0.4, pix.height() * 0.36)
                p.drawPixmap(int(round(sx - pix.width() / 2.0)), int(round(sy - pix.height() / 2.0)), pix)
            else:
                p.setBrush(QColor('#2E7D32'))
                p.setPen(QPen(QColor('#FFFFFF'), 1))
                p.drawEllipse(QPointF(sx, sy), 9, 9)


class MachineSimulationView(QWidget):
    sim_start_requested = Signal()
    sim_stop_requested = Signal()
    sim_reset_requested = Signal()
    spawn_seed_requested = Signal()
    params_changed = Signal(float, float, float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        tbox.setSpacing(2)
        t = QLabel('Mô phỏng băng tải')
        t.setObjectName('PageTitle')
        s = QLabel('Sử dụng ảnh hạt sen thật trích xuất từ bộ dữ liệu để mô phỏng cảm biến, camera và cơ cấu gạt.')
        s.setObjectName('PageSubtitle')
        tbox.addWidget(t)
        tbox.addWidget(s)
        hdr.addLayout(tbox, 1)

        self.btn_start = QPushButton('Chạy băng tải')
        self.btn_start.setObjectName('PrimaryButton')
        self.btn_stop = QPushButton('Dừng')
        self.btn_stop.setObjectName('DangerButton')
        self.btn_spawn = QPushButton('Thả 1 hạt')
        self.btn_reset = QPushButton('Đặt lại')
        for b in (self.btn_start, self.btn_stop, self.btn_spawn, self.btn_reset):
            hdr.addWidget(b)
        root.addLayout(hdr)

        kpi = QHBoxLayout()
        kpi.setSpacing(12)
        self.card_travel = MetricCard('Thời gian di chuyển', '1.60 s', 'd / v', PALETTE['accent'])
        self.card_delay = MetricCard('Độ trễ kích hoạt gạt', '1550 ms', 'd/v − độ trễ xử lý', PALETTE['mature'])
        self.card_queue = MetricCard('Hàng đợi lệnh gạt', '0', 'Đã gạt: 0', PALETTE['overripe'])
        self.card_acc = MetricCard('Độ chính xác mô phỏng', '—', 'Chưa có hạt qua tay gạt', PALETTE['immature'])
        for c in (self.card_travel, self.card_delay, self.card_queue, self.card_acc):
            kpi.addWidget(c)
        root.addLayout(kpi)

        self.canvas = ConveyorCanvas()
        root.addWidget(self.canvas, 1)

        # Clean bottom parameter bar
        ctrl = QFrame()
        ctrl.setObjectName('Surface')
        lay = QHBoxLayout(ctrl)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(24)

        f1 = QFormLayout()
        self.spin_dist = QDoubleSpinBox()
        self.spin_dist.setRange(10.0, 100.0)
        self.spin_dist.setValue(40.0)
        self.spin_dist.setSuffix(' cm')
        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(2.0, 120.0)
        self.spin_speed.setValue(22.0)
        self.spin_speed.setSuffix(' cm/s')
        f1.addRow('Khoảng cách camera → gạt:', self.spin_dist)
        f1.addRow('Tốc độ băng tải:', self.spin_speed)

        f2 = QFormLayout()
        self.spin_latency = QDoubleSpinBox()
        self.spin_latency.setRange(0.0, 500.0)
        self.spin_latency.setValue(50.0)
        self.spin_latency.setSuffix(' ms')
        self.spin_spawn = QDoubleSpinBox()
        self.spin_spawn.setRange(5.0, 180.0)
        self.spin_spawn.setValue(42.0)
        self.spin_spawn.setSuffix(' hạt/phút')
        f2.addRow('Độ trễ xử lý:', self.spin_latency)
        f2.addRow('Tốc độ cấp phễu:', self.spin_spawn)

        self.lbl_formula = QLabel()
        self.lbl_formula.setStyleSheet('color: #0F5C4D; font-size: 13px; font-weight: 600;')
        lay.addLayout(f1, 1)
        lay.addLayout(f2, 1)
        lay.addWidget(self.lbl_formula, 1)
        root.addWidget(ctrl)

        self.btn_start.clicked.connect(self.sim_start_requested.emit)
        self.btn_stop.clicked.connect(self.sim_stop_requested.emit)
        self.btn_spawn.clicked.connect(self.spawn_seed_requested.emit)
        self.btn_reset.clicked.connect(self.sim_reset_requested.emit)
        for sp in (self.spin_dist, self.spin_speed, self.spin_latency, self.spin_spawn):
            sp.valueChanged.connect(self._recalc)
        self._recalc()

    def _recalc(self) -> None:
        d = self.spin_dist.value()
        v = max(0.1, self.spin_speed.value())
        lat = self.spin_latency.value()
        travel = d / v
        delay_ms = max(0.0, travel * 1000.0 - lat)
        self.card_travel.set_value(f'{travel:.2f} s')
        self.card_delay.set_value(f'{delay_ms:.0f} ms')
        self.lbl_formula.setText(f't_delay = d / v − độ trễ\n= {d:.0f}/{v:.0f} − {lat:.0f} ms = {delay_ms:.0f} ms')
        self.params_changed.emit(v, d, lat, self.spin_spawn.value())

    def set_params_silent(self, speed_cms: float, dist_cm: float, latency_ms: float) -> None:
        for sp in (self.spin_speed, self.spin_dist, self.spin_latency):
            sp.blockSignals(True)
        self.spin_speed.setValue(speed_cms)
        self.spin_dist.setValue(dist_cm)
        self.spin_latency.setValue(latency_ms)
        for sp in (self.spin_speed, self.spin_dist, self.spin_latency):
            sp.blockSignals(False)
        self._recalc()

    def update_telemetry(self, snap: dict) -> None:
        self.canvas.set_snapshot(snap)
        self.card_queue.set_value(str(snap.get('pending_actuations', 0)), f"Đã gạt: {snap.get('scheduler_fired', 0)}")
        tot = int(snap.get('total_sorted', 0))
        if tot > 0:
            self.card_acc.set_value(
                f"{snap.get('sorting_accuracy_pct', 0.0):.1f}%",
                f"Đã phân loại: {tot} · Lỡ: {snap.get('missed_actuations', 0)}",
            )
        else:
            self.card_acc.set_value('—', 'Chưa có hạt qua tay gạt')
