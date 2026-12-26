"""Thống kê — Clean light PyQtGraph charts & 9 system-level evaluation metrics."""
from __future__ import annotations

from collections import deque

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from desktop.ui.components.metric_card import MetricCard
from desktop.ui.theme import PALETTE

pg.setConfigOptions(antialias=True, background='#FFFFFF', foreground='#4B5563')


class AnalyticsView(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._max_pts = 120
        self._t_idx = 0
        self._xs = deque(maxlen=self._max_pts)
        self._infer_ys = deque(maxlen=self._max_pts)
        self._throughput_ys = deque(maxlen=self._max_pts)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        tbox.setSpacing(2)
        title = QLabel('Thống kê & Chỉ số hệ thống')
        title.setObjectName('PageTitle')
        sub = QLabel('Theo dõi năng suất, độ trễ suy luận và 9 chỉ số đánh giá cấp máy phân loại.')
        sub.setObjectName('PageSubtitle')
        tbox.addWidget(title)
        tbox.addWidget(sub)
        hdr.addLayout(tbox, 1)
        self.btn_clear_charts = QPushButton('Xóa biểu đồ')
        self.btn_clear_charts.setObjectName('CompactButton')
        self.btn_clear_charts.clicked.connect(self.reset_charts)
        hdr.addWidget(self.btn_clear_charts)
        root.addLayout(hdr)

        kpi = QHBoxLayout()
        kpi.setSpacing(12)
        self.card_throughput = MetricCard('Năng suất', '0 /phút', 'Hạt xử lý mỗi phút', PALETTE['accent'])
        self.card_latency = MetricCard('Độ trễ AI', '0 ms', 'Thời gian xử lý 1 khung', PALETTE['mature'])
        self.card_sort_acc = MetricCard('Chính xác phân loại', '—', 'Cần đo vật lý khi chạy thật', PALETTE['immature'])
        self.card_switches = MetricCard('Đổi nhãn theo thời gian', '0', 'Số lần dao động ID/lớp', PALETTE['recheck'])
        for c in (self.card_throughput, self.card_latency, self.card_sort_acc, self.card_switches):
            kpi.addWidget(c)
        root.addLayout(kpi)

        charts = QGridLayout()
        charts.setSpacing(12)

        self.plot_latency = pg.PlotWidget(title='Độ trễ suy luận (ms)')
        self.plot_latency.showGrid(x=False, y=True, alpha=0.15)
        self.plot_latency.setLabel('left', 'ms')
        self.curve_latency = self.plot_latency.plot(pen=pg.mkPen('#B45309', width=2))

        self.plot_throughput = pg.PlotWidget(title='Năng suất (hạt/phút)')
        self.plot_throughput.showGrid(x=False, y=True, alpha=0.15)
        self.plot_throughput.setLabel('left', 'hạt/phút')
        self.curve_throughput = self.plot_throughput.plot(pen=pg.mkPen('#0F5C4D', width=2))

        self.plot_dist = pg.PlotWidget(title='Phân bố theo nhóm hạt')
        self.plot_dist.showGrid(x=False, y=True, alpha=0.15)
        self.plot_dist.getAxis('bottom').setTicks([[(0, 'Tươi'), (1, 'Già'), (2, 'Đen'), (3, 'Xem lại')]])
        self.bar_dist = pg.BarGraphItem(
            x=[0, 1, 2, 3],
            height=[0, 0, 0, 0],
            width=0.52,
            brushes=[PALETTE['immature'], PALETTE['mature'], PALETTE['overripe'], PALETTE['recheck']],
        )
        self.plot_dist.addItem(self.bar_dist)

        for pl in (self.plot_latency, self.plot_throughput, self.plot_dist):
            pl.setStyleSheet('border: 1px solid #E1E5EB; border-radius: 10px; background: #FFFFFF;')

        charts.addWidget(self.plot_latency, 0, 0)
        charts.addWidget(self.plot_throughput, 0, 1)
        charts.addWidget(self.plot_dist, 0, 2)
        root.addLayout(charts, 2)

        lbl_tbl = QLabel('9 chỉ số đánh giá cấp hệ thống')
        lbl_tbl.setStyleSheet('font-size: 13px; font-weight: 600; color: #374151;')
        root.addWidget(lbl_tbl)

        self.tbl_metrics = QTableWidget(9, 4)
        self.tbl_metrics.verticalHeader().setVisible(False)
        self.tbl_metrics.setHorizontalHeaderLabels(['Chỉ số', 'Giá trị', 'Nguồn đo', 'Ý nghĩa'])
        self.tbl_metrics.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_metrics.setAlternatingRowColors(True)
        self.tbl_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        rows = [
            ('Độ chính xác đếm', '—', 'Cần đếm tay đối chiếu', 'Độ chính xác tổng số hạt duy nhất'),
            ('Độ chính xác phân loại', '—', 'Đo thực tế trên khay', 'Tỷ lệ hạt rơi đúng khay (không suy từ mAP)'),
            ('Năng suất', '0 hạt/phút', 'Thời gian thực', 'Số hạt xử lý mỗi phút'),
            ('Độ trễ đầu cuối', '0 ms', 'AI + cơ cấu gạt', 'Thời gian từ camera đến tay gạt'),
            ('Đổi nhãn (ID Switches)', '0', 'Bộ theo dõi', 'Số lần đổi sai định danh đối tượng'),
            ('Tỷ lệ bỏ sót gạt', '0.0%', 'Bộ lập lịch', 'Tỷ lệ hạt đi qua mà không được gạt'),
            ('Tỷ lệ loại nhầm hạt già', '0.0%', 'Mô phỏng / Thực tế', 'Tỷ lệ gạt nhầm hạt đạt yêu cầu'),
            ('Sẵn sàng thiết bị', '100.0%', 'Giao tiếp thiết bị', 'Tỷ lệ thời gian thiết bị trực tuyến'),
            ('Thời gian phục hồi', '—', 'Sự cố / Đặt lại', 'Thời gian khôi phục sau lỗi'),
        ]
        for r, row in enumerate(rows):
            for c, txt in enumerate(row):
                item = QTableWidgetItem(txt)
                if c == 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_metrics.setItem(r, c, item)
        root.addWidget(self.tbl_metrics, 2)

    def reset_charts(self) -> None:
        self._t_idx = 0
        self._xs.clear()
        self._infer_ys.clear()
        self._throughput_ys.clear()
        self.curve_latency.setData([], [])
        self.curve_throughput.setData([], [])
        self.bar_dist.setOpts(height=[0, 0, 0, 0])

    def push_sample(self, infer_ms: float, throughput_spm: float, counts: dict, switches: int, sim_snap: dict | None = None, e2e_latency_ms: float | None = None) -> None:
        self._t_idx += 1
        self._xs.append(self._t_idx)
        self._infer_ys.append(float(infer_ms))
        self._throughput_ys.append(float(throughput_spm))
        self.curve_latency.setData(list(self._xs), list(self._infer_ys))
        self.curve_throughput.setData(list(self._xs), list(self._throughput_ys))

        heights = [
            int(counts.get('immature', 0)),
            int(counts.get('mature', 0)),
            int(counts.get('overripe', 0)),
            int(counts.get('recheck', 0)),
        ]
        self.bar_dist.setOpts(height=heights)

        self.card_throughput.set_value(f'{throughput_spm:.0f} /phút')
        self.card_latency.set_value(f'{infer_ms:.0f} ms')
        stable_sw = sim_snap.get('stable_class_switches') if sim_snap is not None else None
        if stable_sw is not None and switches > 0:
            self.card_switches.set_value(f'{int(stable_sw)}', f'Sau ổn định (thô: {switches})')
            self.tbl_metrics.item(4, 1).setText(f'{int(stable_sw)} (thô: {switches})')
        else:
            self.card_switches.set_value(str(switches))
            self.tbl_metrics.item(4, 1).setText(str(switches))

        self.tbl_metrics.item(2, 1).setText(f'{throughput_spm:.0f} hạt/phút')
        self.tbl_metrics.item(3, 1).setText(f'{(e2e_latency_ms if e2e_latency_ms is not None else infer_ms + 45.0):.0f} ms')

        if sim_snap is not None:
            tot = max(1, int(sim_snap.get('total_sorted', 0)))
            missed = int(sim_snap.get('missed_actuations', 0))
            false_rej = int(sim_snap.get('false_rejections', 0))
            if sim_snap.get('total_sorted', 0) > 0:
                acc = float(sim_snap.get('sorting_accuracy_pct', 0.0))
                self.card_sort_acc.set_value(f'{acc:.1f}%', 'Từ mô phỏng băng tải')
                self.tbl_metrics.item(1, 1).setText(f'{acc:.1f}% (mô phỏng)')
            self.tbl_metrics.item(5, 1).setText(f'{(100.0 * missed / tot):.1f}%')
            self.tbl_metrics.item(6, 1).setText(f'{(100.0 * false_rej / tot):.1f}%')
            dev = sim_snap.get('device', {})
            dev_ok = dev.get('connected', True)
            uptime_pct = dev.get('uptime_pct')
            if uptime_pct is not None:
                self.tbl_metrics.item(7, 1).setText(f'{float(uptime_pct):.1f}%')
            else:
                self.tbl_metrics.item(7, 1).setText('100.0%' if dev_ok else '0.0%')
            rec_sec = sim_snap.get('recovery_time_sec')
            if rec_sec is not None:
                self.tbl_metrics.item(8, 1).setText(f'{float(rec_sec):.1f} s')
