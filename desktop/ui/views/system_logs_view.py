"""Module 8: System Logs — filterable audit log viewer backed by SQLite."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


class SystemLogsView(QWidget):
    filter_changed = Signal(str, str, str)  # (level, category, search)
    export_csv_requested = Signal(str, str, str)  # (path, level, category)
    clear_logs_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        t = QLabel('Nhật ký hệ thống')
        t.setObjectName('PageTitle')
        s = QLabel('Lịch sử nhận diện, điều khiển thiết bị và sự cố (lưu cục bộ trên máy).')
        s.setObjectName('PageSubtitle')
        root.addWidget(t)
        root.addWidget(s)

        bar = QHBoxLayout()
        self.cmb_level = QComboBox()
        for lv in ('ALL', 'INFO', 'WARN', 'ERROR', 'CRITICAL'):
            self.cmb_level.addItem(lv, lv)
        self.cmb_cat = QComboBox()
        for cat in ('ALL', 'SYSTEM', 'VISION', 'AUTOMATION', 'DEVICE', 'SESSION', 'SAFETY', 'CALIBRATION', 'MODEL'):
            self.cmb_cat.addItem(cat, cat)
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText('Tìm theo nội dung log…')
        self.btn_refresh = QPushButton('Làm mới')
        self.btn_export = QPushButton('Xuất CSV')
        self.btn_clear = QPushButton('Xóa nhật ký')
        self.btn_clear.setObjectName('DangerButton')
        bar.addWidget(QLabel('Mức độ:'))
        bar.addWidget(self.cmb_level)
        bar.addWidget(QLabel('Phân hệ:'))
        bar.addWidget(self.cmb_cat)
        bar.addWidget(self.txt_search, 1)
        bar.addWidget(self.btn_refresh)
        bar.addWidget(self.btn_export)
        bar.addWidget(self.btn_clear)
        root.addLayout(bar)

        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(['Thời gian', 'Mức độ', 'Phân hệ', 'Nội dung'])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setAlternatingRowColors(True)
        self.tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.tbl, 1)

        self.cmb_level.currentIndexChanged.connect(self._emit_filter)
        self.cmb_cat.currentIndexChanged.connect(self._emit_filter)
        self.txt_search.textChanged.connect(self._emit_filter)
        self.btn_refresh.clicked.connect(self._emit_filter)
        self.btn_export.clicked.connect(self._on_export)
        self.btn_clear.clicked.connect(self.clear_logs_requested.emit)

    def _emit_filter(self) -> None:
        self.filter_changed.emit(self.cmb_level.currentData(), self.cmb_cat.currentData(), self.txt_search.text().strip())

    def _on_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, 'Xuất CSV nhật ký', 'lotus_system_logs.csv', 'CSV (*.csv)')
        if path:
            self.export_csv_requested.emit(path, self.cmb_level.currentData(), self.cmb_cat.currentData())

    def set_logs(self, logs: list[dict]) -> None:
        self.tbl.setRowCount(len(logs))
        colors = {
            'INFO': QColor('#0369A1'),
            'WARN': QColor('#B45309'),
            'ERROR': QColor('#B91C1C'),
            'CRITICAL': QColor('#991B1B'),
        }
        for r, entry in enumerate(logs):
            lvl = entry.get('level', 'INFO')
            vals = [entry.get('created_at', ''), lvl, entry.get('category', ''), entry.get('message', '')]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c == 1:
                    item.setForeground(colors.get(lvl, QColor('#e6edf3')))
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                elif c == 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl.setItem(r, c, item)
