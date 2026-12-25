"""Clean, flat KPI MetricCard without neon stripes."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout


class MetricCard(QFrame):
    def __init__(
        self,
        title: str,
        value: str = '0',
        subtitle: str = '',
        accent_color: str = '#111827',
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName('MetricCard')
        self.setMinimumWidth(118)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(3)

        top = QHBoxLayout()
        top.setSpacing(6)
        self._dot = QFrame()
        self._dot.setFixedSize(8, 8)
        self._dot.setStyleSheet(f'background-color: {accent_color}; border-radius: 4px; border: none;')
        top.addWidget(self._dot)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet('font-size: 12px; font-weight: 500; color: #6B7280;')
        top.addWidget(self.title_label, 1)
        layout.addLayout(top)

        self.value_label = QLabel(value)
        self.value_label.setStyleSheet('font-size: 23px; font-weight: 700; color: #111827;')
        self.value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.value_label)

        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setStyleSheet('font-size: 11px; color: #6B7280;')
        self.subtitle_label.setVisible(bool(subtitle))
        layout.addWidget(self.subtitle_label)

    def set_value(self, value: str, subtitle: str | None = None) -> None:
        self.value_label.setText(str(value))
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)
            self.subtitle_label.setVisible(bool(subtitle))
