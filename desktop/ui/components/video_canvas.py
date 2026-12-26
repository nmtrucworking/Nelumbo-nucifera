"""Clean aspect-preserving video/image canvas with subtle empty-state guidance."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget


class VideoCanvas(QWidget):
    counting_line_changed = Signal(list)
    roi_changed = Signal(list)

    def __init__(
        self,
        placeholder: str = 'Sẵn sàng kiểm tra',
        hint: str = 'Chọn nguồn hình ảnh ở thanh trên rồi nhấn "Bắt đầu".',
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.placeholder = placeholder
        self.hint = hint
        self._pixmap: QPixmap | None = None
        self._draw_rect = QRectF()
        self.interaction_mode: str = 'none'
        self.counting_line_norm: list[list[float]] | None = None
        self.roi_norm: list[float] | None = None
        self.show_overlays = False
        self._drag_start: QPointF | None = None
        self._drag_curr: QPointF | None = None
        self.setMinimumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame_bgr(self, frame_bgr: np.ndarray | None) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            self._pixmap = None
            self.update()
            return
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def clear_frame(self) -> None:
        self._pixmap = None
        self.update()

    def _widget_to_norm(self, pt: QPointF) -> tuple[float, float] | None:
        if self._draw_rect.width() <= 1 or self._draw_rect.height() <= 1:
            return None
        nx = (pt.x() - self._draw_rect.left()) / self._draw_rect.width()
        ny = (pt.y() - self._draw_rect.top()) / self._draw_rect.height()
        return (max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))

    def _norm_to_widget(self, nx: float, ny: float) -> QPointF:
        return QPointF(
            self._draw_rect.left() + nx * self._draw_rect.width(),
            self._draw_rect.top() + ny * self._draw_rect.height(),
        )

    def mousePressEvent(self, event) -> None:
        if self.interaction_mode in {'line', 'roi'} and event.button() == Qt.MouseButton.LeftButton:
            norm = self._widget_to_norm(event.position())
            if norm is not None:
                self._drag_start = QPointF(*norm)
                self._drag_curr = QPointF(*norm)
                self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None:
            norm = self._widget_to_norm(event.position())
            if norm is not None:
                self._drag_curr = QPointF(*norm)
                self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_start is not None and self._drag_curr is not None:
            x1, y1 = self._drag_start.x(), self._drag_start.y()
            x2, y2 = self._drag_curr.x(), self._drag_curr.y()
            if self.interaction_mode == 'line' and (abs(x2 - x1) + abs(y2 - y1) > 0.02):
                line = [[round(x1, 4), round(y1, 4)], [round(x2, 4), round(y2, 4)]]
                self.counting_line_norm = line
                self.counting_line_changed.emit(line)
            elif self.interaction_mode == 'roi' and (abs(x2 - x1) > 0.04 and abs(y2 - y1) > 0.04):
                roi = [round(min(x1, x2), 4), round(min(y1, y2), 4), round(max(x1, x2), 4), round(max(y1, y2), 4)]
                self.roi_norm = roi
                self.roi_changed.emit(roi)
            self._drag_start = None
            self._drag_curr = None
            self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setBrush(QColor('#FFFFFF' if self._pixmap is None else '#1C1F24'))
        painter.setPen(QPen(QColor('#E1E5EB'), 1))
        painter.drawRoundedRect(rect, 10, 10)

        if self._pixmap is None or self._pixmap.isNull():
            cx = rect.center().x()
            cy = rect.center().y()
            # Minimal viewfinder mark
            painter.setPen(QPen(QColor('#CBD2DC'), 2))
            m = 22
            s = 8
            for dx, dy in ((-m, -m), (m, -m), (-m, m), (m, m)):
                sx = -1 if dx > 0 else 1
                sy = -1 if dy > 0 else 1
                painter.drawLine(QPointF(cx + dx, cy - 36 + dy), QPointF(cx + dx + sx * s, cy - 36 + dy))
                painter.drawLine(QPointF(cx + dx, cy - 36 + dy), QPointF(cx + dx, cy - 36 + dy + sy * s))

            painter.setPen(QColor('#1F2937'))
            f1 = QFont()
            f1.setPointSize(14)
            f1.setWeight(QFont.Weight.DemiBold)
            painter.setFont(f1)
            painter.drawText(QRectF(rect.left() + 24, cy - 6, rect.width() - 48, 28), Qt.AlignmentFlag.AlignCenter, self.placeholder)

            painter.setPen(QColor('#6B7280'))
            f2 = QFont()
            f2.setPointSize(12)
            painter.setFont(f2)
            painter.drawText(
                QRectF(rect.left() + 40, cy + 24, rect.width() - 80, 78),
                Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap,
                self.hint,
            )
            self._draw_rect = QRectF()
            return

        inner = rect.adjusted(1, 1, -1, -1)
        scaled = self._pixmap.scaled(
            inner.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        dx = inner.left() + (inner.width() - scaled.width()) / 2.0
        dy = inner.top() + (inner.height() - scaled.height()) / 2.0
        self._draw_rect = QRectF(dx, dy, scaled.width(), scaled.height())
        painter.drawPixmap(self._draw_rect.toRect(), scaled)

        if self.show_overlays:
            if self.roi_norm and len(self.roi_norm) == 4:
                p1 = self._norm_to_widget(self.roi_norm[0], self.roi_norm[1])
                p2 = self._norm_to_widget(self.roi_norm[2], self.roi_norm[3])
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor('#0F5C4D'), 2, Qt.PenStyle.DashLine))
                painter.drawRect(QRectF(p1, p2))
                painter.setPen(QColor('#0F5C4D'))
                painter.drawText(p1 + QPointF(8, 18), 'Vùng nhận diện')

            if self.counting_line_norm and len(self.counting_line_norm) == 2:
                p1 = self._norm_to_widget(*self.counting_line_norm[0])
                p2 = self._norm_to_widget(*self.counting_line_norm[1])
                painter.setPen(QPen(QColor('#D97706'), 3))
                painter.drawLine(p1, p2)
                painter.setBrush(QColor('#D97706'))
                painter.drawEllipse(p1, 5, 5)
                painter.drawEllipse(p2, 5, 5)
                painter.drawText(p1 + QPointF(8, -8), 'Đường đếm')

        if self._drag_start is not None and self._drag_curr is not None:
            p1 = self._norm_to_widget(self._drag_start.x(), self._drag_start.y())
            p2 = self._norm_to_widget(self._drag_curr.x(), self._drag_curr.y())
            if self.interaction_mode == 'line':
                painter.setPen(QPen(QColor('#F59E0B'), 2, Qt.PenStyle.DashLine))
                painter.drawLine(p1, p2)
            elif self.interaction_mode == 'roi':
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor('#0F5C4D'), 2, Qt.PenStyle.DashLine))
                painter.drawRect(QRectF(p1, p2))
