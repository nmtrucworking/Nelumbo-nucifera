"""Operator dialogs for starting a new production lot and reviewing a finalized batch report."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from desktop.ui.theme import PALETTE

CLASS_LABELS_VI = {
    'immature': 'Hạt tươi',
    'mature': 'Hạt già',
    'overripe': 'Hạt đen',
    'recheck': 'Cần xem lại',
}

MODE_LABELS_VI = {
    'inspection': 'Chỉ kiểm tra (QC)',
    'simulation': 'Mô phỏng phân loại',
    'sorting': 'Phân loại tự động (phần cứng)',
}

STATUS_LABELS_VI = {
    'active': 'Đang chạy',
    'completed': 'Hoàn tất',
    'interrupted': 'Tạm ngắt',
}


def format_duration_mmss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f'{h:02d}:{m:02d}:{s:02d}'
    return f'{m:02d}:{s:02d}'


class NewLotDialog(QDialog):
    """Quick 1-step operator dialog to open a new production batch."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle('Mở lô sản xuất mới')
        self.setMinimumWidth(420)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        hdr = QLabel('Tạo lô kiểm tra / phân loại mới')
        hdr.setStyleSheet('font-size: 16px; font-weight: 700; color: #111827;')
        sub = QLabel('Phiên đang mở trước đó (nếu có) sẽ được tự động chốt và lưu vào lịch sử.')
        sub.setWordWrap(True)
        sub.setStyleSheet('font-size: 12px; color: #6B7280;')
        lay.addWidget(hdr)
        lay.addWidget(sub)

        form = QFormLayout()
        form.setVerticalSpacing(8)
        self.txt_name = QLineEdit(f'Lô hạt sen {datetime.now():%d/%m %H:%M}')
        self.txt_operator = QLineEdit()
        self.txt_operator.setPlaceholderText('Tên người vận hành (tùy chọn)')
        self.txt_notes = QLineEdit()
        self.txt_notes.setPlaceholderText('Nguồn hạt, độ ẩm, ghi chú ca làm…')
        form.addRow('Tên lô:', self.txt_name)
        form.addRow('Người vận hành:', self.txt_operator)
        form.addRow('Ghi chú:', self.txt_notes)
        lay.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.btn_cancel = QPushButton('Hủy')
        self.btn_ok = QPushButton('Mở lô mới')
        self.btn_ok.setObjectName('PrimaryButton')
        self.btn_ok.setDefault(True)
        btns.addWidget(self.btn_cancel)
        btns.addWidget(self.btn_ok)
        lay.addLayout(btns)

        self.btn_cancel.clicked.connect(self.reject)
        self.btn_ok.clicked.connect(self.accept)

    def get_values(self) -> tuple[str, str, str]:
        return (
            self.txt_name.text().strip() or f'Lô hạt sen {datetime.now():%d/%m %H:%M}',
            self.txt_operator.text().strip(),
            self.txt_notes.text().strip(),
        )


class LotSummaryDialog(QDialog):
    """Production batch completion certificate with grade ratios & 1-click export."""

    def __init__(
        self,
        session: dict[str, Any],
        on_export_csv=None,
        on_export_json=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._on_export_csv = on_export_csv
        self._on_export_json = on_export_json
        self.setWindowTitle(f"Phiếu kết quả lô — {session.get('code', '')}")
        self.setMinimumWidth(470)

        imm = int(session.get('immature_count', 0) or 0)
        mat = int(session.get('mature_count', 0) or 0)
        ovr = int(session.get('overripe_count', 0) or 0)
        rec = int(session.get('recheck_count', 0) or 0)
        tot = int(session.get('total_count', imm + mat + ovr + rec) or 0)
        denom = max(1, tot)
        dur = float(session.get('duration_sec', 0.0) or 0.0)
        spm = (tot / max(dur / 60.0, 1.0 / 60.0)) if tot > 0 else 0.0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(12)

        title = QLabel(f"Phiếu tổng kết lô: {session.get('name', '')}")
        title.setStyleSheet('font-size: 16px; font-weight: 700; color: #111827;')
        code_lbl = QLabel(
            f"Mã lô: {session.get('code', '')}  ·  "
            f"Chế độ: {MODE_LABELS_VI.get(str(session.get('mode', '')), session.get('mode', ''))}  ·  "
            f"Trạng thái: {STATUS_LABELS_VI.get(str(session.get('status', '')), session.get('status', ''))}"
        )
        code_lbl.setWordWrap(True)
        code_lbl.setStyleSheet('font-size: 12px; color: #6B7280;')
        lay.addWidget(title)
        lay.addWidget(code_lbl)

        # Summary metric strip
        card = QFrame()
        card.setObjectName('Surface')
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.setSpacing(8)

        top_row = QHBoxLayout()
        lbl_tot = QLabel(f'Tổng số hạt: {tot}')
        lbl_tot.setStyleSheet('font-size: 18px; font-weight: 700; color: #0F5C4D;')
        lbl_meta = QLabel(f'Thời lượng: {format_duration_mmss(dur)}  ·  Năng suất: {spm:.0f} hạt/phút')
        lbl_meta.setStyleSheet('font-size: 12px; color: #4B5563;')
        top_row.addWidget(lbl_tot)
        top_row.addStretch(1)
        top_row.addWidget(lbl_meta)
        cl.addLayout(top_row)

        div = QFrame()
        div.setObjectName('Divider')
        cl.addWidget(div)

        for label, count, color in (
            ('Hạt tươi (immature)', imm, PALETTE['immature']),
            ('Hạt già (mature)', mat, PALETTE['mature']),
            ('Hạt đen (overripe)', ovr, PALETTE['overripe']),
            ('Cần kiểm tra lại (recheck)', rec, PALETTE['recheck']),
        ):
            r = QHBoxLayout()
            dot = QFrame()
            dot.setFixedSize(9, 9)
            dot.setStyleSheet(f'background-color: {color}; border-radius: 4px; border: none;')
            l_name = QLabel(label)
            l_name.setStyleSheet('font-size: 13px; color: #374151; font-weight: 500;')
            pct = (100.0 * count / denom) if tot else 0.0
            l_val = QLabel(f'{count} hạt ({pct:.1f}%)')
            l_val.setStyleSheet('font-size: 13px; font-weight: 700; color: #111827;')
            r.addWidget(dot)
            r.addWidget(l_name, 1)
            r.addWidget(l_val)
            cl.addLayout(r)

        if session.get('operator') or session.get('notes'):
            div2 = QFrame()
            div2.setObjectName('Divider')
            cl.addWidget(div2)
            extra = QLabel(
                f"Người vận hành: {session.get('operator') or '—'}   ·   "
                f"Ghi chú: {session.get('notes') or '—'}"
            )
            extra.setWordWrap(True)
            extra.setStyleSheet('font-size: 12px; color: #4B5563;')
            cl.addWidget(extra)

        lay.addWidget(card)

        self.lbl_export_status = QLabel('')
        self.lbl_export_status.setStyleSheet('font-size: 12px; color: #0F5C4D; font-weight: 500;')
        self.lbl_export_status.setVisible(False)
        lay.addWidget(self.lbl_export_status)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_csv = QPushButton('Xuất CSV…')
        self.btn_json = QPushButton('Xuất JSON…')
        self.btn_close = QPushButton('Đóng')
        self.btn_close.setObjectName('PrimaryButton')
        self.btn_close.setDefault(True)
        if on_export_csv:
            btns.addWidget(self.btn_csv)
        if on_export_json:
            btns.addWidget(self.btn_json)
        btns.addStretch(1)
        btns.addWidget(self.btn_close)
        lay.addLayout(btns)

        self.btn_csv.clicked.connect(self._export_csv)
        self.btn_json.clicked.connect(self._export_json)
        self.btn_close.clicked.connect(self.accept)

    def _export_csv(self) -> None:
        sid = int(self._session['id'])
        code = self._session.get('code', f'session_{sid}')
        path, _ = QFileDialog.getSaveFileName(self, 'Xuất CSV lô sản xuất', f'{code}.csv', 'CSV (*.csv)')
        if path and self._on_export_csv:
            self._on_export_csv(sid, path)
            self.lbl_export_status.setText(f'✓ Đã xuất CSV: {path}')
            self.lbl_export_status.setVisible(True)

    def _export_json(self) -> None:
        sid = int(self._session['id'])
        code = self._session.get('code', f'session_{sid}')
        path, _ = QFileDialog.getSaveFileName(self, 'Xuất JSON lô sản xuất', f'{code}.json', 'JSON (*.json)')
        if path and self._on_export_json:
            self._on_export_json(sid, path)
            self.lbl_export_status.setText(f'✓ Đã xuất JSON: {path}')
            self.lbl_export_status.setVisible(True)
