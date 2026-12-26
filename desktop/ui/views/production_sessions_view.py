"""Module 2: Production Sessions — manage lots, batch tracking, seed logs, and exports."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from desktop.ui.components.lot_dialogs import CLASS_LABELS_VI, MODE_LABELS_VI, STATUS_LABELS_VI
from desktop.ui.components.metric_card import MetricCard
from desktop.ui.theme import PALETTE


class ProductionSessionsView(QWidget):
    create_session_requested = Signal(str, str, str)  # (name, operator, notes)
    resume_session_requested = Signal(int)
    view_summary_requested = Signal(int)
    close_session_requested = Signal(int)
    delete_session_requested = Signal(int)
    session_selected = Signal(int)
    export_csv_requested = Signal(int, str)
    export_json_requested = Signal(int, str)
    refresh_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._selected_id: int | None = None
        self._sessions_by_id: dict[int, dict] = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        t = QLabel('Lô sản xuất')
        t.setObjectName('PageTitle')
        s = QLabel('Quản lý phiên phân loại, tra cứu từng hạt và xuất báo cáo CSV/JSON.')
        s.setObjectName('PageSubtitle')
        tbox.addWidget(t)
        tbox.addWidget(s)
        hdr.addLayout(tbox, 1)
        self.btn_refresh = QPushButton('Làm mới')
        hdr.addWidget(self.btn_refresh)
        root.addLayout(hdr)

        # Create session bar
        create_box = QGroupBox('Tạo phiên phân loại mới')
        form_row = QHBoxLayout(create_box)
        self.txt_name = QLineEdit()
        self.txt_name.setPlaceholderText('Tên lô (vd: Lô hạt sen Đồng Tháp #01)')
        self.txt_operator = QLineEdit()
        self.txt_operator.setPlaceholderText('Người vận hành')
        self.txt_operator.setMaximumWidth(180)
        self.txt_notes = QLineEdit()
        self.txt_notes.setPlaceholderText('Ghi chú nguồn hạt / độ ẩm…')
        self.btn_create = QPushButton('Mở phiên mới')
        self.btn_create.setObjectName('PrimaryButton')
        form_row.addWidget(self.txt_name, 2)
        form_row.addWidget(self.txt_operator, 1)
        form_row.addWidget(self.txt_notes, 2)
        form_row.addWidget(self.btn_create)
        root.addWidget(create_box)

        # Active summary row
        kpi = QHBoxLayout()
        kpi.setSpacing(10)
        self.card_active = MetricCard('Phiên đang mở', 'Chưa có', 'Tự động tạo khi bắt đầu', PALETTE['accent'])
        self.card_count = MetricCard('Tổng số phiên', '0', 'Lưu cục bộ trên máy', PALETTE['info'])
        self.card_seeds = MetricCard('Tổng hạt đã ghi nhận', '0', 'Tất cả phiên', PALETTE['immature'])
        kpi.addWidget(self.card_active, 2)
        kpi.addWidget(self.card_count, 1)
        kpi.addWidget(self.card_seeds, 1)
        root.addLayout(kpi)

        # Splitter: Sessions list | Seed events detail
        splitter = QSplitter(Qt.Orientation.Vertical)

        top_wrap = QWidget()
        top_lay = QVBoxLayout(top_wrap)
        top_lay.setContentsMargins(0, 0, 0, 0)
        btn_row = QHBoxLayout()
        lbl_s = QLabel('Danh sách lô sản xuất')
        lbl_s.setStyleSheet('font-size: 13px; font-weight: 600; color: #374151;')
        btn_row.addWidget(lbl_s)
        btn_row.addStretch(1)
        self.btn_resume_sess = QPushButton('Tiếp tục phiên')
        self.btn_summary = QPushButton('Xem phiếu lô')
        self.btn_close_sess = QPushButton('Chốt phiên')
        self.btn_export_csv = QPushButton('Xuất CSV')
        self.btn_export_json = QPushButton('Xuất JSON')
        self.btn_delete = QPushButton('Xóa')
        self.btn_delete.setObjectName('DangerButton')
        self._row_action_buttons = (
            self.btn_resume_sess,
            self.btn_summary,
            self.btn_close_sess,
            self.btn_export_csv,
            self.btn_export_json,
            self.btn_delete,
        )
        for b in self._row_action_buttons:
            b.setEnabled(False)
            btn_row.addWidget(b)
        top_lay.addLayout(btn_row)

        self.tbl_sessions = QTableWidget(0, 11)
        self.tbl_sessions.setHorizontalHeaderLabels([
            'ID', 'Mã lô', 'Tên phiên', 'Chế độ', 'Trạng thái',
            'Bắt đầu', 'Thời gian (s)', 'Tươi', 'Già', 'Đen', 'Recheck / Tổng',
        ])
        self.tbl_sessions.verticalHeader().setVisible(False)
        self.tbl_sessions.setAlternatingRowColors(True)
        self.tbl_sessions.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_sessions.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_sessions.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        top_lay.addWidget(self.tbl_sessions)
        splitter.addWidget(top_wrap)

        bot_wrap = QWidget()
        bot_lay = QVBoxLayout(bot_wrap)
        bot_lay.setContentsMargins(0, 6, 0, 0)
        self.lbl_events = QLabel('NHẬT KÝ TỪNG HẠT TRONG PHIÊN ĐANG CHỌN')
        self.lbl_events.setObjectName('SectionLabel')
        bot_lay.addWidget(self.lbl_events)

        self.tbl_events = QTableWidget(0, 9)
        self.tbl_events.setHorizontalHeaderLabels([
            'Track ID', 'Dự đoán AI', 'Quyết định cuối', 'Vote Share',
            'Mean Conf', 'Số frame', 'GT (nếu mô phỏng)', 'Khay đích', 'Thời điểm',
        ])
        self.tbl_events.verticalHeader().setVisible(False)
        self.tbl_events.setAlternatingRowColors(True)
        self.tbl_events.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_events.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        bot_lay.addWidget(self.tbl_events)
        splitter.addWidget(bot_wrap)
        splitter.setSizes([300, 220])
        root.addWidget(splitter, 1)

        # Signals
        self.btn_create.clicked.connect(self._on_create)
        self.btn_refresh.clicked.connect(self.refresh_requested.emit)
        self.tbl_sessions.itemSelectionChanged.connect(self._on_selection_changed)
        self.btn_resume_sess.clicked.connect(self._on_resume)
        self.btn_summary.clicked.connect(self._on_summary)
        self.btn_close_sess.clicked.connect(self._on_close)
        self.btn_delete.clicked.connect(self._on_delete)
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        self.btn_export_json.clicked.connect(self._on_export_json)

    def _on_create(self) -> None:
        name = self.txt_name.text().strip() or 'Phiên phân loại mới'
        op = self.txt_operator.text().strip()
        notes = self.txt_notes.text().strip()
        self.create_session_requested.emit(name, op, notes)
        self.txt_name.clear()
        self.txt_notes.clear()

    def _on_selection_changed(self) -> None:
        rows = self.tbl_sessions.selectionModel().selectedRows()
        if not rows:
            self._selected_id = None
            for b in self._row_action_buttons:
                b.setEnabled(False)
            return
        sid = int(self.tbl_sessions.item(rows[0].row(), 0).text())
        self._selected_id = sid
        sess = self._sessions_by_id.get(sid, {})
        is_completed = sess.get('status') == 'completed'
        for b in self._row_action_buttons:
            b.setEnabled(True)
        self.btn_close_sess.setEnabled(not is_completed)
        self.session_selected.emit(sid)

    def _on_resume(self) -> None:
        if self._selected_id is not None:
            self.resume_session_requested.emit(self._selected_id)

    def _on_summary(self) -> None:
        if self._selected_id is not None:
            self.view_summary_requested.emit(self._selected_id)

    def _on_close(self) -> None:
        if self._selected_id is not None:
            self.close_session_requested.emit(self._selected_id)

    def _on_delete(self) -> None:
        if self._selected_id is None:
            return
        resp = QMessageBox.question(
            self,
            'Xóa phiên',
            f'Bạn có chắc muốn xóa phiên #{self._selected_id} và toàn bộ dữ liệu liên quan?',
        )
        if resp == QMessageBox.StandardButton.Yes:
            self.delete_session_requested.emit(self._selected_id)

    def _on_export_csv(self) -> None:
        if self._selected_id is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Xuất CSV phiên', f'session_{self._selected_id}.csv', 'CSV (*.csv)')
        if path:
            self.export_csv_requested.emit(self._selected_id, path)

    def _on_export_json(self) -> None:
        if self._selected_id is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, 'Xuất JSON phiên', f'session_{self._selected_id}.json', 'JSON (*.json)')
        if path:
            self.export_json_requested.emit(self._selected_id, path)

    def set_sessions(self, sessions: list[dict], active_session_id: int | None) -> None:
        self._sessions_by_id = {int(s['id']): s for s in sessions}
        self.tbl_sessions.setRowCount(len(sessions))
        total_seeds = 0
        active_label = 'Chưa có'
        active_sub = 'Nhấn "Mở phiên mới"'
        for row_idx, s in enumerate(sessions):
            total_seeds += int(s.get('total_count', 0))
            if s.get('id') == active_session_id:
                active_label = s.get('code', f"#{s['id']}")
                active_sub = f"{s.get('name', '')} ({s.get('total_count', 0)} hạt)"
            mode_vi = MODE_LABELS_VI.get(str(s.get('mode', '')), str(s.get('mode', '')))
            status_vi = STATUS_LABELS_VI.get(str(s.get('status', '')), str(s.get('status', '')))
            vals = [
                str(s['id']),
                s.get('code', ''),
                s.get('name', ''),
                mode_vi,
                '● ' + status_vi,
                s.get('started_at', ''),
                f"{float(s.get('duration_sec', 0)):.1f}",
                str(s.get('immature_count', 0)),
                str(s.get('mature_count', 0)),
                str(s.get('overripe_count', 0)),
                f"{s.get('recheck_count', 0)} / {s.get('total_count', 0)}",
            ]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                if col in (0, 6, 7, 8, 9, 10):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_sessions.setItem(row_idx, col, item)
        self.card_active.set_value(active_label, active_sub)
        self.card_count.set_value(str(len(sessions)))
        self.card_seeds.set_value(str(total_seeds))

    def set_seed_events(self, events: list[dict], session_id: int) -> None:
        self.lbl_events.setText(f'NHẬT KÝ TỪNG HẠT TRONG PHIÊN #{session_id} ({len(events)} bản ghi gần nhất)')
        self.tbl_events.setRowCount(len(events))
        for r, ev in enumerate(events):
            pred = str(ev.get('predicted_class', ''))
            dec = str(ev.get('final_decision', ''))
            gt = ev.get('ground_truth_class')
            tray = ev.get('routed_tray')
            vals = [
                str(ev.get('track_id', '—')),
                CLASS_LABELS_VI.get(pred, pred),
                CLASS_LABELS_VI.get(dec, dec),
                f"{float(ev.get('vote_share', 0)):.2f}",
                f"{float(ev.get('mean_conf', 0)):.2f}",
                str(ev.get('frames_seen', 0)),
                CLASS_LABELS_VI.get(str(gt), str(gt)) if gt else '—',
                CLASS_LABELS_VI.get(str(tray), str(tray)) if tray else '—',
                ev.get('created_at', ''),
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_events.setItem(r, c, item)
