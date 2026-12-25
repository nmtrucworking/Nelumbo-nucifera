"""Kiểm tra trực tiếp — Clean, operator-friendly primary workspace."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from desktop.ui.components.video_canvas import VideoCanvas
from desktop.ui.theme import PALETTE


class _ClassCountRow(QWidget):
    def __init__(self, label: str, color: str, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(8)
        dot = QFrame()
        dot.setFixedSize(9, 9)
        dot.setStyleSheet(f'background-color: {color}; border-radius: 4px; border: none;')
        name = QLabel(label)
        name.setStyleSheet('font-size: 13px; color: #374151; font-weight: 500;')
        self.lbl_count = QLabel('0')
        self.lbl_count.setStyleSheet('font-size: 14px; font-weight: 700; color: #111827;')
        self.lbl_pct = QLabel('0%')
        self.lbl_pct.setStyleSheet('font-size: 12px; color: #6B7280; min-width: 38px;')
        self.lbl_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(dot)
        top.addWidget(name, 1)
        top.addWidget(self.lbl_count)
        top.addWidget(self.lbl_pct)
        lay.addLayout(top)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setStyleSheet(
            f'QProgressBar {{ background: #EEF0F4; border-radius: 3px; border: none; }}'
            f'QProgressBar::chunk {{ background: {color}; border-radius: 3px; }}'
        )
        lay.addWidget(self.bar)

    def set_data(self, count: int, pct: float) -> None:
        self.lbl_count.setText(str(count))
        self.lbl_pct.setText(f'{pct:.0f}%')
        self.bar.setValue(int(round(max(0.0, min(100.0, pct)))))


class LiveInspectionView(QWidget):
    start_requested = Signal()
    pause_toggled = Signal(bool)
    stop_requested = Signal()
    reset_counts_requested = Signal()
    snapshot_requested = Signal()
    source_changed = Signal(dict)
    overlay_options_changed = Signal(bool, bool)
    sim_ai_toggled = Signal(bool)

    def __init__(self, default_video: str = '', parent=None) -> None:
        super().__init__(parent)
        self._paused = False
        self._source_type = 'video'
        self._video_path = default_video

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        # ---- Header ----
        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        tbox.setSpacing(2)
        title = QLabel('Kiểm tra trực tiếp')
        title.setObjectName('PageTitle')
        sub = QLabel('Chọn nguồn hình ảnh, nhấn Bắt đầu để nhận diện và đếm tự động từng hạt sen.')
        sub.setObjectName('PageSubtitle')
        tbox.addWidget(title)
        tbox.addWidget(sub)
        hdr.addLayout(tbox, 1)

        self.btn_start = QPushButton('Bắt đầu')
        self.btn_start.setObjectName('PrimaryButton')
        self.btn_start.setMinimumWidth(104)
        self.btn_pause = QPushButton('Tạm dừng')
        self.btn_pause.setEnabled(False)
        self.btn_stop = QPushButton('Dừng')
        self.btn_stop.setObjectName('DangerButton')
        self.btn_stop.setEnabled(False)
        hdr.addWidget(self.btn_start)
        hdr.addWidget(self.btn_pause)
        hdr.addWidget(self.btn_stop)
        root.addLayout(hdr)

        # ---- Clean Source Bar ----
        bar = QFrame()
        bar.setObjectName('ControlBar')
        blay = QHBoxLayout(bar)
        blay.setContentsMargins(12, 8, 12, 8)
        blay.setSpacing(12)

        lbl_src = QLabel('Nguồn:')
        lbl_src.setStyleSheet('font-weight: 600; color: #374151;')
        blay.addWidget(lbl_src)

        seg_wrap = QFrame()
        seg_wrap.setObjectName('SegmentedWrap')
        seg_lay = QHBoxLayout(seg_wrap)
        seg_lay.setContentsMargins(3, 3, 3, 3)
        seg_lay.setSpacing(2)
        self._seg_group = QButtonGroup(self)
        self._seg_group.setExclusive(True)
        self.btn_src_video = QPushButton('Video thực tế')
        self.btn_src_camera = QPushButton('Camera')
        self.btn_src_sim = QPushButton('Mô phỏng hạt thật')
        for idx, (b, key) in enumerate((
            (self.btn_src_video, 'video'),
            (self.btn_src_camera, 'camera'),
            (self.btn_src_sim, 'simulation'),
        )):
            b.setObjectName('SegButton')
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self._seg_group.addButton(b, idx)
            b.setProperty('source_key', key)
            seg_lay.addWidget(b)
        blay.addWidget(seg_wrap)

        # Dynamic source detail controls
        self.w_video = QWidget()
        vl = QHBoxLayout(self.w_video)
        vl.setContentsMargins(4, 0, 12, 0)
        vl.setSpacing(10)
        self.lbl_video_name = QLabel(Path(default_video).name if default_video else 'Chưa chọn video')
        self.lbl_video_name.setStyleSheet('color: #374151; font-size: 12px; padding: 0 2px;')
        self.btn_browse_vid = QPushButton('Đổi video…')
        self.btn_browse_vid.setFixedHeight(30)
        self.chk_loop = QCheckBox('Lặp lại')
        self.chk_loop.setChecked(True)
        self.chk_loop.setMinimumWidth(78)
        vl.addWidget(self.lbl_video_name)
        vl.addWidget(self.btn_browse_vid)
        vl.addWidget(self.chk_loop)
        blay.addWidget(self.w_video)

        self.w_camera = QWidget()
        cl = QHBoxLayout(self.w_camera)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(6)
        cl.addWidget(QLabel('Cổng camera:'))
        self.spin_cam = QSpinBox()
        self.spin_cam.setRange(0, 8)
        self.spin_cam.setFixedWidth(58)
        cl.addWidget(self.spin_cam)
        blay.addWidget(self.w_camera)

        self.w_sim = QWidget()
        sl = QHBoxLayout(self.w_sim)
        sl.setContentsMargins(0, 0, 0, 0)
        self.chk_sim_ai = QCheckBox('Chạy model YOLO11n thật lên ảnh băng tải')
        self.chk_sim_ai.setChecked(True)
        sl.addWidget(self.chk_sim_ai)
        blay.addWidget(self.w_sim)

        blay.addStretch(1)
        root.addWidget(bar)

        # ---- Main Workspace: Canvas + Clean Result Card ----
        body = QHBoxLayout()
        body.setSpacing(14)

        self.canvas = VideoCanvas(
            'Sẵn sàng kiểm tra hạt sen',
            '1. Chọn nguồn ở thanh trên (Video thực tế, Camera hoặc Mô phỏng hạt thật)\n'
            '2. Nhấn "Bắt đầu" để AI nhận diện, theo dõi và đếm tự động',
        )
        body.addWidget(self.canvas, 1)

        panel = QFrame()
        panel.setObjectName('Surface')
        panel.setFixedWidth(292)
        play = QVBoxLayout(panel)
        play.setContentsMargins(18, 18, 18, 16)
        play.setSpacing(10)

        lbl_sum = QLabel('Kết quả đếm')
        lbl_sum.setStyleSheet('font-size: 12px; font-weight: 600; color: #6B7280;')
        play.addWidget(lbl_sum)

        self.lbl_total = QLabel('0')
        self.lbl_total.setStyleSheet('font-size: 40px; font-weight: 700; color: #111827;')
        play.addWidget(self.lbl_total)

        self.lbl_total_sub = QLabel('Tổng số hạt duy nhất qua vạch')
        self.lbl_total_sub.setStyleSheet('font-size: 12px; color: #6B7280;')
        play.addWidget(self.lbl_total_sub)

        play.addWidget(self._divider())

        self.row_imm = _ClassCountRow('Hạt tươi', PALETTE['immature'])
        self.row_mat = _ClassCountRow('Hạt già', PALETTE['mature'])
        self.row_ovr = _ClassCountRow('Hạt đen', PALETTE['overripe'])
        self.row_rec = _ClassCountRow('Cần kiểm tra lại', PALETTE['recheck'])
        for r in (self.row_imm, self.row_mat, self.row_ovr, self.row_rec):
            play.addWidget(r)

        play.addWidget(self._divider())

        meta_row = QHBoxLayout()
        self.lbl_fps = QLabel('Tốc độ: —')
        self.lbl_fps.setStyleSheet('font-size: 12px; color: #4B5563;')
        self.lbl_infer = QLabel('Độ trễ: —')
        self.lbl_infer.setStyleSheet('font-size: 12px; color: #4B5563;')
        meta_row.addWidget(self.lbl_fps)
        meta_row.addStretch(1)
        meta_row.addWidget(self.lbl_infer)
        play.addLayout(meta_row)

        self.lbl_model = QLabel('Mô hình AI: Đang khởi tạo…')
        self.lbl_model.setWordWrap(True)
        self.lbl_model.setStyleSheet('font-size: 12px; color: #0F5C4D; font-weight: 500;')
        play.addWidget(self.lbl_model)

        self.lbl_state = QLabel('Trạng thái: Sẵn sàng')
        self.lbl_state.setWordWrap(True)
        self.lbl_state.setStyleSheet('font-size: 11px; color: #6B7280;')
        play.addWidget(self.lbl_state)

        play.addStretch(1)

        self.chk_trails = QCheckBox('Hiện đường đi của hạt')
        self.chk_roi = QCheckBox('Hiện khung vùng nhận diện')
        play.addWidget(self.chk_trails)
        play.addWidget(self.chk_roi)

        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_snapshot = QPushButton('Chụp ảnh')
        self.btn_reset = QPushButton('Đặt lại số đếm')
        act_row.addWidget(self.btn_snapshot)
        act_row.addWidget(self.btn_reset)
        play.addLayout(act_row)

        body.addWidget(panel)
        root.addLayout(body, 1)

        # Wire signals
        self.btn_start.clicked.connect(self.start_requested.emit)
        self.btn_pause.clicked.connect(self._on_pause_clicked)
        self.btn_stop.clicked.connect(self.stop_requested.emit)
        self.btn_snapshot.clicked.connect(self.snapshot_requested.emit)
        self.btn_reset.clicked.connect(self.reset_counts_requested.emit)
        self.btn_browse_vid.clicked.connect(self._browse_video)
        self._seg_group.buttonClicked.connect(self._on_seg_clicked)
        self.spin_cam.valueChanged.connect(self._emit_source)
        self.chk_loop.toggled.connect(self._emit_source)
        self.chk_trails.toggled.connect(self._emit_overlay)
        self.chk_roi.toggled.connect(self._emit_overlay)
        self.chk_sim_ai.toggled.connect(self.sim_ai_toggled.emit)

        self._apply_source_visibility('video')

    @staticmethod
    def _divider() -> QFrame:
        d = QFrame()
        d.setObjectName('Divider')
        return d

    def _on_seg_clicked(self, button: QPushButton) -> None:
        key = button.property('source_key')
        self._source_type = key
        self._apply_source_visibility(key)
        self._emit_source()

    def _apply_source_visibility(self, key: str) -> None:
        self.btn_src_video.setChecked(key == 'video')
        self.btn_src_camera.setChecked(key == 'camera')
        self.btn_src_sim.setChecked(key == 'simulation')
        self.w_video.setVisible(key == 'video')
        self.w_camera.setVisible(key == 'camera')
        self.w_sim.setVisible(key == 'simulation')

    def _on_pause_clicked(self) -> None:
        self._paused = not self._paused
        self.btn_pause.setText('Tiếp tục' if self._paused else 'Tạm dừng')
        self.pause_toggled.emit(self._paused)

    def _browse_video(self) -> None:
        start_dir = str(Path(self._video_path).parent) if self._video_path else str(Path.cwd())
        path, _ = QFileDialog.getOpenFileName(
            self,
            'Chọn video hạt sen',
            start_dir,
            'Video (*.mp4 *.mov *.avi *.mkv);;Tất cả (*)',
        )
        if path:
            self._video_path = path
            self.lbl_video_name.setText(Path(path).name)
            self._source_type = 'video'
            self._apply_source_visibility('video')
            self._emit_source()

    def _emit_source(self) -> None:
        self.source_changed.emit(self.get_source_config())

    def _emit_overlay(self) -> None:
        self.overlay_options_changed.emit(self.chk_trails.isChecked(), self.chk_roi.isChecked())

    def get_source_config(self) -> dict:
        return {
            'source_type': self._source_type,
            'camera_index': self.spin_cam.value(),
            'video_path': self._video_path,
            'loop_video': self.chk_loop.isChecked(),
        }

    def set_source_config(self, source_type: str, camera_index: int = 0, video_path: str = '', loop_video: bool = True) -> None:
        self._source_type = source_type if source_type in {'video', 'camera', 'simulation'} else 'video'
        self.spin_cam.setValue(int(camera_index))
        if video_path:
            self._video_path = video_path
            self.lbl_video_name.setText(Path(video_path).name)
        self.chk_loop.setChecked(bool(loop_video))
        self._apply_source_visibility(self._source_type)

    def set_running_state(self, state: str, message: str = '') -> None:
        is_running = state in {'running', 'paused'}
        self.btn_start.setEnabled(not is_running)
        self.btn_pause.setEnabled(is_running)
        self.btn_stop.setEnabled(is_running)
        if state == 'stopped':
            self._paused = False
            self.btn_pause.setText('Tạm dừng')
        self.lbl_state.setText(f'Trạng thái: {message or state}')

    def update_frame(self, frame_bgr, stats: dict) -> None:
        self.canvas.set_frame_bgr(frame_bgr)
        counts = stats.get('counts', {})
        imm = int(counts.get('immature', 0))
        mat = int(counts.get('mature', 0))
        ovr = int(counts.get('overripe', 0))
        rec = int(counts.get('recheck', 0))
        tot = imm + mat + ovr + rec
        self.lbl_total.setText(str(tot))
        denom = max(1, tot)
        self.row_imm.set_data(imm, 100.0 * imm / denom if tot else 0.0)
        self.row_mat.set_data(mat, 100.0 * mat / denom if tot else 0.0)
        self.row_ovr.set_data(ovr, 100.0 * ovr / denom if tot else 0.0)
        self.row_rec.set_data(rec, 100.0 * rec / denom if tot else 0.0)

        self.lbl_fps.setText(f"Tốc độ: {stats.get('fps', 0.0):.1f} fps")
        infer_ms = float(stats.get('infer_ms', 0.0))
        self.lbl_infer.setText(f'Độ trễ: {infer_ms:.0f} ms' if infer_ms > 0 else 'Độ trễ: —')

    def set_model_label(self, text: str) -> None:
        self.lbl_model.setText(text)
