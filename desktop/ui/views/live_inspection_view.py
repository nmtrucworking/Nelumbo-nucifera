"""Kiểm tra trực tiếp — Operator-friendly primary workspace with macOS & iPhone Continuity Camera UX."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from desktop.ui.components.video_canvas import VideoCanvas
from desktop.ui.theme import PALETTE
from vision.capture.sources import CameraDeviceInfo


class _ClassCountRow(QWidget):
    def __init__(self, label: str, color: str, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(4)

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
        self.lbl_pct.setStyleSheet('font-size: 12px; color: #6B7280; min-width: 36px;')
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
    refresh_cameras_requested = Signal()
    camera_transform_changed = Signal(int, bool)
    quick_params_changed = Signal(float, str, bool)  # (conf, count_mode, ai_enabled)
    open_camera_settings_requested = Signal()
    open_calibration_requested = Signal()
    open_privacy_settings_requested = Signal()
    open_simulation_requested = Signal()
    open_devices_requested = Signal()
    unlock_estop_requested = Signal()
    new_lot_requested = Signal()
    complete_lot_requested = Signal()
    roi_filter_toggled = Signal(bool)
    switch_to_sim_source_requested = Signal()
    wb_lock_toggled = Signal(bool)

    def __init__(self, default_video: str = '', parent=None) -> None:
        super().__init__(parent)
        self._paused = False
        self._running = False
        self._estop_locked = False
        self._flow_action_key = ''
        self._source_type = 'camera'
        self._video_path = default_video
        self._cameras: list[CameraDeviceInfo] = []
        self._cam_cfg: dict[str, Any] = {
            'source_type': 'camera',
            'backend': 'auto',
            'device_id': '',
            'device_name': '',
            'camera_index': 0,
            'stream_url': '',
            'resolution': '1280x720',
            'fps': 30,
            'rotation': 0,
            'mirror': False,
            'warmup_timeout_sec': 8.0,
            'prefer_continuity_camera': True,
            'video_path': default_video,
            'loop_video': True,
        }
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        # ---- Header ----
        hdr = QHBoxLayout()
        hdr.setSpacing(10)
        tbox = QVBoxLayout()
        tbox.setSpacing(3)
        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        title = QLabel('Kiểm tra trực tiếp')
        title.setObjectName('PageTitle')
        self.lbl_active_badge = QLabel('○ Sẵn sàng')
        self.lbl_active_badge.setStyleSheet(
            'background-color: #EEF0F4; color: #4B5563; font-size: 12px; font-weight: 600; '
            'padding: 3px 10px; border-radius: 11px;'
        )
        title_row.addWidget(title)
        title_row.addWidget(self.lbl_active_badge)
        title_row.addStretch(1)
        sub = QLabel('Hỗ trợ Camera MacBook, iPhone (Continuity Camera), video thực tế và băng tải mô phỏng.')
        sub.setObjectName('PageSubtitle')
        tbox.addLayout(title_row)
        tbox.addWidget(sub)
        hdr.addLayout(tbox, 1)

        self.btn_start = QPushButton('Bắt đầu')
        self.btn_start.setObjectName('PrimaryButton')
        self.btn_start.setMinimumWidth(106)
        self.btn_start.setToolTip('Bắt đầu nhận diện (phím Space)')
        self.btn_pause = QPushButton('Tạm dừng')
        self.btn_pause.setEnabled(False)
        self.btn_stop = QPushButton('Dừng')
        self.btn_stop.setObjectName('DangerButton')
        self.btn_stop.setEnabled(False)
        hdr.addWidget(self.btn_start)
        hdr.addWidget(self.btn_pause)
        hdr.addWidget(self.btn_stop)
        root.addLayout(hdr)

        # ---- Clean 2-tier Source Control Bar ----
        bar = QFrame()
        bar.setObjectName('ControlBar')
        bar_outer = QVBoxLayout(bar)
        bar_outer.setContentsMargins(12, 8, 12, 8)
        bar_outer.setSpacing(8)

        blay = QHBoxLayout()
        blay.setSpacing(10)

        seg_wrap = QFrame()
        seg_wrap.setObjectName('SegmentedWrap')
        seg_lay = QHBoxLayout(seg_wrap)
        seg_lay.setContentsMargins(3, 3, 3, 3)
        seg_lay.setSpacing(2)
        self._seg_group = QButtonGroup(self)
        self._seg_group.setExclusive(True)
        self.btn_src_camera = QPushButton('Camera')
        self.btn_src_video = QPushButton('Video thực tế')
        self.btn_src_sim = QPushButton('Mô phỏng')
        for idx, (b, key) in enumerate((
            (self.btn_src_camera, 'camera'),
            (self.btn_src_video, 'video'),
            (self.btn_src_sim, 'simulation'),
        )):
            b.setObjectName('SegButton')
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self._seg_group.addButton(b, idx)
            b.setProperty('source_key', key)
            seg_lay.addWidget(b)
        blay.addWidget(seg_wrap)

        # Camera controls
        self.w_camera = QWidget()
        cl = QHBoxLayout(self.w_camera)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(6)
        self.cmb_camera = QComboBox()
        self.cmb_camera.setMinimumWidth(240)
        self.cmb_camera.setToolTip('Chọn Camera MacBook, iPhone (Continuity Camera) hoặc Camera mạng RTSP/HTTP')
        self.btn_refresh_cam = QPushButton('Quét lại')
        self.btn_refresh_cam.setObjectName('CompactButton')
        self.btn_refresh_cam.setToolTip('Tìm lại camera MacBook & iPhone gần đây')
        self.btn_rotate = QPushButton('Xoay 0°')
        self.btn_rotate.setObjectName('CompactButton')
        self.btn_rotate.setToolTip('Xoay khung hình camera 90° (hữu ích khi gắn iPhone dọc/ngang)')
        self.btn_mirror = QPushButton('Lật')
        self.btn_mirror.setObjectName('CompactButton')
        self.btn_mirror.setCheckable(True)
        self.btn_mirror.setToolTip('Lật ngang (gương) khung hình camera')
        self.btn_wb_lock = QPushButton('Khóa WB')
        self.btn_wb_lock.setObjectName('CompactButton')
        self.btn_wb_lock.setCheckable(True)
        self.btn_wb_lock.setToolTip('Khóa cân bằng trắng trên nền bàn/băng tải để ổn định màu hạt tươi/già')
        self.btn_cam_settings = QPushButton('Cài đặt…')
        self.btn_cam_settings.setObjectName('CompactButton')
        self.btn_cam_settings.setToolTip('Mở cài đặt chi tiết Camera & macOS Continuity Camera')
        cl.addWidget(self.cmb_camera, 1)
        cl.addWidget(self.btn_refresh_cam)
        cl.addWidget(self.btn_rotate)
        cl.addWidget(self.btn_mirror)
        cl.addWidget(self.btn_wb_lock)
        cl.addWidget(self.btn_cam_settings)
        blay.addWidget(self.w_camera, 1)

        # Video controls
        self.w_video = QWidget()
        vl = QHBoxLayout(self.w_video)
        vl.setContentsMargins(4, 0, 4, 0)
        vl.setSpacing(10)
        self.lbl_video_name = QLabel(Path(default_video).name if default_video else 'Chưa chọn video')
        self.lbl_video_name.setStyleSheet('color: #1F2937; font-size: 12px; font-weight: 500;')
        self.btn_browse_vid = QPushButton('Chọn video…')
        self.btn_browse_vid.setObjectName('CompactButton')
        self.chk_loop = QCheckBox('Lặp lại')
        self.chk_loop.setChecked(True)
        vl.addWidget(self.lbl_video_name)
        vl.addWidget(self.btn_browse_vid)
        vl.addWidget(self.chk_loop)
        vl.addStretch(1)
        blay.addWidget(self.w_video, 1)

        # Simulation controls
        self.w_sim = QWidget()
        sl = QHBoxLayout(self.w_sim)
        sl.setContentsMargins(4, 0, 4, 0)
        sl.setSpacing(10)
        self.chk_sim_ai = QCheckBox('Chạy model YOLO11n thật lên ảnh băng tải')
        self.chk_sim_ai.setChecked(True)
        self.btn_open_sim = QPushButton('Mở băng tải mô phỏng →')
        self.btn_open_sim.setObjectName('CompactButton')
        sl.addWidget(self.chk_sim_ai)
        sl.addStretch(1)
        sl.addWidget(self.btn_open_sim)
        blay.addWidget(self.w_sim, 1)

        bar_outer.addLayout(blay)

        # Optional URL sub-row when Network Camera is chosen
        self.w_url_row = QWidget()
        ulay = QHBoxLayout(self.w_url_row)
        ulay.setContentsMargins(0, 0, 0, 0)
        ulay.setSpacing(8)
        lbl_url = QLabel('URL luồng camera:')
        lbl_url.setStyleSheet('font-size: 12px; color: #4B5563; font-weight: 500;')
        self.txt_stream_url = QLineEdit()
        self.txt_stream_url.setPlaceholderText('vd: rtsp://192.168.1.10:8554/live hoặc http://192.168.1.10:8080/video (DroidCam / IP Webcam)')
        ulay.addWidget(lbl_url)
        ulay.addWidget(self.txt_stream_url, 1)
        self.w_url_row.setVisible(False)
        bar_outer.addWidget(self.w_url_row)

        root.addWidget(bar)

        # ---- Contextual Error / Guidance Banner (hidden when no issue) ----
        self.error_banner = QFrame()
        self.error_banner.setObjectName('ErrorBanner')
        eb_lay = QHBoxLayout(self.error_banner)
        eb_lay.setContentsMargins(12, 8, 12, 8)
        eb_lay.setSpacing(10)
        self.lbl_error_msg = QLabel('')
        self.lbl_error_msg.setWordWrap(True)
        self.lbl_error_msg.setStyleSheet('color: #991B1B; font-size: 12px; font-weight: 500;')
        eb_lay.addWidget(self.lbl_error_msg, 1)

        self.btn_banner_privacy = QPushButton('Mở quyền Camera macOS')
        self.btn_banner_privacy.setObjectName('CompactButton')
        self.btn_banner_retry = QPushButton('Thử lại')
        self.btn_banner_retry.setObjectName('CompactButton')
        self.btn_banner_close = QPushButton('×')
        self.btn_banner_close.setObjectName('CompactButton')
        self.btn_banner_close.setFixedWidth(28)
        eb_lay.addWidget(self.btn_banner_privacy)
        eb_lay.addWidget(self.btn_banner_retry)
        eb_lay.addWidget(self.btn_banner_close)
        self.error_banner.setVisible(False)
        root.addWidget(self.error_banner)

        # ---- Contextual Flow / Mode / E-STOP Notice Banner ----
        self.flow_banner = QFrame()
        self.flow_banner.setObjectName('WarnBanner')
        fb_lay = QHBoxLayout(self.flow_banner)
        fb_lay.setContentsMargins(12, 8, 12, 8)
        fb_lay.setSpacing(10)
        self.lbl_flow_msg = QLabel('')
        self.lbl_flow_msg.setWordWrap(True)
        self.lbl_flow_msg.setStyleSheet('color: #92400E; font-size: 12px; font-weight: 500;')
        fb_lay.addWidget(self.lbl_flow_msg, 1)
        self.btn_flow_action = QPushButton('Mở Thiết bị kết nối')
        self.btn_flow_action.setObjectName('CompactButton')
        fb_lay.addWidget(self.btn_flow_action)
        self.flow_banner.setVisible(False)
        root.addWidget(self.flow_banner)

        # ---- Main Workspace: Canvas + Scrollable Result & Quick Control Panel ----
        body = QHBoxLayout()
        body.setSpacing(12)

        self.canvas = VideoCanvas(
            'Sẵn sàng kiểm tra hạt sen',
            'Chọn Camera MacBook hoặc iPhone (Continuity Camera) ở thanh trên, rồi nhấn "Bắt đầu".',
        )
        body.addWidget(self.canvas, 1)

        panel_scroll = QScrollArea()
        panel_scroll.setObjectName('CleanScroll')
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel_scroll.setFixedWidth(316)

        panel = QFrame()
        panel.setObjectName('Surface')
        panel.setMaximumWidth(304)
        play = QVBoxLayout(panel)
        play.setContentsMargins(14, 13, 14, 13)
        play.setSpacing(8)

        # 1. Live in-frame detection strip (instant feedback for camera!)
        live_hdr = QHBoxLayout()
        lbl_live = QLabel('Đang thấy trong khung hình')
        lbl_live.setStyleSheet('font-size: 11px; font-weight: 700; color: #6B7280;')
        self.lbl_live_total = QLabel('0 hạt')
        self.lbl_live_total.setStyleSheet('font-size: 11px; font-weight: 700; color: #0F5C4D;')
        live_hdr.addWidget(lbl_live)
        live_hdr.addStretch(1)
        live_hdr.addWidget(self.lbl_live_total)
        play.addLayout(live_hdr)

        chip_row = QHBoxLayout()
        chip_row.setSpacing(6)
        self.lbl_chip_imm = self._make_chip('Tươi: 0', '#E8F5E9', '#2E7D32')
        self.lbl_chip_mat = self._make_chip('Già: 0', '#FEF3C7', '#B45309')
        self.lbl_chip_ovr = self._make_chip('Đen: 0', '#F3F4F6', '#374151')
        for ch in (self.lbl_chip_imm, self.lbl_chip_mat, self.lbl_chip_ovr):
            chip_row.addWidget(ch, 1)
        play.addLayout(chip_row)

        play.addWidget(self._divider())

        # 2. Cumulative tracked counts + Active Lot strip
        lot_row = QHBoxLayout()
        lot_row.setSpacing(6)
        self.lbl_lot_code = QLabel('Chưa mở lô')
        self.lbl_lot_code.setStyleSheet('font-size: 11px; font-weight: 600; color: #0F5C4D;')
        self.btn_new_lot = QPushButton('Lô mới')
        self.btn_new_lot.setObjectName('CompactButton')
        self.btn_new_lot.setToolTip('Mở một lô sản xuất mới (tự chốt lô cũ nếu đang mở)')
        self.btn_complete_lot = QPushButton('Chốt lô')
        self.btn_complete_lot.setObjectName('CompactButton')
        self.btn_complete_lot.setEnabled(False)
        self.btn_complete_lot.setToolTip('Dừng kiểm tra, chốt lô hiện tại và xem phiếu tổng kết')
        lot_row.addWidget(self.lbl_lot_code, 1)
        lot_row.addWidget(self.btn_new_lot)
        lot_row.addWidget(self.btn_complete_lot)
        play.addLayout(lot_row)

        sum_hdr = QHBoxLayout()
        lbl_sum = QLabel('Đã đếm tích lũy')
        lbl_sum.setStyleSheet('font-size: 11px; font-weight: 700; color: #6B7280;')
        self.lbl_total_sub = QLabel('Qua vạch đếm')
        self.lbl_total_sub.setStyleSheet('font-size: 11px; color: #6B7280;')
        sum_hdr.addWidget(lbl_sum)
        sum_hdr.addStretch(1)
        sum_hdr.addWidget(self.lbl_total_sub)
        play.addLayout(sum_hdr)

        self.lbl_total = QLabel('0')
        self.lbl_total.setStyleSheet('font-size: 36px; font-weight: 700; color: #111827;')
        play.addWidget(self.lbl_total)

        self.row_imm = _ClassCountRow('Hạt tươi', PALETTE['immature'])
        self.row_mat = _ClassCountRow('Hạt già', PALETTE['mature'])
        self.row_ovr = _ClassCountRow('Hạt đen', PALETTE['overripe'])
        self.row_rec = _ClassCountRow('Cần kiểm tra lại', PALETTE['recheck'])
        for r in (self.row_imm, self.row_mat, self.row_ovr, self.row_rec):
            play.addWidget(r)

        self.lbl_quality_alarm = QLabel('')
        self.lbl_quality_alarm.setWordWrap(True)
        self.lbl_quality_alarm.setStyleSheet(
            'background-color: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; '
            'border-radius: 6px; padding: 6px 8px; font-size: 11px; font-weight: 600;'
        )
        self.lbl_quality_alarm.setVisible(False)
        play.addWidget(self.lbl_quality_alarm)

        play.addWidget(self._divider())

        # 3. Quick Operator Controls (no tab-hunting needed!)
        lbl_q = QLabel('Điều chỉnh nhanh')
        lbl_q.setStyleSheet('font-size: 11px; font-weight: 700; color: #6B7280;')
        play.addWidget(lbl_q)

        self.chk_ai_enabled = QCheckBox('Bật nhận diện AI')
        self.chk_ai_enabled.setChecked(True)
        self.chk_ai_enabled.setToolTip('Tắt để xem camera trực tiếp không chạy AI khi căn góc / ánh sáng')
        play.addWidget(self.chk_ai_enabled)

        cm_row = QHBoxLayout()
        cm_row.setSpacing(6)
        lbl_cm = QLabel('Cách đếm:')
        lbl_cm.setStyleSheet('font-size: 12px; color: #4B5563;')
        self.cmb_count_mode = QComboBox()
        self.cmb_count_mode.addItem('Qua vạch đếm', 'counting_line')
        self.cmb_count_mode.addItem('Hạt duy nhất', 'unique_track')
        self.cmb_count_mode.setToolTip('Chọn "Hạt duy nhất" khi đặt hạt trên bàn, hoặc "Qua vạch đếm" khi chạy băng tải')
        cm_row.addWidget(lbl_cm)
        cm_row.addWidget(self.cmb_count_mode, 1)
        play.addLayout(cm_row)

        conf_row = QHBoxLayout()
        conf_row.setSpacing(6)
        lbl_conf = QLabel('Ngưỡng AI (Conf):')
        lbl_conf.setStyleSheet('font-size: 12px; color: #4B5563;')
        self.spin_quick_conf = QDoubleSpinBox()
        self.spin_quick_conf.setRange(0.05, 0.95)
        self.spin_quick_conf.setSingleStep(0.05)
        self.spin_quick_conf.setValue(0.25)
        self.spin_quick_conf.setFixedWidth(78)
        conf_row.addWidget(lbl_conf)
        conf_row.addStretch(1)
        conf_row.addWidget(self.spin_quick_conf)
        play.addLayout(conf_row)

        ov_row = QHBoxLayout()
        ov_row.setSpacing(14)
        self.chk_trails = QCheckBox('Hiện đường đi')
        self.chk_roi = QCheckBox('Hiện vùng ROI')
        ov_row.addWidget(self.chk_trails)
        ov_row.addWidget(self.chk_roi)
        ov_row.addStretch(1)
        play.addLayout(ov_row)

        self.chk_roi_filter = QCheckBox('Chỉ đếm hạt trong vùng ROI')
        self.chk_roi_filter.setToolTip('Bỏ qua các vật thể/nền nằm ngoài khung ROI khi theo dõi và đếm hạt')
        play.addWidget(self.chk_roi_filter)

        self.btn_edit_line = QPushButton('Chỉnh vạch đếm && vùng ROI…')
        self.btn_edit_line.setObjectName('CompactButton')
        self.btn_edit_line.setToolTip('Mở trang Hiệu chỉnh để vẽ lại đường đếm và vùng nhận diện')
        play.addWidget(self.btn_edit_line)

        play.addWidget(self._divider())

        # 4. Runtime telemetry
        meta_row = QHBoxLayout()
        self.lbl_fps = QLabel('Tốc độ: —')
        self.lbl_fps.setStyleSheet('font-size: 12px; color: #4B5563;')
        self.lbl_infer = QLabel('Độ trễ: —')
        self.lbl_infer.setStyleSheet('font-size: 12px; color: #4B5563;')
        meta_row.addWidget(self.lbl_fps)
        meta_row.addStretch(1)
        meta_row.addWidget(self.lbl_infer)
        play.addLayout(meta_row)

        res_row = QHBoxLayout()
        self.lbl_res = QLabel('Khung hình: —')
        self.lbl_res.setStyleSheet('font-size: 11px; color: #6B7280;')
        self.lbl_quality = QLabel('Độ nét: —')
        self.lbl_quality.setStyleSheet('font-size: 11px; color: #6B7280; font-weight: 500;')
        res_row.addWidget(self.lbl_res)
        res_row.addStretch(1)
        res_row.addWidget(self.lbl_quality)
        play.addLayout(res_row)

        self.lbl_model = QLabel('Mô hình AI: Đang khởi tạo…')
        self.lbl_model.setWordWrap(True)
        self.lbl_model.setStyleSheet('font-size: 12px; color: #0F5C4D; font-weight: 500;')
        play.addWidget(self.lbl_model)

        self.lbl_state = QLabel('Trạng thái: Sẵn sàng')
        self.lbl_state.setWordWrap(True)
        self.lbl_state.setStyleSheet('font-size: 11px; color: #6B7280;')
        play.addWidget(self.lbl_state)

        play.addStretch(1)

        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_snapshot = QPushButton('Chụp ảnh')
        self.btn_snapshot.setToolTip('Lưu ảnh khung hình hiện tại (Cmd+S)')
        self.btn_reset = QPushButton('Đặt lại đếm')
        self.btn_reset.setToolTip('Đặt lại toàn bộ bộ đếm về 0')
        act_row.addWidget(self.btn_snapshot)
        act_row.addWidget(self.btn_reset)
        play.addLayout(act_row)

        panel_scroll.setWidget(panel)
        body.addWidget(panel_scroll)
        root.addLayout(body, 1)

        # ---- Wire signals ----
        self.btn_start.clicked.connect(self._on_start_clicked)
        self.btn_pause.clicked.connect(self._on_pause_clicked)
        self.btn_stop.clicked.connect(self.stop_requested.emit)
        self.btn_snapshot.clicked.connect(self.snapshot_requested.emit)
        self.btn_reset.clicked.connect(self.reset_counts_requested.emit)
        self.btn_browse_vid.clicked.connect(self._browse_video)
        self._seg_group.buttonClicked.connect(self._on_seg_clicked)

        self.cmb_camera.currentIndexChanged.connect(self._on_camera_combo_changed)
        self.btn_refresh_cam.clicked.connect(self.refresh_cameras_requested.emit)
        self.btn_rotate.clicked.connect(self._on_rotate_clicked)
        self.btn_mirror.toggled.connect(self._on_mirror_toggled)
        self.btn_wb_lock.toggled.connect(self._on_wb_lock_toggled)
        self.btn_cam_settings.clicked.connect(self.open_camera_settings_requested.emit)
        self.txt_stream_url.editingFinished.connect(self._emit_source)

        self.chk_loop.toggled.connect(self._emit_source)
        self.chk_trails.toggled.connect(self._emit_overlay)
        self.chk_roi.toggled.connect(self._emit_overlay)
        self.chk_roi_filter.toggled.connect(self._on_roi_filter_toggled)
        self.chk_sim_ai.toggled.connect(self.sim_ai_toggled.emit)
        self.btn_open_sim.clicked.connect(self.open_simulation_requested.emit)
        self.btn_edit_line.clicked.connect(self.open_calibration_requested.emit)
        self.btn_new_lot.clicked.connect(self.new_lot_requested.emit)
        self.btn_complete_lot.clicked.connect(self.complete_lot_requested.emit)

        self.chk_ai_enabled.toggled.connect(self._emit_quick_params)
        self.cmb_count_mode.currentIndexChanged.connect(self._emit_quick_params)
        self.spin_quick_conf.valueChanged.connect(self._emit_quick_params)

        self.btn_banner_privacy.clicked.connect(self.open_privacy_settings_requested.emit)
        self.btn_banner_retry.clicked.connect(self._on_start_clicked)
        self.btn_banner_close.clicked.connect(lambda: self.error_banner.setVisible(False))
        self.btn_flow_action.clicked.connect(self._on_flow_action_clicked)

        self._populate_camera_combo()
        self._apply_source_visibility('camera')

    @staticmethod
    def _divider() -> QFrame:
        d = QFrame()
        d.setObjectName('Divider')
        return d

    @staticmethod
    def _make_chip(text: str, bg: str, fg: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(
            f'background-color: {bg}; color: {fg}; font-size: 12px; font-weight: 600; '
            'padding: 4px 6px; border-radius: 6px;'
        )
        return lbl

    def _on_start_clicked(self) -> None:
        self.error_banner.setVisible(False)
        self.start_requested.emit()

    def toggle_start_pause(self) -> None:
        """Keyboard shortcut helper: Space toggles start or pause."""
        if not self._running:
            self._on_start_clicked()
        else:
            self._on_pause_clicked()

    def _on_seg_clicked(self, button: QPushButton) -> None:
        key = button.property('source_key')
        self._source_type = key
        self._cam_cfg['source_type'] = key
        self._apply_source_visibility(key)
        self._emit_source()

    def _apply_source_visibility(self, key: str) -> None:
        self.btn_src_camera.setChecked(key == 'camera')
        self.btn_src_video.setChecked(key == 'video')
        self.btn_src_sim.setChecked(key == 'simulation')
        self.w_camera.setVisible(key == 'camera')
        self.w_video.setVisible(key == 'video')
        self.w_sim.setVisible(key == 'simulation')
        is_url = key == 'camera' and (self.cmb_camera.currentData() == '__url__')
        self.w_url_row.setVisible(is_url)
        self._update_idle_placeholder()

    def _update_idle_placeholder(self) -> None:
        if self._source_type == 'camera':
            cam_text = self.cmb_camera.currentText() or 'Camera'
            self.canvas.placeholder = f'Sẵn sàng kết nối: {cam_text}'
            self.canvas.hint = (
                'Nhấn "Bắt đầu" (hoặc phím Space) để mở camera.\n'
                'Dùng iPhone trên MacBook? Bật Wi-Fi & Bluetooth cùng Apple ID (hoặc cắm cáp USB) rồi nhấn "Quét lại".'
            )
        elif self._source_type == 'video':
            vname = Path(self._video_path).name if self._video_path else 'Chưa chọn tệp'
            self.canvas.placeholder = f'Nguồn video: {vname}'
            self.canvas.hint = 'Nhấn "Bắt đầu" để phát và đếm hạt sen tự động, hoặc chọn tệp video khác.'
        else:
            self.canvas.placeholder = 'Nguồn băng tải mô phỏng (hạt sen thật)'
            self.canvas.hint = 'Nhấn "Bắt đầu" để chạy mô hình AI trên băng tải hạt sen mô phỏng.'
        self.canvas.update()

    def _populate_camera_combo(self) -> None:
        self._syncing = True
        try:
            self.cmb_camera.clear()
            for dev in self._cameras:
                self.cmb_camera.addItem(dev.display_label, dev.device_id)
            if not self._cameras:
                self.cmb_camera.addItem('Camera mặc định (#0 — nhấn Quét lại)', '__idx_0__')
            self.cmb_camera.addItem('🌐 Camera mạng (RTSP / HTTP URL)…', '__url__')

            target_id = str(self._cam_cfg.get('device_id', '') or '')
            backend = str(self._cam_cfg.get('backend', 'auto') or 'auto')
            if backend == 'url' or target_id == '__url__':
                idx = self.cmb_camera.findData('__url__')
            else:
                idx = self.cmb_camera.findData(target_id) if target_id else -1
                if idx < 0 and self._cameras:
                    saved_idx = int(self._cam_cfg.get('camera_index', 0) or 0)
                    if 0 <= saved_idx < len(self._cameras):
                        idx = saved_idx
                    else:
                        idx = 0
            if idx >= 0:
                self.cmb_camera.setCurrentIndex(idx)
        finally:
            self._syncing = False
        self.w_url_row.setVisible(self._source_type == 'camera' and self.cmb_camera.currentData() == '__url__')
        self._update_idle_placeholder()

    def set_cameras(self, devices: list[CameraDeviceInfo]) -> None:
        self._cameras = list(devices)
        self._populate_camera_combo()

    def set_camera_permission(self, status: str) -> None:
        if status == 'denied' and self._source_type == 'camera':
            self.show_error_banner(
                'macOS đang chặn quyền truy cập Camera. Hãy mở Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Camera '
                'và bật quyền cho Terminal / ứng dụng chạy Lotus AI Studio.'
            )

    def _on_camera_combo_changed(self) -> None:
        if self._syncing:
            return
        data = self.cmb_camera.currentData()
        if data == '__url__':
            self._cam_cfg['device_id'] = '__url__'
            self._cam_cfg['device_name'] = 'Camera mạng'
            self._cam_cfg['backend'] = 'url'
        else:
            match = next((d for d in self._cameras if d.device_id == data), None)
            if match is not None:
                self._cam_cfg['device_id'] = match.device_id
                self._cam_cfg['device_name'] = match.name
                self._cam_cfg['camera_index'] = match.index
                if self._cam_cfg.get('backend') == 'url':
                    self._cam_cfg['backend'] = 'auto'
            else:
                self._cam_cfg['device_id'] = ''
                self._cam_cfg['device_name'] = 'Camera #0'
                self._cam_cfg['camera_index'] = 0
                if self._cam_cfg.get('backend') == 'url':
                    self._cam_cfg['backend'] = 'auto'
        self.w_url_row.setVisible(self._source_type == 'camera' and data == '__url__')
        self._update_idle_placeholder()
        self._emit_source()

    def _on_rotate_clicked(self) -> None:
        rot = (int(self._cam_cfg.get('rotation', 0)) + 90) % 360
        self._cam_cfg['rotation'] = rot
        self.btn_rotate.setText(f'Xoay {rot}°')
        self.camera_transform_changed.emit(rot, self.btn_mirror.isChecked())

    def _on_mirror_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self._cam_cfg['mirror'] = bool(checked)
        self.camera_transform_changed.emit(int(self._cam_cfg.get('rotation', 0)), bool(checked))

    def _on_wb_lock_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self.btn_wb_lock.setText('WB: Khóa' if checked else 'Khóa WB')
        self.wb_lock_toggled.emit(bool(checked))

    def set_wb_locked(self, locked: bool) -> None:
        self._syncing = True
        try:
            self.btn_wb_lock.setChecked(bool(locked))
            self.btn_wb_lock.setText('WB: Khóa' if locked else 'Khóa WB')
        finally:
            self._syncing = False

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
            self._cam_cfg['video_path'] = path
            self.lbl_video_name.setText(Path(path).name)
            self._source_type = 'video'
            self._cam_cfg['source_type'] = 'video'
            self._apply_source_visibility('video')
            self._emit_source()

    def _emit_source(self) -> None:
        if self._syncing:
            return
        self.source_changed.emit(self.get_source_config())

    def _emit_overlay(self) -> None:
        self.overlay_options_changed.emit(self.chk_trails.isChecked(), self.chk_roi.isChecked())

    def _emit_quick_params(self) -> None:
        if self._syncing:
            return
        mode = str(self.cmb_count_mode.currentData() or 'counting_line')
        self.lbl_total_sub.setText('Qua vạch đếm' if mode == 'counting_line' else 'Hạt duy nhất')
        self.quick_params_changed.emit(
            float(self.spin_quick_conf.value()),
            mode,
            self.chk_ai_enabled.isChecked(),
        )

    def get_source_config(self) -> dict:
        cfg = copy.deepcopy(self._cam_cfg)
        cfg['source_type'] = self._source_type
        cfg['video_path'] = self._video_path
        cfg['loop_video'] = self.chk_loop.isChecked()
        cfg['stream_url'] = self.txt_stream_url.text().strip()
        cfg['mirror'] = self.btn_mirror.isChecked()
        return cfg

    def set_source_config(
        self,
        source_type: str,
        camera_index: int = 0,
        video_path: str = '',
        loop_video: bool = True,
        camera_cfg: dict | None = None,
    ) -> None:
        self._syncing = True
        try:
            if camera_cfg is not None:
                self._cam_cfg = {**self._cam_cfg, **copy.deepcopy(camera_cfg)}
            self._source_type = source_type if source_type in {'video', 'camera', 'simulation'} else 'camera'
            self._cam_cfg['source_type'] = self._source_type
            self._cam_cfg['camera_index'] = int(camera_index)
            if video_path:
                self._video_path = video_path
                self._cam_cfg['video_path'] = video_path
                self.lbl_video_name.setText(Path(video_path).name)
            self.chk_loop.setChecked(bool(loop_video))
            self.txt_stream_url.setText(str(self._cam_cfg.get('stream_url', '') or ''))
            rot = int(self._cam_cfg.get('rotation', 0) or 0) % 360
            self.btn_rotate.setText(f'Xoay {rot}°')
            self.btn_mirror.setChecked(bool(self._cam_cfg.get('mirror', False)))
        finally:
            self._syncing = False
        self._populate_camera_combo()
        self._apply_source_visibility(self._source_type)

    def set_quick_params(self, conf: float, count_mode: str) -> None:
        self._syncing = True
        try:
            self.spin_quick_conf.setValue(float(conf))
            idx = self.cmb_count_mode.findData(count_mode)
            if idx >= 0:
                self.cmb_count_mode.setCurrentIndex(idx)
            self.lbl_total_sub.setText('Qua vạch đếm' if count_mode == 'counting_line' else 'Hạt duy nhất')
        finally:
            self._syncing = False

    def _on_roi_filter_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        self.roi_filter_toggled.emit(bool(checked))

    def set_roi_filter(self, enabled: bool) -> None:
        self._syncing = True
        try:
            self.chk_roi_filter.setChecked(bool(enabled))
        finally:
            self._syncing = False

    def set_active_session_info(self, session: dict | None) -> None:
        if session is None:
            self.lbl_lot_code.setText('Chưa mở lô')
            self.lbl_lot_code.setToolTip('')
            self.btn_complete_lot.setEnabled(False)
        else:
            name = str(session.get('name') or session.get('code') or '')
            short = name if len(name) <= 18 else (name[:17] + '…')
            self.lbl_lot_code.setText(f'Lô: {short}')
            self.lbl_lot_code.setToolTip(f"{session.get('code', '')} — {name}")
            self.btn_complete_lot.setEnabled(True)

    def _on_flow_action_clicked(self) -> None:
        if self._flow_action_key == 'devices':
            self.open_devices_requested.emit()
        elif self._flow_action_key == 'estop':
            self.unlock_estop_requested.emit()
        elif self._flow_action_key == 'use_sim_source':
            self._source_type = 'simulation'
            self._cam_cfg['source_type'] = 'simulation'
            self._apply_source_visibility('simulation')
            self._emit_source()
            self.switch_to_sim_source_requested.emit()
        elif self._flow_action_key == 'reconnect_camera':
            self.flow_banner.setVisible(False)
            self._on_start_clicked()

    def set_flow_notice(self, level: str, message: str, action_key: str = '') -> None:
        self._flow_action_key = action_key
        if level == 'none' or not message:
            self.flow_banner.setVisible(False)
            return
        if level == 'error':
            self.flow_banner.setObjectName('ErrorBanner')
            self.lbl_flow_msg.setStyleSheet('color: #991B1B; font-size: 12px; font-weight: 600;')
        elif level == 'info':
            self.flow_banner.setObjectName('InfoBanner')
            self.lbl_flow_msg.setStyleSheet('color: #0F5C4D; font-size: 12px; font-weight: 500;')
        else:
            self.flow_banner.setObjectName('WarnBanner')
            self.lbl_flow_msg.setStyleSheet('color: #92400E; font-size: 12px; font-weight: 500;')
        self.flow_banner.style().unpolish(self.flow_banner)
        self.flow_banner.style().polish(self.flow_banner)
        self.lbl_flow_msg.setText(message)
        if action_key == 'devices':
            self.btn_flow_action.setText('Mở Thiết bị kết nối')
            self.btn_flow_action.setVisible(True)
        elif action_key == 'estop':
            self.btn_flow_action.setText('Mở khóa E-STOP')
            self.btn_flow_action.setVisible(True)
        elif action_key == 'use_sim_source':
            self.btn_flow_action.setText('Chuyển sang Mô phỏng')
            self.btn_flow_action.setVisible(True)
        elif action_key == 'reconnect_camera':
            self.btn_flow_action.setText('Kết nối lại iPhone')
            self.btn_flow_action.setVisible(True)
        else:
            self.btn_flow_action.setVisible(False)
        self.flow_banner.setVisible(True)

    def set_estop_locked(self, active: bool) -> None:
        self._estop_locked = bool(active)
        if active:
            self._running = False
            self._paused = False
            self.btn_start.setEnabled(False)
            self.btn_pause.setEnabled(False)
            self.btn_stop.setEnabled(False)
            self._set_active_badge('estop', '● E-STOP đang khóa')
        else:
            self.btn_start.setEnabled(not self._running)
            if not self._running:
                self._set_active_badge('stopped', '○ Sẵn sàng')

    def _set_active_badge(self, state: str, text: str) -> None:
        styles = {
            'running': 'background-color: #E6F2EF; color: #0F5C4D; border: 1px solid #C6E2DB;',
            'connecting': 'background-color: #FEF3C7; color: #B45309; border: 1px solid #FDE68A;',
            'paused': 'background-color: #FEF3C7; color: #92400E; border: 1px solid #FDE68A;',
            'error': 'background-color: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA;',
            'estop': 'background-color: #DC2626; color: #FFFFFF; border: 1px solid #B91C1C;',
            'stopped': 'background-color: #EEF0F4; color: #4B5563; border: 1px solid #E1E5EB;',
        }
        st = styles.get(state, styles['stopped'])
        self.lbl_active_badge.setText(text)
        self.lbl_active_badge.setStyleSheet(
            f'{st} font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 11px;'
        )

    def set_counts(self, counts: dict) -> None:
        """Immediately sync cumulative counter widgets (e.g. on reset or new session)."""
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

    def set_quality_alarm(self, level: str, message: str) -> None:
        if level == 'none' or not message:
            self.lbl_quality_alarm.setVisible(False)
            self.lbl_quality_alarm.setText('')
            return
        self.lbl_quality_alarm.setText(message)
        self.lbl_quality_alarm.setVisible(True)

    def show_error_banner(self, message: str) -> None:
        self.lbl_error_msg.setText(message)
        self.error_banner.setVisible(True)

    def set_running_state(self, state: str, message: str = '') -> None:
        is_active = state in {'running', 'paused', 'connecting'}
        self._running = is_active
        self.btn_start.setEnabled((not is_active) and (not self._estop_locked))
        self.btn_pause.setEnabled((state in {'running', 'paused'}) and (not self._estop_locked))
        self.btn_stop.setEnabled(is_active)

        if self._estop_locked:
            self._set_active_badge('estop', '● E-STOP đang khóa')
        elif state == 'connecting':
            self.error_banner.setVisible(False)
            self._set_active_badge('connecting', f'● {message or "Đang kết nối…"}')
            self.canvas.placeholder = message or 'Đang kết nối camera…'
            self.canvas.hint = 'Nếu dùng iPhone (Continuity Camera), iPhone có thể mất 2–5 giây để kích hoạt.'
            self.canvas.update()
        elif state == 'running':
            self.error_banner.setVisible(False)
            self._set_active_badge('running', f'● {message or "Đang chạy"}')
        elif state == 'paused':
            self._set_active_badge('paused', '⏸ Đã tạm dừng')
        elif state == 'error':
            self._paused = False
            self.btn_pause.setText('Tạm dừng')
            self._set_active_badge('error', '✕ Lỗi kết nối')
            self.show_error_banner(message or 'Không thể kết nối nguồn hình ảnh.')
        elif state == 'stopped':
            self._paused = False
            self.btn_pause.setText('Tạm dừng')
            self._set_active_badge('stopped', '○ Sẵn sàng')
            self._update_idle_placeholder()

        self.lbl_state.setText(f'Trạng thái: {message or state}')

    def update_frame(self, frame_bgr, stats: dict) -> None:
        self.canvas.set_frame_bgr(frame_bgr)

        # Live in-frame breakdown
        live = stats.get('live_counts', {})
        l_imm = int(live.get('immature', 0))
        l_mat = int(live.get('mature', 0))
        l_ovr = int(live.get('overripe', 0))
        l_tot = int(stats.get('active_boxes', l_imm + l_mat + l_ovr))
        self.lbl_live_total.setText(f'{l_tot} hạt')
        self.lbl_chip_imm.setText(f'Tươi: {l_imm}')
        self.lbl_chip_mat.setText(f'Già: {l_mat}')
        self.lbl_chip_ovr.setText(f'Đen: {l_ovr}')

        # Cumulative tracked breakdown
        self.set_counts(stats.get('counts', {}))

        self.lbl_fps.setText(f"Tốc độ: {stats.get('fps', 0.0):.1f} fps")
        infer_ms = float(stats.get('infer_ms', 0.0))
        lat_warn = bool(stats.get('latency_warning', False))
        if infer_ms > 0:
            self.lbl_infer.setText(f'Độ trễ: {infer_ms:.0f} ms ⚠' if lat_warn else f'Độ trễ: {infer_ms:.0f} ms')
            self.lbl_infer.setStyleSheet(
                'font-size: 12px; color: #B45309; font-weight: 700;' if lat_warn else 'font-size: 12px; color: #4B5563;'
            )
        else:
            self.lbl_infer.setText('Độ trễ: —')
            self.lbl_infer.setStyleSheet('font-size: 12px; color: #4B5563;')
        res = stats.get('frame_resolution')
        if res:
            self.lbl_res.setText(f'Khung hình: {res}')
        fq = stats.get('frame_quality')
        if isinstance(fq, dict):
            code = fq.get('status_code', 'good')
            lbl = fq.get('status_label', '—')
            wb_tag = ' · WB khóa' if fq.get('wb_locked') else ''
            self.lbl_quality.setText(f'Độ nét: {lbl}{wb_tag}')
            if code == 'good':
                self.lbl_quality.setStyleSheet('font-size: 11px; color: #0F5C4D; font-weight: 600;')
            else:
                self.lbl_quality.setStyleSheet('font-size: 11px; color: #B45309; font-weight: 600;')
            self.lbl_quality.setToolTip(
                f"Độ sáng: {fq.get('brightness', 0):.0f} · "
                f"Frame mờ đã bỏ qua: {fq.get('skipped_blur_frames', 0)} · "
                f"Nhiễu hình học đã lọc: {fq.get('rejected_geometry_boxes', 0)}"
            )

    def set_model_label(self, text: str) -> None:
        self.lbl_model.setText(text)
