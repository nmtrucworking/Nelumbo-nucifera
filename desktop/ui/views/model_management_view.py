"""Module 6: Model Management — weight discovery, benchmark comparison & inference/voting params."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vision.inference.detector import DiscoveredModel


class ModelManagementView(QWidget):
    load_model_requested = Signal(str, str)  # (weights_path, device)
    params_applied = Signal(dict, dict)      # (inference_cfg, temporal_cfg)
    rescan_requested = Signal()

    def __init__(self, inference_cfg: dict | None = None, temporal_cfg: dict | None = None, parent=None) -> None:
        super().__init__(parent)
        self._models: list[DiscoveredModel] = []
        icfg = inference_cfg or {}
        tcfg = temporal_cfg or {}

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        t = QLabel('Mô hình AI')
        t.setObjectName('PageTitle')
        s = QLabel('Hệ thống tự động nạp mô hình YOLO11n chuẩn khi khởi động. Bạn có thể đổi sang bản khác tại đây.')
        s.setObjectName('PageSubtitle')
        tbox.addWidget(t)
        tbox.addWidget(s)
        hdr.addLayout(tbox, 1)
        self.btn_browse = QPushButton('Chọn tệp trọng số…')
        self.btn_rescan = QPushButton('Quét lại')
        self.btn_load = QPushButton('Nạp mô hình đã chọn')
        self.btn_load.setObjectName('PrimaryButton')
        hdr.addWidget(self.btn_browse)
        hdr.addWidget(self.btn_rescan)
        hdr.addWidget(self.btn_load)
        root.addLayout(hdr)

        self.lbl_active = QLabel('Đang chờ nạp mô hình AI…')
        self.lbl_active.setStyleSheet('color: #0F5C4D; font-weight: 600; padding: 8px 12px; background: #E6F2EF; border: 1px solid #C6E2DB; border-radius: 7px;')
        root.addWidget(self.lbl_active)

        # Discovered checkpoints table
        grp_m = QGroupBox('Danh sách mô hình khả dụng (runs/detect/ && models/)')
        mlay = QVBoxLayout(grp_m)
        self.tbl_models = QTableWidget(0, 6)
        self.tbl_models.setHorizontalHeaderLabels(['Tên run / mô hình', 'Nhóm', 'Định dạng', 'Kích thước (MB)', 'Xác thực SHA256', 'Đường dẫn tương đối'])
        self.tbl_models.verticalHeader().setVisible(False)
        self.tbl_models.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_models.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_models.setAlternatingRowColors(True)
        self.tbl_models.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_models.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.tbl_models.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.tbl_models.setColumnWidth(0, 320)
        self.tbl_models.setMinimumHeight(112)
        self.tbl_models.setMaximumHeight(136)
        mlay.addWidget(self.tbl_models)
        root.addWidget(grp_m)

        # Benchmark table
        grp_b = QGroupBox('Benchmark chính thức trên bộ chuẩn (reports/master_rebalanced2048_models.csv)')
        blay = QVBoxLayout(grp_b)
        self.tbl_bench = QTableWidget(0, 7)
        self.tbl_bench.setHorizontalHeaderLabels(['Mô hình', 'Params (M)', 'Best Epoch', 'Val mAP50:95', 'Test mAP50:95', 'Test op_F1 (0.25)', 'Lỗi imm→mat'])
        self.tbl_bench.verticalHeader().setVisible(False)
        self.tbl_bench.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_bench.setAlternatingRowColors(True)
        self.tbl_bench.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_bench.setMinimumHeight(106)
        self.tbl_bench.setMaximumHeight(124)
        blay.addWidget(self.tbl_bench)
        root.addWidget(grp_b)

        # Params bottom split
        params_row = QHBoxLayout()
        params_row.setSpacing(12)

        grp_inf = QGroupBox('Tham số suy luận (Inference)')
        f1 = QFormLayout(grp_inf)
        f1.setVerticalSpacing(6)
        self.cmb_imgsz = QComboBox()
        for sz in (640, 960, 1280, 1600, 2048):
            self.cmb_imgsz.addItem(f'{sz} × {sz} px', sz)
        idx_sz = self.cmb_imgsz.findData(int(icfg.get('imgsz', 1280)))
        if idx_sz >= 0:
            self.cmb_imgsz.setCurrentIndex(idx_sz)
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(float(icfg.get('conf', 0.25)))
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.10, 0.95)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(float(icfg.get('iou', 0.70)))
        self.cmb_device = QComboBox()
        self.cmb_device.addItem('Auto (CUDA / MPS / CPU)', 'auto')
        self.cmb_device.addItem('Apple MPS', 'mps')
        self.cmb_device.addItem('CPU', 'cpu')
        self.cmb_device.addItem('CUDA:0', '0')
        self.cmb_preprocess = QComboBox()
        self.cmb_preprocess.addItem('lotus_letterbox (Chuẩn màu)', 'lotus_letterbox')
        self.cmb_preprocess.addItem('raw (Nhanh)', 'raw')
        self.cmb_cb = QComboBox()
        self.cmb_cb.addItem('none (Giữ màu gốc)', 'none')
        self.cmb_cb.addItem('auto_paper_wb (Cân bằng trắng nền)', 'auto_paper_wb')
        self.spin_fps = QDoubleSpinBox()
        self.spin_fps.setRange(1.0, 60.0)
        self.spin_fps.setValue(float(icfg.get('sample_fps', 10.0)))
        f1.addRow('Kích thước ảnh:', self.cmb_imgsz)
        f1.addRow('Confidence:', self.spin_conf)
        f1.addRow('NMS IoU:', self.spin_iou)
        f1.addRow('Thiết bị:', self.cmb_device)
        f1.addRow('Tiền xử lý:', self.cmb_preprocess)
        f1.addRow('Cân bằng trắng:', self.cmb_cb)
        f1.addRow('Target FPS:', self.spin_fps)
        params_row.addWidget(grp_inf, 1)

        grp_tmp = QGroupBox('Tracking && Temporal Aggregation')
        f2 = QFormLayout(grp_tmp)
        f2.setVerticalSpacing(6)
        self.cmb_count_mode = QComboBox()
        self.cmb_count_mode.addItem('counting_line (Qua đường đếm)', 'counting_line')
        self.cmb_count_mode.addItem('unique_track (Theo ID duy nhất)', 'unique_track')
        idx_cm = self.cmb_count_mode.findData(str(tcfg.get('count_mode', 'counting_line')))
        if idx_cm >= 0:
            self.cmb_count_mode.setCurrentIndex(idx_cm)
        self.cmb_vote = QComboBox()
        self.cmb_vote.addItem('confidence_sum (Tổng độ tin cậy)', 'confidence_sum')
        self.cmb_vote.addItem('majority (Đa số khung hình)', 'majority')
        self.spin_min_frames = QSpinBox()
        self.spin_min_frames.setRange(1, 50)
        self.spin_min_frames.setValue(int(tcfg.get('min_track_frames', 3)))
        self.spin_window = QSpinBox()
        self.spin_window.setRange(1, 120)
        self.spin_window.setValue(int(tcfg.get('vote_window', 15)))
        self.spin_vote_share = QDoubleSpinBox()
        self.spin_vote_share.setRange(0.0, 1.0)
        self.spin_vote_share.setSingleStep(0.05)
        self.spin_vote_share.setValue(float(tcfg.get('min_vote_share', 0.65)))
        self.chk_recheck = QCheckBox('Chuyển hạt tin cậy thấp sang "Kiểm tra lại"')
        self.chk_recheck.setChecked(bool(tcfg.get('route_uncertain_to_recheck', True)))
        self.btn_apply_params = QPushButton('Áp dụng tham số')
        self.btn_apply_params.setObjectName('PrimaryButton')
        self.btn_apply_params.setMinimumHeight(32)
        f2.addRow('Chế độ đếm:', self.cmb_count_mode)
        f2.addRow('Chiến lược vote:', self.cmb_vote)
        f2.addRow('Số frame tối thiểu:', self.spin_min_frames)
        f2.addRow('Cửa sổ bỏ phiếu:', self.spin_window)
        f2.addRow('Ngưỡng vote share:', self.spin_vote_share)
        f2.addRow('', self.chk_recheck)
        f2.addRow('', self.btn_apply_params)
        params_row.addWidget(grp_tmp, 1)
        root.addLayout(params_row)
        root.addStretch(1)

        self.btn_rescan.clicked.connect(self.rescan_requested.emit)
        self.btn_load.clicked.connect(self._on_load_selected)
        self.btn_browse.clicked.connect(self._on_browse)
        self.btn_apply_params.clicked.connect(self._on_apply_params)

    def _on_load_selected(self) -> None:
        rows = self.tbl_models.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._models):
            self.load_model_requested.emit(self._models[idx].path, self.cmb_device.currentData())

    def _on_browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, 'Chọn tệp trọng số', '', 'Model Weights (*.pt *.onnx);;All (*)')
        if path:
            self.load_model_requested.emit(path, self.cmb_device.currentData())

    def _on_apply_params(self) -> None:
        inf = {
            'imgsz': self.cmb_imgsz.currentData(),
            'conf': self.spin_conf.value(),
            'iou': self.spin_iou.value(),
            'max_det': 1000,
            'device': self.cmb_device.currentData(),
            'preprocess_mode': self.cmb_preprocess.currentData(),
            'color_balance': self.cmb_cb.currentData(),
            'tracker': 'bytetrack.yaml',
            'sample_fps': self.spin_fps.value(),
        }
        tmp = {
            'count_mode': self.cmb_count_mode.currentData(),
            'vote_strategy': self.cmb_vote.currentData(),
            'min_track_frames': self.spin_min_frames.value(),
            'vote_window': self.spin_window.value(),
            'min_vote_share': self.spin_vote_share.value(),
            'min_track_seconds': 0.2,
            'cross_direction': 'any',
            'route_uncertain_to_recheck': self.chk_recheck.isChecked(),
        }
        self.params_applied.emit(inf, tmp)

    def set_models(self, models: list[DiscoveredModel]) -> None:
        self._models = models
        self.tbl_models.setRowCount(len(models))
        for r, m in enumerate(models):
            tag = ' ★ (CHỌN)' if m.is_parent_selected else ''
            sha_txt = '✓ Khớp Parent' if m.sha256_verified else (m.sha256_prefix or '—')
            vals = [m.name + tag, m.group, m.suffix, f'{m.size_mb:.2f}', sha_txt, m.rel_path]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c in (2, 3, 4):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_models.setItem(r, c, item)
        if models:
            self.tbl_models.selectRow(0)

    def set_benchmarks(self, rows: list[dict[str, str]]) -> None:
        self.tbl_bench.setRowCount(len(rows))
        for r, row in enumerate(rows):
            vals = [
                row.get('model', ''),
                row.get('params_M', ''),
                row.get('best_epoch', ''),
                row.get('val_real_mAP50_95', ''),
                row.get('test_mAP50_95', ''),
                row.get('test_op_f1_conf025', ''),
                row.get('test_immature_to_mature_count', ''),
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tbl_bench.setItem(r, c, item)

    def set_active_model(self, text: str, ok: bool = True) -> None:
        if ok:
            self.lbl_active.setStyleSheet('color: #0F5C4D; font-weight: 600; padding: 8px 12px; background: #E6F2EF; border: 1px solid #C6E2DB; border-radius: 7px;')
        else:
            self.lbl_active.setStyleSheet('color: #B91C1C; font-weight: 600; padding: 8px 12px; background: #FEF2F2; border: 1px solid #FECACA; border-radius: 7px;')
        self.lbl_active.setText(text)
