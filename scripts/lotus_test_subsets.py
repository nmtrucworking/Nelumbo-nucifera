"""Stratified test-set evaluation (clean vs. foreign-impurity scenes) and immature->mature diagnostics.

Never modifies training splits, manifest hashes, or checkpoint weights. All subset YOLO configs
are staged outside the dataset export directory so audit_dataset() contracts remain untouched.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import yaml

try:
    from .lotus_dataset import NAMES
except ImportError:
    from lotus_dataset import NAMES

# Visually audited foreign-impurity scenes in dataset/test (26/102 images containing
# red brick fragments, crushed stones, peanuts, and black-eyed peas alongside lotus seeds).
TEST_IMPURITY_IMAGES: frozenset[str] = frozenset({
    'test-01_01.jpg', 'test-01_02.jpg', 'test-01_03.jpg', 'test-01_05.jpg',
    'test-01_10.jpg', 'test-01_11.jpg', 'test-01_12.jpg', 'test-01_13.jpg',
    'test-01_15.jpg', 'test-01_18.jpg',
    'test_010.jpg', 'test_011.jpg', 'test_012.jpg', 'test_013.jpg',
    'test_015.jpg', 'test_016.jpg', 'test_017.jpg', 'test_018.jpg', 'test_019.jpg',
    'test_022.jpg', 'test_023.jpg', 'test_024.jpg', 'test_025.jpg', 'test_026.jpg',
    'test_027.jpg', 'test_030.jpg',
})

SUBSET_ORDER: tuple[str, ...] = (
    'all',
    'clean',
    'with_impurities',
    'clean_single',
    'clean_multi',
)

SUBSET_LABELS: dict[str, str] = {
    'all': 'Toàn bộ test',
    'clean': 'Không tạp chất (chung)',
    'with_impurities': 'Có tạp chất (gạch, đá, đậu)',
    'clean_single': 'Không tạp chất — đơn hạt',
    'clean_multi': 'Không tạp chất — đa hạt',
}


def classify_test_source(source: str | Path, box_count: int | None = None) -> dict:
    """Return impurity and multi-seed regime tags for a test image filename or relative path."""
    filename = Path(source).name
    has_impurity = filename in TEST_IMPURITY_IMAGES
    impurity_group = 'with_impurities' if has_impurity else 'clean'
    is_multi = None if box_count is None else (box_count > 1)
    if has_impurity:
        scenario_group = 'with_impurities'
    elif is_multi is None:
        scenario_group = 'clean'
    else:
        scenario_group = 'clean_multi' if is_multi else 'clean_single'
    return {
        'filename': filename,
        'has_impurity': has_impurity,
        'impurity_group': impurity_group,
        'multi_object': is_multi,
        'scenario_group': scenario_group,
    }


def record_in_subset(info: dict, subset: str) -> bool:
    """Check whether a classified test record belongs to a named evaluation subset."""
    if subset == 'all':
        return True
    if subset == 'clean':
        return not info['has_impurity']
    if subset == 'with_impurities':
        return bool(info['has_impurity'])
    if subset == 'clean_single':
        return (not info['has_impurity']) and (info['multi_object'] is False)
    if subset == 'clean_multi':
        return (not info['has_impurity']) and (info['multi_object'] is True)
    raise ValueError(f'Unknown test subset: {subset}')


def resolve_test_manifest(data_dir: Path, base_manifest_dir: Path | None = None) -> dict:
    """Load canonical manifest.json containing test split IDs, source names, and ground-truth boxes."""
    candidates = []
    if base_manifest_dir is not None:
        candidates.append(Path(base_manifest_dir) / 'manifest.json')
    data_dir = Path(data_dir)
    candidates.extend([
        data_dir / 'complete_manifest.json',
        data_dir / 'manifest.json',
        data_dir.parent / 'yolo_dataset_v3_crop2048' / 'manifest.json',
        data_dir.parent / 'yolo_dataset_v3' / 'manifest.json',
    ])
    for candidate in candidates:
        if candidate.is_file():
            manifest = json.loads(candidate.read_text(encoding='utf-8'))
            if 'splits' in manifest and 'test' in manifest['splits']:
                return manifest
    raise FileNotFoundError(
        f'Cannot locate manifest.json for {data_dir}; pass base_manifest_dir explicitly.'
    )


def resolve_export_pair(data_dir: Path, rec: dict, split: str = 'test') -> tuple[Path, Path]:
    """Resolve flat legacy exports and grouped complete exports without guessing labels."""
    data_dir = Path(data_dir)
    if 'image' in rec and 'label' in rec:
        return data_dir / rec['image'], data_dir / rec['label']
    stem = rec['id']
    images = list((data_dir / 'images' / split).rglob(f'{stem}.*'))
    images = [p for p in images if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}]
    labels = list((data_dir / 'labels' / split).rglob(f'{stem}.txt'))
    if len(images) != 1 or len(labels) != 1:
        raise FileNotFoundError(f'Missing or ambiguous image/label pair: {split}/{stem}')
    return images[0], labels[0]


def summarize_test_subsets(manifest: dict) -> pd.DataFrame:
    """Summarize ground-truth image and class bbox distribution across all test subsets."""
    test_rows = manifest['splits']['test']
    enriched = []
    for rec in test_rows:
        info = classify_test_source(rec['source'], box_count=len(rec['boxes']))
        enriched.append((rec, info))

    rows = []
    for subset in SUBSET_ORDER:
        selected = [rec for rec, info in enriched if record_in_subset(info, subset)]
        cls_counts = Counter(int(b[0]) for rec in selected for b in rec['boxes'])
        total_boxes = sum(len(rec['boxes']) for rec in selected)
        rows.append({
            'subset': subset,
            'subset_label': SUBSET_LABELS[subset],
            'images': len(selected),
            'single_seed_images': sum(len(rec['boxes']) == 1 for rec in selected),
            'multi_seed_images': sum(len(rec['boxes']) > 1 for rec in selected),
            'total_gt_boxes': total_boxes,
            **{f'gt_{name}': cls_counts[cid] for cid, name in enumerate(NAMES)},
        })
    return pd.DataFrame(rows)


def box_iou_xyxy(a: list[float], b: list[float]) -> float:
    """Compute axis-aligned IoU between two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_predictions_greedy(predictions: list[list[float]], truth: list[list[float]],
                             match_iou: float = 0.5) -> tuple[list[tuple[float, int, int]], set[int], set[int]]:
    """Greedy one-to-one IoU matching sorted by IoU descending (class-agnostic to capture class confusions)."""
    pairs = sorted(
        (
            (box_iou_xyxy(pred[1:5], gt[1:5]), pi, gi)
            for pi, pred in enumerate(predictions)
            for gi, gt in enumerate(truth)
        ),
        reverse=True,
    )
    used_p: set[int] = set()
    used_g: set[int] = set()
    matches: list[tuple[float, int, int]] = []
    for overlap, pi, gi in pairs:
        if overlap < match_iou:
            break
        if pi in used_p or gi in used_g:
            continue
        matches.append((overlap, pi, gi))
        used_p.add(pi)
        used_g.add(gi)
    return matches, used_p, used_g


def summarize_image_diagnostics(predictions: list[list[float]], truth: list[list[float]],
                                match_iou: float = 0.5) -> dict:
    """Compute per-image object detection, class-confusion, and background-FP counts."""
    matches, used_p, used_g = match_predictions_greedy(predictions, truth, match_iou=match_iou)
    correct = sum(int(predictions[pi][0]) == int(truth[gi][0]) for _, pi, gi in matches)
    wrong_label = len(matches) - correct

    immature_gt = sum(int(g[0]) == 0 for g in truth)
    mature_gt = sum(int(g[0]) == 1 for g in truth)
    overripe_gt = sum(int(g[0]) == 2 for g in truth)

    immature_to_mature = sum(int(truth[gi][0]) == 0 and int(predictions[pi][0]) == 1 for _, pi, gi in matches)
    immature_to_overripe = sum(int(truth[gi][0]) == 0 and int(predictions[pi][0]) == 2 for _, pi, gi in matches)
    mature_to_immature = sum(int(truth[gi][0]) == 1 and int(predictions[pi][0]) == 0 for _, pi, gi in matches)
    mature_to_overripe = sum(int(truth[gi][0]) == 1 and int(predictions[pi][0]) == 2 for _, pi, gi in matches)
    overripe_to_mature = sum(int(truth[gi][0]) == 2 and int(predictions[pi][0]) == 1 for _, pi, gi in matches)

    correct_by_cls = Counter(
        int(truth[gi][0]) for _, pi, gi in matches if int(predictions[pi][0]) == int(truth[gi][0])
    )
    unmatched_preds = [predictions[pi] for pi in range(len(predictions)) if pi not in used_p]
    bg_by_cls = Counter(int(p[0]) for p in unmatched_preds)
    missed_by_cls = Counter(int(truth[gi][0]) for gi in range(len(truth)) if gi not in used_g)

    return {
        'ground_truth_objects': len(truth),
        'predicted_objects': len(predictions),
        'correct': correct,
        'wrong_label': wrong_label,
        'immature_gt_objects': immature_gt,
        'mature_gt_objects': mature_gt,
        'overripe_gt_objects': overripe_gt,
        'correct_immature': correct_by_cls[0],
        'correct_mature': correct_by_cls[1],
        'correct_overripe': correct_by_cls[2],
        'predicted_immature': sum(int(p[0]) == 0 for p in predictions),
        'predicted_mature': sum(int(p[0]) == 1 for p in predictions),
        'predicted_overripe': sum(int(p[0]) == 2 for p in predictions),
        'immature_to_mature': immature_to_mature,
        'immature_to_overripe': immature_to_overripe,
        'mature_to_immature': mature_to_immature,
        'mature_to_overripe': mature_to_overripe,
        'overripe_to_mature': overripe_to_mature,
        'unmatched_predictions': len(unmatched_preds),
        'bg_fp_immature': bg_by_cls[0],
        'bg_fp_mature': bg_by_cls[1],
        'bg_fp_overripe': bg_by_cls[2],
        'missed_objects': len(truth) - len(matches),
        'missed_immature': missed_by_cls[0],
        'missed_mature': missed_by_cls[1],
        'missed_overripe': missed_by_cls[2],
        'FP': len(predictions) - correct,
        'FN': len(truth) - correct,
    }


def aggregate_subset_diagnostics(per_image_df: pd.DataFrame, model_col: str | None = 'model') -> pd.DataFrame:
    """Aggregate per-image IoU diagnostic rows across all 5 canonical test subsets."""
    if per_image_df.empty:
        return pd.DataFrame()

    sum_cols = [
        'ground_truth_objects', 'predicted_objects', 'correct', 'wrong_label',
        'immature_gt_objects', 'mature_gt_objects', 'overripe_gt_objects',
        'correct_immature', 'correct_mature', 'correct_overripe',
        'immature_to_mature', 'immature_to_overripe', 'mature_to_immature',
        'mature_to_overripe', 'overripe_to_mature',
        'unmatched_predictions', 'bg_fp_immature', 'bg_fp_mature', 'bg_fp_overripe',
        'missed_objects', 'missed_immature', 'missed_mature', 'missed_overripe',
        'FP', 'FN',
    ]
    present_cols = [c for c in sum_cols if c in per_image_df.columns]

    if model_col and model_col in per_image_df.columns:
        model_groups = [(m, per_image_df[per_image_df[model_col] == m]) for m in per_image_df[model_col].unique()]
    else:
        model_groups = [(None, per_image_df)]

    rows = []
    for model_name, mdf in model_groups:
        for subset in SUBSET_ORDER:
            mask = mdf.apply(
                lambda r: record_in_subset(
                    {'has_impurity': bool(r['has_impurity']), 'multi_object': bool(r['multi_object'])},
                    subset,
                ),
                axis=1,
            )
            sub = mdf[mask]
            totals = sub[present_cols].sum() if len(sub) else pd.Series({c: 0 for c in present_cols})
            n_imgs = len(sub)
            gt_total = int(totals.get('ground_truth_objects', 0))
            pred_total = int(totals.get('predicted_objects', 0))
            correct_total = int(totals.get('correct', 0))
            imm_gt = int(totals.get('immature_gt_objects', 0))
            imm_to_mat = int(totals.get('immature_to_mature', 0))
            bg_fp = int(totals.get('unmatched_predictions', 0))

            p_op = (correct_total / pred_total) if pred_total > 0 else None
            r_op = (correct_total / gt_total) if gt_total > 0 else None
            f1_op = (2.0 * p_op * r_op / (p_op + r_op)) if (p_op and r_op and (p_op + r_op) > 0) else (0.0 if (p_op == 0 or r_op == 0) else None)

            row = {}
            if model_name is not None:
                row['model'] = model_name
            row.update({
                'subset': subset,
                'subset_label': SUBSET_LABELS[subset],
                'images': n_imgs,
                **{c: int(totals[c]) if n_imgs else 0 for c in present_cols},
                'bg_fp_per_image': (bg_fp / n_imgs) if n_imgs > 0 else None,
                'immature_to_mature_rate': (imm_to_mat / imm_gt) if imm_gt > 0 else None,
                'op_immature_recall': (int(totals.get('correct_immature', 0)) / imm_gt) if imm_gt > 0 and 'correct_immature' in present_cols else None,
                'op_precision': p_op,
                'op_recall': r_op,
                'op_f1': f1_op,
            })
            rows.append(row)
    return pd.DataFrame(rows)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_yolo_test_subsets(data_dir: Path, stage_root: Path,
                            base_manifest_dir: Path | None = None,
                            subsets: tuple[str, ...] = ('clean', 'with_impurities', 'clean_single', 'clean_multi')) -> dict[str, Path]:
    """Create isolated YOLO data.yaml files for each test subset outside data_dir."""
    data_dir = Path(data_dir).resolve()
    stage_root = Path(stage_root).resolve()
    if data_dir in stage_root.parents or stage_root == data_dir:
        raise ValueError('stage_root must be outside data_dir to preserve audit_dataset() integrity.')

    manifest = resolve_test_manifest(data_dir, base_manifest_dir)
    test_rows = manifest['splits']['test']
    classified = [(rec, classify_test_source(rec['source'], box_count=len(rec['boxes']))) for rec in test_rows]

    yaml_paths: dict[str, Path] = {}
    for subset in subsets:
        sub_dir = stage_root / subset
        img_dst = sub_dir / 'images' / 'test'
        lbl_dst = sub_dir / 'labels' / 'test'
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        selected = [rec for rec, info in classified if record_in_subset(info, subset)]
        for rec in selected:
            src_img, src_lbl = resolve_export_pair(data_dir, rec)
            _link_or_copy(src_img, img_dst / src_img.name)
            _link_or_copy(src_lbl, lbl_dst / src_lbl.name)

        cfg = {
            'path': str(sub_dir),
            'train': 'images/test',
            'val': 'images/test',
            'test': 'images/test',
            'nc': len(NAMES),
            'names': dict(enumerate(NAMES)),
        }
        yaml_file = sub_dir / 'data.yaml'
        yaml_file.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        yaml_paths[subset] = yaml_file
    return yaml_paths


def _extract_val_metrics(det_metrics, subset: str, model_label: str) -> tuple[dict, list[dict]]:
    box = det_metrics.box
    mp, mr = float(box.mp), float(box.mr)
    f1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
    overall = {
        'model': model_label,
        'subset': subset,
        'subset_label': SUBSET_LABELS[subset],
        'map_precision': mp,
        'map_recall': mr,
        'map_f1': f1,
        'mAP50': float(box.map50),
        'mAP75': float(box.map75),
        'mAP50_95': float(box.map),
    }
    measured = {int(cid): idx for idx, cid in enumerate(box.ap_class_index)}
    nt_per_cls = getattr(det_metrics, 'nt_per_class', None)
    per_class = []
    for cid, cname in enumerate(NAMES):
        idx = measured.get(cid)
        p_val = float(box.p[idx]) if idx is not None else None
        r_val = float(box.r[idx]) if idx is not None else None
        f1_val = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val and r_val and (p_val + r_val) > 0) else (0.0 if idx is not None else None)
        per_class.append({
            'model': model_label,
            'subset': subset,
            'subset_label': SUBSET_LABELS[subset],
            'class_id': cid,
            'class': cname,
            'target_instances': int(nt_per_cls[cid]) if nt_per_cls is not None and len(nt_per_cls) > cid else None,
            'precision': p_val,
            'recall': r_val,
            'f1': f1_val,
            'mAP50': float(box.ap50[idx]) if idx is not None else None,
            'mAP50_95': float(box.ap[idx]) if idx is not None else None,
        })
    return overall, per_class


def compute_color_shift_diagnostics(export_dir: Path, base_manifest_dir: Path | None = None) -> pd.DataFrame:
    """Quantify central seed HSV and (G-R)/(G+R) shift across train, val, test(clean), and test(with_impurities)."""
    export_dir = Path(export_dir).resolve()
    manifest = resolve_test_manifest(export_dir, base_manifest_dir)

    groups = [
        ('train', 'train', lambda _info: True),
        ('val', 'val', lambda _info: True),
        ('test_clean', 'test', lambda info: not info['has_impurity']),
        ('test_with_impurities', 'test', lambda info: info['has_impurity']),
    ]
    rows = []
    for group_name, split_name, predicate in groups:
        split_dir = export_dir / 'images' / split_name
        if not split_dir.is_dir():
            continue
        samples_by_cls: dict[int, list[tuple[float, float, float, float]]] = {0: [], 1: [], 2: []}
        for rec in manifest['splits'][split_name]:
            info = classify_test_source(rec['source'], box_count=len(rec['boxes'])) if split_name == 'test' else {'has_impurity': False}
            if not predicate(info):
                continue
            img_path, _ = resolve_export_pair(export_dir, rec, split_name)
            if not img_path.is_file():
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            for cid, x1, y1, x2, y2 in rec['boxes']:
                w, h = x2 - x1, y2 - y1
                cx1, cy1 = int(x1 + 0.25 * w), int(y1 + 0.25 * h)
                cx2, cy2 = int(x2 - 0.25 * w), int(y2 - 0.25 * h)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                ph = hsv[cy1:cy2, cx1:cx2]
                pb = bgr[cy1:cy2, cx1:cx2].astype(np.float32)
                gr = float(np.median((pb[..., 1] - pb[..., 2]) / (pb[..., 1] + pb[..., 2] + 1e-5)))
                samples_by_cls[int(cid)].append((
                    float(np.median(ph[..., 0])),
                    float(np.median(ph[..., 1])),
                    float(np.median(ph[..., 2])),
                    gr,
                ))
        for cid, cname in enumerate(NAMES):
            vals = np.asarray(samples_by_cls[cid], dtype=np.float64)
            if len(vals) == 0:
                continue
            rows.append({
                'split_group': group_name,
                'class': cname,
                'boxes': len(vals),
                'hue_median': round(float(np.median(vals[:, 0])), 2),
                'hue_iqr': f"{np.percentile(vals[:, 0], 25):.1f}–{np.percentile(vals[:, 0], 75):.1f}",
                'sat_median': round(float(np.median(vals[:, 1])), 2),
                'sat_iqr': f"{np.percentile(vals[:, 1], 25):.1f}–{np.percentile(vals[:, 1], 75):.1f}",
                'val_median': round(float(np.median(vals[:, 2])), 2),
                'val_iqr': f"{np.percentile(vals[:, 2], 25):.1f}–{np.percentile(vals[:, 2], 75):.1f}",
                'green_red_index_median': round(float(np.median(vals[:, 3])), 4),
                'share_hue_ge_31': round(float((vals[:, 0] >= 31.0).mean()), 4),
                'share_sat_gt_210': round(float((vals[:, 1] > 210.0).mean()), 4),
            })
    return pd.DataFrame(rows)


def plot_subset_comparison(summary_df: pd.DataFrame, save_path: Path | None = None,
                           title_prefix: str = '') -> plt.Figure:
    """Plot Clean vs. Impurity mAP and error attribution (background FP & immature->mature rate)."""
    focus = summary_df[summary_df['subset'].isin(['clean', 'with_impurities', 'clean_single', 'clean_multi'])].copy()
    order = ['clean_single', 'clean_multi', 'clean', 'with_impurities']
    focus['order'] = focus['subset'].map({k: i for i, k in enumerate(order)})
    focus = focus.sort_values('order')

    short_labels = {
        'clean_single': 'Sạch\n(đơn hạt)',
        'clean_multi': 'Sạch\n(đa hạt)',
        'clean': 'Sạch\n(tổng 76 ảnh)',
        'with_impurities': 'Có tạp chất\n(26 ảnh)',
    }
    x_labels = [short_labels[s] for s in focus['subset']]
    x = np.arange(len(focus))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    width = 0.26
    if 'mAP50' in focus.columns and focus['mAP50'].notna().any():
        axes[0].bar(x - width, focus['mAP50'].fillna(0.0), width=width, label='mAP@50', color='#2563eb')
        axes[0].bar(x, focus['mAP50_95'].fillna(0.0), width=width, label='mAP@50:95', color='#0ea5e9')
        axes[0].bar(x + width, focus['op_precision'].fillna(0.0), width=width, label='Precision (conf=0.25)', color='#16a34a')
    else:
        axes[0].bar(x - width / 2, focus['op_precision'].fillna(0.0), width=width, label='Precision (conf=0.25)', color='#16a34a')
        axes[0].bar(x + width / 2, focus['op_recall'].fillna(0.0), width=width, label='Recall (conf=0.25)', color='#2563eb')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel('Chỉ số (0–1)')
    axes[0].set_title(f'{title_prefix}Chất lượng theo nhóm kịch bản test'.strip())
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis='y', alpha=0.25)

    ax2 = axes[1]
    bg_fp_img = focus['bg_fp_per_image'].fillna(0.0).to_numpy()
    imm_rate_pct = (focus['immature_to_mature_rate'].fillna(0.0) * 100.0).to_numpy()
    b1 = ax2.bar(x - 0.18, bg_fp_img, width=0.34, label='FP nền & tạp chất / ảnh', color='#dc2626')
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel('Số bbox bắt nhầm nền / ảnh', color='#dc2626')
    ax2.grid(axis='y', alpha=0.25)

    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x + 0.18, imm_rate_pct, width=0.34, label='Tỷ lệ immature → mature (%)', color='#d97706')
    ax2_r.set_ylabel('Nhầm immature → mature (%)', color='#d97706')
    ax2_r.set_ylim(0, max(100.0, float(imm_rate_pct.max() * 1.15) if len(imm_rate_pct) else 100.0))

    handles = [b1, b2]
    labels = ['FP nền & tạp chất / ảnh', 'Tỷ lệ immature → mature (%)']
    ax2.legend(handles, labels, loc='upper left', fontsize=8.5)
    ax2.set_title(f'{title_prefix}Phân rã lỗi tạp chất & nhầm immature → mature'.strip())

    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches='tight')
    return fig


def evaluate_validation_operating_point(
    model,
    data_dir: Path,
    model_label: str = '',
    splits: tuple[str, ...] = ('val', 'val_dense'),
    imgsz: int = 2048,
    device: str = 'cpu',
    diag_conf: float = 0.25,
    diag_iou: float = 0.45,
    match_iou: float = 0.5,
    max_det: int = 1000,
    out_csv: Path | None = None,
) -> pd.DataFrame:
    """Audit single-label operating-point (.predict conf=0.25) class recall & hard-negative FP on validation splits.

    Strictly forbids 'test' so checkpoint selection exposes argmax class-competition collapse (e.g. immature -> mature)
    that Ultralytics .val(conf=0.001, multi_label=True) hides, without ever touching the held-out test split.
    """
    data_dir = Path(data_dir).resolve()
    if any(sp not in ('val', 'val_dense', 'val_combined', 'val_real_multi') for sp in splits):
        raise ValueError('evaluate_validation_operating_point is strictly for validation splits; never pass test.')

    summary_rows = []
    per_image_rows = []
    complete_file = data_dir / 'complete_manifest.json'
    complete = json.loads(complete_file.read_text()) if complete_file.is_file() else None
    for sp in splits:
        if sp=='val_real_multi' and complete is None:
            raise ValueError('Real multi validation requires complete_manifest.json')
        if complete is not None:
            records = complete['splits']['val']
            if sp == 'val': records = [r for r in records if r['kind'].startswith('real_')]
            elif sp == 'val_dense': records = [r for r in records if r['kind'] == 'synthetic_multi']
            elif sp == 'val_real_multi': records = [r for r in records if r['kind'] == 'real_multi']
            pairs = [(data_dir/r['image'], data_dir/r['label']) for r in records]
        else:
            img_dir, lbl_dir = data_dir/'images'/sp, data_dir/'labels'/sp
            pairs = [(p, lbl_dir/p.relative_to(img_dir).with_suffix('.txt')) for p in sorted(img_dir.rglob('*'))
                     if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        if not pairs:
            continue

        diags = []
        hardneg_imgs, hardneg_fps = 0, 0
        for index, (img_path, lbl_path) in enumerate(pairs,1):
            with Image.open(img_path) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
                w, h = rgb.shape[1], rgb.shape[0]
            if not lbl_path.is_file():raise FileNotFoundError(f'Missing validation label: {lbl_path}')
            truth = []
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding='utf-8').splitlines():
                    if not line.strip():
                        continue
                    cid, xc, yc, bw, bh = map(float, line.split())
                    truth.append([
                        int(cid),
                        (xc - bw / 2.0) * w,
                        (yc - bh / 2.0) * h,
                        (xc + bw / 2.0) * w,
                        (yc + bh / 2.0) * h,
                    ])
            res = model.predict(
                source=rgb[..., ::-1].copy(),
                imgsz=imgsz,
                device=device,
                conf=diag_conf,
                iou=diag_iou,
                max_det=max_det,
                agnostic_nms=False,
                augment=False,
                verbose=False,
            )[0]
            predictions = [
                [int(cid), *coords, float(conf_score)]
                for coords, cid, conf_score in zip(
                    res.boxes.xyxy.cpu().tolist(),
                    res.boxes.cls.cpu().tolist(),
                    res.boxes.conf.cpu().tolist(),
                )
            ] if res.boxes is not None and len(res.boxes) else []
            d = summarize_image_diagnostics(predictions, truth, match_iou=match_iou)
            diags.append(d)
            per_image_rows.append(dict(val_split=sp,image=str(img_path),**d))
            if index % 25 == 0 or index == len(pairs):
                print(f'Validation operating point {sp}: {index}/{len(pairs)}',flush=True)
            if len(truth) == 0:
                hardneg_imgs += 1
                hardneg_fps += len(predictions)

        df_sp = pd.DataFrame(diags)
        tot = df_sp.sum()
        n_imgs = len(df_sp)
        gt_total = int(tot['ground_truth_objects'])
        pred_total = int(tot['predicted_objects'])
        correct_total = int(tot['correct'])
        imm_gt = int(tot['immature_gt_objects'])
        mat_gt = int(tot['mature_gt_objects'])
        ove_gt = int(tot['overripe_gt_objects'])

        # Count wrong-class boxes both as a false positive for the predicted class
        # and a false negative for the true class; misses/extra boxes remain errors.
        class_metrics = {}
        for cname, gt_count in zip(NAMES, (imm_gt, mat_gt, ove_gt)):
            tp = int(tot[f'correct_{cname}'])
            pred_count = int(tot[f'predicted_{cname}'])
            class_metrics[f'op_{cname}_precision'] = tp / pred_count if pred_count else 0.0
            class_metrics[f'op_{cname}_f1'] = 2 * tp / (gt_count + pred_count) if gt_count + pred_count else 0.0
        class_metrics['op_macro_f1'] = sum(class_metrics[f'op_{c}_f1'] for c in NAMES) / len(NAMES)

        p_op = (correct_total / pred_total) if pred_total > 0 else None
        r_op = (correct_total / gt_total) if gt_total > 0 else None
        f1_op = (2.0 * p_op * r_op / (p_op + r_op)) if (p_op and r_op and (p_op + r_op) > 0) else 0.0
        summary_rows.append({
            'model': model_label or 'detector',
            'val_split': sp,
            'images': n_imgs,
            'hardneg_empty_images': hardneg_imgs,
            'ground_truth_objects': gt_total,
            'predicted_objects': pred_total,
            'op_precision': p_op,
            'op_recall': r_op,
            'op_f1': f1_op,
            **class_metrics,
            'op_immature_recall': (int(tot['correct_immature']) / imm_gt) if imm_gt > 0 else None,
            'op_mature_recall': (int(tot['correct_mature']) / mat_gt) if mat_gt > 0 else None,
            'op_overripe_recall': (int(tot['correct_overripe']) / ove_gt) if ove_gt > 0 else None,
            'immature_to_mature_rate': (int(tot['immature_to_mature']) / imm_gt) if imm_gt > 0 else None,
            'mature_to_immature_rate': (int(tot['mature_to_immature']) / mat_gt) if mat_gt > 0 else None,
            'immature_gt_objects': imm_gt,
            'mature_gt_objects': mat_gt,
            'immature_to_mature': int(tot['immature_to_mature']),
            'mature_to_immature': int(tot['mature_to_immature']),
            'missed_immature': int(tot['missed_immature']),
            'missed_mature': int(tot['missed_mature']),
            'conf': diag_conf,
            'nms_iou': diag_iou,
            'match_iou': match_iou,
            'bg_fp_per_image': float(tot['unmatched_predictions']) / n_imgs if n_imgs > 0 else 0.0,
            'hardneg_fp_per_empty_image': (hardneg_fps / hardneg_imgs) if hardneg_imgs > 0 else None,
        })

    out_df = pd.DataFrame(summary_rows)
    if out_csv is not None and not out_df.empty:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv, index=False)
        pd.DataFrame(per_image_rows).to_csv(out_csv.with_name(out_csv.stem+'_per_image.csv'),index=False)
    return out_df


def evaluate_model_on_test_subsets(
    model,
    model_label: str,
    data_dir: Path,
    out_dir: Path,
    base_manifest_dir: Path | None = None,
    all_val_metrics=None,
    imgsz: int = 2048,
    batch: int = 1,
    device: str = 'cpu',
    map_conf: float = 0.001,
    map_iou: float = 0.7,
    diag_conf: float = 0.25,
    diag_iou: float = 0.45,
    match_iou: float = 0.5,
    max_det: int = 1000,
    cleanup_stage: bool = True,
) -> dict:
    """Run stratified test evaluation (mAP + conf=0.25 object error attribution) without altering training data."""
    data_dir = Path(data_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = resolve_test_manifest(data_dir, base_manifest_dir)
    test_rows = manifest['splits']['test']

    # 1. Single-pass operating-point diagnostics (conf=diag_conf, iou=diag_iou) across all 102 test images.
    per_image_rows = []
    for rec in test_rows:
        stem = rec['id']
        img_path, lbl_path = resolve_export_pair(data_dir, rec)
        with Image.open(img_path) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
            w, h = rgb.shape[1], rgb.shape[0]
        # Read exact YOLO normalized labels from export so letterboxed/preprocessed coordinates always match image pixels.
        truth = []
        for line in lbl_path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            cid, xc, yc, bw, bh = map(float, line.split())
            truth.append([
                int(cid),
                (xc - bw / 2.0) * w,
                (yc - bh / 2.0) * h,
                (xc + bw / 2.0) * w,
                (yc + bh / 2.0) * h,
            ])

        res = model.predict(
            source=rgb[..., ::-1].copy(),
            imgsz=imgsz,
            device=device,
            conf=diag_conf,
            iou=diag_iou,
            max_det=max_det,
            agnostic_nms=False,
            augment=False,
            verbose=False,
        )[0]
        predictions = [
            [int(cid), *coords, float(conf_score)]
            for coords, cid, conf_score in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.cls.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
            )
        ]
        info = classify_test_source(rec['source'], box_count=len(truth))
        diag = summarize_image_diagnostics(predictions, truth, match_iou=match_iou)
        per_image_rows.append({
            'model': model_label,
            'id': stem,
            'source': rec['source'],
            **info,
            **diag,
        })

    per_image_df = pd.DataFrame(per_image_rows)
    diag_summary_df = aggregate_subset_diagnostics(per_image_df, model_col='model')

    # 2. Official PR-curve / mAP evaluation per subset via isolated staged YAMLs outside data_dir.
    stage_root = out_dir / '_subset_eval_stage'
    sub_names = ('clean', 'with_impurities', 'clean_single', 'clean_multi')
    yaml_map = stage_yolo_test_subsets(data_dir, stage_root, base_manifest_dir=base_manifest_dir, subsets=sub_names)

    map_overall_rows = []
    map_class_rows = []
    try:
        if all_val_metrics is not None:
            ov, cls_rows = _extract_val_metrics(all_val_metrics, 'all', model_label)
        else:
            all_metrics = model.val(
                data=str(data_dir / 'data.yaml'),
                split='test',
                imgsz=imgsz,
                batch=batch,
                device=device,
                workers=0,
                plots=False,
                conf=map_conf,
                iou=map_iou,
                max_det=max_det,
                agnostic_nms=False,
                augment=False,
                project=str(out_dir / 'subsets'),
                name='all',
                exist_ok=True,
                verbose=False,
            )
            ov, cls_rows = _extract_val_metrics(all_metrics, 'all', model_label)
        map_overall_rows.append(ov)
        map_class_rows.extend(cls_rows)

        for subset in sub_names:
            sub_metrics = model.val(
                data=str(yaml_map[subset]),
                split='test',
                imgsz=imgsz,
                batch=batch,
                device=device,
                workers=0,
                plots=True,
                conf=map_conf,
                iou=map_iou,
                max_det=max_det,
                agnostic_nms=False,
                augment=False,
                project=str(out_dir / 'subsets'),
                name=subset,
                exist_ok=True,
                verbose=False,
            )
            ov, cls_rows = _extract_val_metrics(sub_metrics, subset, model_label)
            map_overall_rows.append(ov)
            map_class_rows.extend(cls_rows)
    finally:
        if cleanup_stage and stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)

    map_df = pd.DataFrame(map_overall_rows)
    per_class_df = pd.DataFrame(map_class_rows)
    merged_summary = pd.merge(
        map_df,
        diag_summary_df.drop(columns=['subset_label']),
        on=['model', 'subset'],
        how='outer',
    )
    merged_summary['order'] = merged_summary['subset'].map({k: i for i, k in enumerate(SUBSET_ORDER)})
    merged_summary = merged_summary.sort_values('order').drop(columns=['order']).reset_index(drop=True)

    color_source_dir = Path(base_manifest_dir).resolve() if base_manifest_dir else data_dir
    color_df = compute_color_shift_diagnostics(color_source_dir, base_manifest_dir=base_manifest_dir)

    # 3. Persist artifacts for report & Colab backup.
    merged_summary.to_csv(out_dir / 'test_subset_summary.csv', index=False)
    per_class_df.to_csv(out_dir / 'test_subset_per_class.csv', index=False)
    per_image_df.to_csv(out_dir / 'test_subset_per_image.csv', index=False)
    if not color_df.empty:
        color_df.to_csv(out_dir / 'color_shift_diagnostics.csv', index=False)
    fig_path = out_dir / 'test_subset_comparison.png'
    fig = plot_subset_comparison(merged_summary, save_path=fig_path, title_prefix=f'{model_label} — ')
    plt.close(fig)

    return {
        'summary': merged_summary,
        'per_class': per_class_df,
        'per_image': per_image_df,
        'color_shift': color_df,
        'plot_path': fig_path,
    }
