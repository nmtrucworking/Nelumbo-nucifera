"""Synthesize leak-free dense multi-seed training and validation scenes from single-seed splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    from .lotus_dataset import NAMES, audit_dataset, digest, signature, yolo_text
except ImportError:
    from lotus_dataset import NAMES, audit_dataset, digest, signature, yolo_text

SYNTHESIS_POLICY = 'dense_cut_paste_split_isolated_v1'


def _extract_seed_cutout(image_bgr: np.ndarray, box: list[float], min_fg_ratio: float = 0.45,
                         max_fg_ratio: float = 0.92, border_margin: int = 2) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract an individual seed RGB patch and soft alpha mask strictly from its ground-truth box."""
    h_img, w_img = image_bgr.shape[:2]
    _, x1, y1, x2, y2 = box
    ix1, iy1, ix2, iy2 = int(math.floor(x1)), int(math.floor(y1)), int(math.ceil(x2)), int(math.ceil(y2))
    if ix1 <= border_margin or iy1 <= border_margin or ix2 >= w_img - border_margin or iy2 >= h_img - border_margin:
        return None
    bw, bh = ix2 - ix1, iy2 - iy1
    if bw < 24 or bh < 24 or (max(bw, bh) / max(1, min(bw, bh))) > 1.65:
        return None

    pad = max(16, min(32, int(round(0.1 * max(bw, bh)))))
    px1, py1 = max(0, ix1 - pad), max(0, iy1 - pad)
    px2, py2 = min(w_img, ix2 + pad), min(h_img, iy2 + pad)
    patch = image_bgr[py1:py2, px1:px2]

    scale = min(1.0, 256.0 / max(patch.shape[:2]))
    small = cv2.resize(patch, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else patch
    bx1 = max(1, int(round((ix1 - px1) * scale)))
    by1 = max(1, int(round((iy1 - py1) * scale)))
    bx2 = min(small.shape[1] - 2, int(round((ix2 - px1) * scale)))
    by2 = min(small.shape[0] - 2, int(round((iy2 - py1) * scale)))
    if bx2 - bx1 < 6 or by2 - by1 < 6:
        return None

    gc_mask = np.zeros(small.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (bx1, by1, bx2 - bx1, by2 - by1)
    try:
        cv2.grabCut(small, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    fg_small[:by1, :] = 0
    fg_small[by2:, :] = 0
    fg_small[:, :bx1] = 0
    fg_small[:, bx2:] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_small, connectivity=8)
    if num_labels <= 1:
        return None
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg_small = (labels == largest_label).astype(np.uint8)

    fg_ratio = float(fg_small[by1:by2, bx1:bx2].sum()) / max(1, (bx2 - bx1) * (by2 - by1))
    if not (min_fg_ratio <= fg_ratio <= max_fg_ratio):
        return None

    # Refine full-resolution mask inside tight bbox with morphological closing and soft edge feathering.
    full_fg = cv2.resize(fg_small * 255, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_LINEAR)
    local_fg = full_fg[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
    local_bgr = patch[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]

    binary = (local_fg >= 128).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Slightly erode boundary so bright paper fringes do not form halos on dark or overlapping seeds.
    binary = cv2.erode(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    alpha = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (5, 5), 1.0)
    alpha[binary == 0] *= 0.35
    alpha = np.clip(alpha, 0.0, 1.0)
    if (alpha > 0.5).sum() < 100:
        return None
    return local_bgr.copy(), alpha


def _extract_clean_background(image_bgr: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
    """Inpaint all foreground seed boxes out of a source image to recover a clean paper background."""
    h_img, w_img = image_bgr.shape[:2]
    inpaint_mask = np.zeros((h_img, w_img), np.uint8)
    for _, x1, y1, x2, y2 in boxes:
        pad = 24
        ix1, iy1 = max(0, int(math.floor(x1)) - pad), max(0, int(math.floor(y1)) - pad)
        ix2, iy2 = min(w_img, int(math.ceil(x2)) + pad), min(h_img, int(math.ceil(y2)) + pad)
        inpaint_mask[iy1:iy2, ix1:ix2] = 255
    # Work at 512px for fast smooth background recovery, then upscale seamlessly.
    small_bgr = cv2.resize(image_bgr, (512, 512), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(inpaint_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
    clean_small = cv2.inpaint(small_bgr, small_mask, inpaintRadius=15, flags=cv2.INPAINT_TELEA)
    return cv2.resize(clean_small, (w_img, h_img), interpolation=cv2.INTER_LINEAR)


def _prepare_pool(base_dir: Path, split: str, max_backgrounds: int = 80) -> tuple[list[dict], list[np.ndarray]]:
    """Collect seed cutouts and clean backgrounds strictly from a single split."""
    manifest = json.loads((base_dir / 'manifest.json').read_text())
    cutouts: list[dict] = []
    backgrounds: list[np.ndarray] = []
    for idx, rec in enumerate(manifest['splits'][split]):
        im_path = base_dir / 'images' / split / (rec['id'] + '.jpg')
        img = cv2.imread(str(im_path))
        if img is None:
            continue
        if idx < max_backgrounds and not rec.get('source', '').startswith('test/'):
            backgrounds.append(_extract_clean_background(img, rec['boxes']))
        for box in rec['boxes']:
            extracted = _extract_seed_cutout(img, box)
            if extracted is None:
                continue
            patch_bgr, alpha = extracted
            cutouts.append({
                'class_id': int(box[0]),
                'bgr': patch_bgr,
                'alpha': alpha,
                'source_id': rec['id'],
            })
    if not cutouts:
        raise ValueError(f'No valid cutouts extracted from split {split}')
    if not backgrounds:
        # Fallback neutral paper background if split had fewer records.
        h, w = 2048, 2048
        backgrounds.append(np.full((h, w, 3), 170, dtype=np.uint8))
    return cutouts, backgrounds


def _rotate_and_scale_cutout(cutout: dict, scale: float, angle_deg: float,
                             brightness_gain: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale, rotate, and apply subtle brightness jitter to a seed patch and alpha mask."""
    bgr = cutout['bgr']
    alpha = cutout['alpha']
    h, w = bgr.shape[:2]
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    s_bgr = cv2.resize(bgr, (nw, nh), interpolation=interp)
    s_alpha = cv2.resize(alpha, (nw, nh), interpolation=interp)

    if abs(brightness_gain - 1.0) > 1e-3:
        s_bgr = np.clip(s_bgr.astype(np.float32) * brightness_gain, 0, 255).astype(np.uint8)

    center = (nw / 2.0, nh / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a, sin_a = abs(rot_mat[0, 0]), abs(rot_mat[0, 1])
    rw = max(16, int(math.ceil(nh * sin_a + nw * cos_a)))
    rh = max(16, int(math.ceil(nh * cos_a + nw * sin_a)))
    rot_mat[0, 2] += (rw / 2.0) - center[0]
    rot_mat[1, 2] += (rh / 2.0) - center[1]

    r_bgr = cv2.warpAffine(s_bgr, rot_mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    r_alpha = cv2.warpAffine(s_alpha, rot_mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    r_alpha = np.clip(r_alpha, 0.0, 1.0)

    ys, xs = np.where(r_alpha > 0.15)
    if len(xs) == 0 or len(ys) == 0:
        return r_bgr, r_alpha
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return r_bgr[y0:y1, x0:x1], r_alpha[y0:y1, x0:x1]


def _make_canvas(backgrounds: list[np.ndarray], size: int, rng: random.Random) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build a natural background canvas, optionally including letterbox borders matching held-out framing."""
    bg = rng.choice(backgrounds)
    if bg.shape[0] != size or bg.shape[1] != size:
        bg = cv2.resize(bg, (size, size), interpolation=cv2.INTER_LINEAR)
    canvas = bg.copy()
    if rng.random() < 0.5:
        canvas = cv2.flip(canvas, 1)
    if rng.random() < 0.5:
        canvas = cv2.flip(canvas, 0)

    # Subtle brightness & gentle spatial gradient so the detector does not memorize one exact background gray value.
    gain = rng.uniform(0.90, 1.12)
    shift = rng.uniform(-10.0, 10.0)
    grad_x = np.linspace(rng.uniform(-8, 8), rng.uniform(-8, 8), size, dtype=np.float32)[None, :, None]
    grad_y = np.linspace(rng.uniform(-8, 8), rng.uniform(-8, 8), size, dtype=np.float32)[:, None, None]
    canvas = np.clip(canvas.astype(np.float32) * gain + shift + grad_x + grad_y, 0, 255).astype(np.uint8)

    active_box = (0, 0, size, size)
    # 25% chance to simulate 4:3 or 3:4 letterbox gray margins (114, 114, 114).
    roll = rng.random()
    if roll < 0.13:
        bar = int(round(size * rng.uniform(0.10, 0.14)))
        canvas[:bar, :] = 114
        canvas[size - bar:, :] = 114
        active_box = (0, bar, size, size - bar)
    elif roll < 0.25:
        bar = int(round(size * rng.uniform(0.10, 0.14)))
        canvas[:, :bar] = 114
        canvas[:, size - bar:] = 114
        active_box = (bar, 0, size - bar, size)
    return canvas, active_box


def _synthesize_scene(cutouts_by_class: dict[int, list[dict]], backgrounds: list[np.ndarray],
                      size: int, rng: random.Random, regime: str,
                      scale_range: tuple[float, float]) -> tuple[np.ndarray, list[list[float]]]:
    """Compose one multi-seed synthetic image and return (image_bgr, exact pixel boxes)."""
    canvas, (ax1, ay1, ax2, ay2) = _make_canvas(backgrounds, size, rng)
    aw, ah = ax2 - ax1, ay2 - ay1

    if regime == 'negative':
        return canvas, []
    if regime == 'sparse_small':
        target_count = rng.randint(1, 4)
    elif regime == 'mixed':
        target_count = rng.randint(5, 16)
    else:  # 'cluster'
        target_count = rng.randint(10, 26)

    # Light direction for subtle physical contact shadows.
    shadow_dx = rng.randint(-8, 8)
    shadow_dy = rng.randint(3, 12)
    shadow_strength = rng.uniform(0.14, 0.24)

    # Choose class mixture mode: sometimes mixed all classes, sometimes mostly 2 similar classes (immature + mature).
    mix_mode = rng.random()
    if mix_mode < 0.60:
        weights = [1.0, 1.0, 1.0]
    elif mix_mode < 0.85:
        weights = [1.4, 1.4, 0.3]
    else:
        dominant = rng.randint(0, 2)
        weights = [2.5 if c == dominant else 0.4 for c in range(3)]
    available_classes = [c for c in range(3) if cutouts_by_class.get(c)]
    class_weights = [weights[c] for c in available_classes]

    cluster_centers = []
    if regime == 'cluster':
        n_clusters = 1 if rng.random() < 0.7 else 2
        for _ in range(n_clusters):
            cx = rng.uniform(ax1 + 0.25 * aw, ax2 - 0.25 * aw)
            cy = rng.uniform(ay1 + 0.25 * ah, ay2 - 0.25 * ah)
            cluster_centers.append((cx, cy))

    owner_map = np.full((size, size), -1, dtype=np.int32)
    placed_records: list[dict] = []

    base_scale = rng.uniform(*scale_range)
    max_attempts = target_count * 6
    for _ in range(max_attempts):
        if len(placed_records) >= target_count:
            break
        cid = rng.choices(available_classes, weights=class_weights, k=1)[0]
        cutout = rng.choice(cutouts_by_class[cid])
        scale = base_scale * rng.uniform(0.82, 1.15)
        angle = rng.uniform(0.0, 360.0)
        b_gain = rng.uniform(0.92, 1.08)
        patch_bgr, alpha = _rotate_and_scale_cutout(cutout, scale, angle, b_gain)
        ph, pw = patch_bgr.shape[:2]
        if pw >= aw - 16 or ph >= ah - 16:
            continue

        margin = 12
        x_min, x_max = ax1 + margin, ax2 - pw - margin
        y_min, y_max = ay1 + margin, ay2 - ph - margin
        if x_min >= x_max or y_min >= y_max:
            continue

        # Propose placement coordinate.
        placed_ok = False
        for _try in range(18):
            if regime == 'cluster' and placed_records and rng.random() < 0.88:
                # Anchor near an existing seed or cluster center so seeds touch or slightly pack.
                anchor = rng.choice(placed_records)
                acx, acy = anchor['cx'], anchor['cy']
                ar = 0.5 * math.sqrt(anchor['w'] ** 2 + anchor['h'] ** 2) * 0.75
                nr = 0.5 * math.sqrt(pw ** 2 + ph ** 2) * 0.75
                dist = rng.uniform(0.74 * (ar + nr), 1.15 * (ar + nr))
                theta = rng.uniform(0.0, 2.0 * math.pi)
                px = int(round(acx + dist * math.cos(theta) - pw / 2.0))
                py = int(round(acy + dist * math.sin(theta) - ph / 2.0))
            elif cluster_centers and rng.random() < 0.8:
                ccx, ccy = rng.choice(cluster_centers)
                px = int(round(ccx + rng.gauss(0, 0.14 * aw) - pw / 2.0))
                py = int(round(ccy + rng.gauss(0, 0.14 * ah) - ph / 2.0))
            else:
                px = rng.randint(x_min, x_max)
                py = rng.randint(y_min, y_max)

            if not (x_min <= px <= x_max and y_min <= py <= y_max):
                continue

            fg_local = alpha > 0.5
            fg_area = int(fg_local.sum())
            if fg_area < 80:
                continue

            # Check overlap against already placed seeds so no existing seed is heavily occluded (>28%).
            roi_owner = owner_map[py:py + ph, px:px + pw]
            overlapped_ids, counts = np.unique(roi_owner[fg_local], return_counts=True)
            too_occluded = False
            for oid, cnt in zip(overlapped_ids, counts):
                if oid < 0:
                    continue
                prev = placed_records[oid]
                remaining = prev['visible_area'] - int(cnt)
                if remaining / prev['orig_area'] < 0.72:
                    too_occluded = True
                    break
            if too_occluded:
                continue

            # Update visibility and composite onto canvas.
            for oid, cnt in zip(overlapped_ids, counts):
                if oid >= 0:
                    placed_records[oid]['visible_area'] -= int(cnt)

            # Soft contact shadow beneath the pasted seed.
            sx1 = max(ax1, px + shadow_dx - 8)
            sy1 = max(ay1, py + shadow_dy - 8)
            sx2 = min(ax2, px + pw + shadow_dx + 8)
            sy2 = min(ay2, py + ph + shadow_dy + 8)
            if sx2 > sx1 and sy2 > sy1:
                sh_mask = np.zeros((sy2 - sy1, sx2 - sx1), dtype=np.float32)
                ox = px + shadow_dx - sx1
                oy = py + shadow_dy - sy1
                src_x1, src_y1 = max(0, -ox), max(0, -oy)
                dst_x1, dst_y1 = max(0, ox), max(0, oy)
                copy_w = min(pw - src_x1, sh_mask.shape[1] - dst_x1)
                copy_h = min(ph - src_y1, sh_mask.shape[0] - dst_y1)
                if copy_w > 0 and copy_h > 0:
                    sh_mask[dst_y1:dst_y1 + copy_h, dst_x1:dst_x1 + copy_w] = alpha[src_y1:src_y1 + copy_h, src_x1:src_x1 + copy_w]
                    sh_blur = cv2.GaussianBlur(sh_mask, (15, 15), 4.0) * shadow_strength
                    sh_roi = canvas[sy1:sy2, sx1:sx2].astype(np.float32)
                    canvas[sy1:sy2, sx1:sx2] = np.clip(sh_roi * (1.0 - sh_blur[..., None]), 0, 255).astype(np.uint8)

            # Alpha blend the seed itself.
            roi = canvas[py:py + ph, px:px + pw].astype(np.float32)
            a3 = alpha[..., None]
            blended = patch_bgr.astype(np.float32) * a3 + roi * (1.0 - a3)
            canvas[py:py + ph, px:px + pw] = np.clip(blended, 0, 255).astype(np.uint8)

            inst_id = len(placed_records)
            roi_owner[fg_local] = inst_id
            placed_records.append({
                'class_id': cid,
                'orig_area': fg_area,
                'visible_area': fg_area,
                'cx': px + pw / 2.0,
                'cy': py + ph / 2.0,
                'w': pw,
                'h': ph,
            })
            placed_ok = True
            break
        if not placed_ok:
            continue

    # Recompute exact tight axis-aligned bounding boxes from the final visible pixel mask of each instance.
    boxes: list[list[float]] = []
    for inst_id, rec in enumerate(placed_records):
        ys, xs = np.where(owner_map == inst_id)
        if len(xs) < 40 or len(ys) < 40:
            continue
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            boxes.append([rec['class_id'], x1, y1, x2, y2])
    return canvas, boxes


def _copy_split(base_dir: Path, stage: Path, src_split: str, dst_split: str, manifest: dict) -> list[dict]:
    """Copy untouched split images/labels into destination export without altering hashes or IDs."""
    (stage / 'images' / dst_split).mkdir(parents=True, exist_ok=True)
    (stage / 'labels' / dst_split).mkdir(parents=True, exist_ok=True)
    copied = []
    for rec in manifest['splits'][src_split]:
        img_name = rec['id'] + '.jpg'
        lbl_name = rec['id'] + '.txt'
        shutil.copy2(base_dir / 'images' / src_split / img_name, stage / 'images' / dst_split / img_name)
        shutil.copy2(base_dir / 'labels' / src_split / lbl_name, stage / 'labels' / dst_split / lbl_name)
        copied.append(rec)
    return copied


def _write_synth_split(stage: Path, split_name: str, cutouts: list[dict], backgrounds: list[np.ndarray],
                       count: int, size: int, seed: int, scale_range: tuple[float, float]) -> list[dict]:
    """Generate and write synthetic multi-seed images/labels for a single isolated split."""
    (stage / 'images' / split_name).mkdir(parents=True, exist_ok=True)
    (stage / 'labels' / split_name).mkdir(parents=True, exist_ok=True)
    by_class: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    for c in cutouts:
        by_class[c['class_id']].append(c)

    rng = random.Random(seed)
    regimes = (['cluster'] * 45) + (['mixed'] * 40) + (['sparse_small'] * 11) + (['negative'] * 4)
    records = []
    for i in range(count):
        regime = regimes[i % len(regimes)]
        if i == 0:
            regime = 'cluster'
        img_bgr, boxes = _synthesize_scene(by_class, backgrounds, size, rng, regime, scale_range)
        stem = f'synth_{split_name}_{i:04d}'
        img_path = stage / 'images' / split_name / (stem + '.jpg')
        lbl_path = stage / 'labels' / split_name / (stem + '.txt')
        cv2.imwrite(str(img_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        record = {'id': stem, 'width': size, 'height': size, 'boxes': boxes,
                  'classes': [int(b[0]) for b in boxes], 'regime': regime,
                  'sha256': digest(img_path)}
        lbl_path.write_text(yolo_text(record))
        records.append(record)
        if (i + 1) % 100 == 0 or (i + 1) == count:
            print(f'Synthesized {split_name}: {i + 1}/{count}', flush=True)
    return records


def _write_yaml_configs(output: Path) -> None:
    """Write training, pure-real validation, and dense-validation YAML configs."""
    resolved = str(output.resolve())
    configs = {
        'data.yaml': {
            'path': resolved, 'train': 'images/train', 'val': 'images/val_combined', 'test': 'images/test',
            'nc': 3, 'names': dict(enumerate(NAMES)),
        },
        'data_val_real.yaml': {
            'path': resolved, 'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
            'nc': 3, 'names': dict(enumerate(NAMES)),
        },
        'data_val_dense.yaml': {
            'path': resolved, 'train': 'images/train', 'val': 'images/val_dense', 'test': 'images/test',
            'nc': 3, 'names': dict(enumerate(NAMES)),
        },
    }
    for filename, cfg in configs.items():
        (output / filename).write_text(yaml.safe_dump(cfg, sort_keys=False))


def prepare_dense_dataset(base_dir: Path, output: Path, train_synth_count: int = 500,
                          val_synth_count: int = 60, size: int = 2048, seed: int = 42) -> dict:
    """Build or verify a split-isolated dense multi-seed YOLO export without modifying base_dir or touching test."""
    base_dir, output = Path(base_dir).resolve(), Path(output).resolve()
    base_manifest, base_fingerprint = audit_dataset(base_dir)
    settings = {
        'policy': SYNTHESIS_POLICY,
        'source_fingerprint': base_fingerprint,
        'train_synth_count': train_synth_count,
        'val_synth_count': val_synth_count,
        'size': size,
        'seed': seed,
    }
    manifest_file = output / 'synthesis_manifest.json'
    if output.exists() and manifest_file.is_file():
        existing = json.loads(manifest_file.read_text())
        if all(existing.get(k) == v for k, v in settings.items()):
            _write_yaml_configs(output)
            print('Dùng dense dataset đã tổng hợp sẵn; đã xác minh source_fingerprint và cập nhật data.yaml.')
            return existing
        raise ValueError(f'Dense dataset cache at {output} has different settings or stale source; choose a new output or remove old cache.')

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.lotus-dense-', dir=output.parent))
    try:
        # 1. Extract strictly split-isolated cutouts & backgrounds (train-only and val-only; test is NEVER inspected).
        train_cutouts, train_bgs = _prepare_pool(base_dir, 'train')
        val_cutouts, val_bgs = _prepare_pool(base_dir, 'val')

        # 2. Copy untouched real train, val, and test splits.
        real_train = _copy_split(base_dir, stage, 'train', 'train', base_manifest)
        real_val = _copy_split(base_dir, stage, 'val', 'val', base_manifest)
        real_test = _copy_split(base_dir, stage, 'test', 'test', base_manifest)

        # 3. Synthesize dense multi-seed scenes strictly inside each split.
        # In crop2048, train seeds have median ~435px (scale 0.28..0.85 -> ~122..370px);
        # val seeds are letterboxed median ~318px (scale 0.40..1.10 -> ~127..350px).
        synth_train = _write_synth_split(stage, 'train', train_cutouts, train_bgs,
                                         train_synth_count, size, seed, scale_range=(0.28, 0.85))
        synth_val = _write_synth_split(stage, 'val_dense', val_cutouts, val_bgs,
                                       val_synth_count, size, seed + 1000, scale_range=(0.40, 1.10))

        # 4. Build val_combined (real val + dense val) for checkpoint selection across both single- and multi-seed.
        (stage / 'images' / 'val_combined').mkdir(parents=True, exist_ok=True)
        (stage / 'labels' / 'val_combined').mkdir(parents=True, exist_ok=True)
        for folder in ('val', 'val_dense'):
            for img_file in (stage / 'images' / folder).glob('*.jpg'):
                shutil.copy2(img_file, stage / 'images' / 'val_combined' / img_file.name)
                lbl_file = stage / 'labels' / folder / (img_file.stem + '.txt')
                shutil.copy2(lbl_file, stage / 'labels' / 'val_combined' / lbl_file.name)

        # 5. Assert zero cross-split leakage by source ID.
        train_sources = {c['source_id'] for c in train_cutouts}
        val_sources = {c['source_id'] for c in val_cutouts}
        test_sources = {r['id'] for r in real_test}
        assert train_sources.isdisjoint(val_sources)
        assert train_sources.isdisjoint(test_sources)
        assert val_sources.isdisjoint(test_sources)

        _write_yaml_configs(stage)
        result = {
            **settings,
            'names': NAMES,
            'counts': {
                'train_real': len(real_train),
                'train_synth': len(synth_train),
                'train_total': len(real_train) + len(synth_train),
                'val_real': len(real_val),
                'val_dense': len(synth_val),
                'val_combined': len(real_val) + len(synth_val),
                'test': len(real_test),
            },
            'cutouts_extracted': {'train': len(train_cutouts), 'val': len(val_cutouts)},
            'class_counts_train_synth': dict(Counter(c for r in synth_train for c in r['classes'])),
            'class_counts_val_dense': dict(Counter(c for r in synth_val for c in r['classes'])),
        }
        result['synthesis_fingerprint'] = signature(result)
        (stage / 'synthesis_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
        if output.exists():
            shutil.rmtree(output)
        stage.rename(output)
        _write_yaml_configs(output)
        return result
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('yolo_dataset_v3_crop2048'))
    parser.add_argument('--output', type=Path, default=Path('yolo_dataset_v3_dense2048'))
    parser.add_argument('--train-synth', type=int, default=500)
    parser.add_argument('--val-synth', type=int, default=60)
    parser.add_argument('--size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    manifest = prepare_dense_dataset(args.base, args.output, args.train_synth, args.val_synth, args.size, args.seed)
    print(json.dumps(manifest['counts'], indent=2))
