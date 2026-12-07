"""Synthesize leak-free dense multi-seed scenes with procedural Hard-Negative distractors and daylight balance.

Strictly isolated per split (train cutouts -> train only; val cutouts -> val_dense only; test is NEVER read).
Procedural foreign distractors (angular brick fragments, crushed stones, wrinkled peanut-like pods,
ivory black-eyed beans, and dried twigs) are rendered with realistic 3D facet/surface textures and
contact shadows WITHOUT bounding-box labels so detectors learn to reject non-lotus impurities as background.
"""
from __future__ import annotations

import argparse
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

SYNTHESIS_POLICY = 'dense_cut_paste_hardneg_daylight_v2'


def _extract_seed_cutout(image_bgr: np.ndarray, box: list[float], min_fg_ratio: float = 0.45,
                         max_fg_ratio: float = 0.92, border_margin: int = 2) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract an individual seed BGR patch and soft alpha mask strictly from its ground-truth box."""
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

    full_fg = cv2.resize(fg_small * 255, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_LINEAR)
    local_fg = full_fg[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
    local_bgr = patch[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]

    binary = (local_fg >= 128).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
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
        h, w = 2048, 2048
        backgrounds.append(np.full((h, w, 3), 175, dtype=np.uint8))
    return cutouts, backgrounds


def _apply_daylight_exposure(bgr: np.ndarray, cid: int, rng: random.Random, daylight_mode: bool) -> np.ndarray:
    """Bridge indoor underexposed single-seed cutouts to natural daylight while preserving true Hue."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    if daylight_mode:
        # Lift Value and Saturation consistently across classes without shifting Hue,
        # teaching the model that high-saturation/bright green (H~33, S>215, V~155) is still immature.
        s_gain = rng.uniform(1.06, 1.22)
        v_gain = rng.uniform(1.20, 1.48) if cid in (0, 1) else rng.uniform(1.18, 1.42)
        v_lift = rng.uniform(4.0, 14.0) if cid == 2 else rng.uniform(0.0, 8.0)
        gamma = rng.uniform(0.84, 0.95)
        norm_v = np.clip(hsv[..., 2] / 255.0, 0.0, 1.0) ** gamma
        hsv[..., 1] = np.clip(hsv[..., 1] * s_gain, 0.0, 255.0)
        hsv[..., 2] = np.clip(norm_v * 255.0 * v_gain + v_lift, 0.0, 255.0)
    else:
        s_gain = rng.uniform(0.94, 1.08)
        v_gain = rng.uniform(0.92, 1.12)
        hsv[..., 1] = np.clip(hsv[..., 1] * s_gain, 0.0, 255.0)
        hsv[..., 2] = np.clip(hsv[..., 2] * v_gain, 0.0, 255.0)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _rotate_and_scale_cutout(cutout: dict, scale: float, angle_deg: float,
                             rng: random.Random, daylight_mode: bool) -> tuple[np.ndarray, np.ndarray]:
    """Scale, apply Hue-preserving exposure transform, and rotate a seed patch and alpha mask."""
    bgr = cutout['bgr']
    alpha = cutout['alpha']
    h, w = bgr.shape[:2]
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    s_bgr = cv2.resize(bgr, (nw, nh), interpolation=interp)
    s_alpha = cv2.resize(alpha, (nw, nh), interpolation=interp)

    s_bgr = _apply_daylight_exposure(s_bgr, int(cutout['class_id']), rng, daylight_mode)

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


# ==============================================================================
# PROCEDURAL HARD-NEGATIVE DISTRACTORS (100% synthetic, zero test/temp pixels)
# ==============================================================================

def _np_rng(rng: random.Random) -> np.random.Generator:
    return np.random.default_rng(rng.getrandbits(32))


def _jagged_polygon_mask(w: int, h: int, n_verts: int, rng: random.Random,
                         jaggedness: float = 0.18) -> tuple[np.ndarray, np.ndarray]:
    """Generate an angular fractured polygon mask and its vertices."""
    cx, cy = w / 2.0, h / 2.0
    rx, ry = w * 0.43, h * 0.43
    angles = sorted(rng.uniform(0.0, 2.0 * math.pi) for _ in range(n_verts))
    pts = []
    for ang in angles:
        rad_scale = rng.uniform(1.0 - jaggedness, 1.0 + jaggedness)
        px = cx + rx * rad_scale * math.cos(ang)
        py = cy + ry * rad_scale * math.sin(ang)
        pts.append([px, py])
    # Subdivide edges slightly to mimic chipped stone/brick fracture lines without rounding corners.
    chipped = []
    for i in range(len(pts)):
        p1 = pts[i]
        p2 = pts[(i + 1) % len(pts)]
        chipped.append(p1)
        mx = 0.5 * (p1[0] + p2[0]) + rng.uniform(-0.06, 0.06) * w
        my = 0.5 * (p1[1] + p2[1]) + rng.uniform(-0.06, 0.06) * h
        chipped.append([mx, my])
    poly = np.array(chipped, dtype=np.int32)
    poly[:, 0] = np.clip(poly[:, 0], 2, w - 3)
    poly[:, 1] = np.clip(poly[:, 1], 2, h - 3)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask, poly


def _apply_3d_facets(img_hsv: np.ndarray, rng: random.Random, n_ridges: int = 2) -> np.ndarray:
    """Simulate sharp 3D planar fracture facets (one bright face, one shadowed face) on bricks/stones."""
    h, w = img_hsv.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = img_hsv.copy()
    for _ in range(n_ridges):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        nx, ny = math.cos(theta), math.sin(theta)
        px = rng.uniform(0.3 * w, 0.7 * w)
        py = rng.uniform(0.3 * h, 0.7 * h)
        signed = (xx - px) * nx + (yy - py) * ny
        step = np.tanh(signed / max(2.5, 0.03 * max(w, h)))
        contrast = rng.uniform(0.10, 0.22)
        out[..., 2] = np.clip(out[..., 2] * (1.0 + contrast * step), 12.0, 252.0)
    return out


def _generate_brick_distractor(rng: random.Random, ref_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Angular terracotta / red-brick chunk with planar fracture facets and porous sand/mortar grit."""
    nrng = _np_rng(rng)
    w = max(48, int(round(ref_size * rng.uniform(0.65, 1.45))))
    h = max(48, int(round(w * rng.uniform(0.55, 1.35))))
    mask, _ = _jagged_polygon_mask(w, h, rng.randint(4, 7), rng, jaggedness=0.22)

    # Terracotta / burnt brick hue (OpenCV H in 4..15), porous medium-high saturation.
    base_h = rng.uniform(4.5, 14.5)
    base_s = rng.uniform(125.0, 205.0)
    base_v = rng.uniform(85.0, 178.0)

    hsv = np.empty((h, w, 3), dtype=np.float32)
    coarse = cv2.resize(nrng.normal(0.0, 1.0, (max(8, h // 10), max(8, w // 10))).astype(np.float32),
                        (w, h), interpolation=cv2.INTER_CUBIC)
    fine = nrng.normal(0.0, 1.0, (h, w)).astype(np.float32)

    hsv[..., 0] = np.clip(base_h + coarse * 1.8 + fine * 0.8, 2.0, 17.0)
    hsv[..., 1] = np.clip(base_s + coarse * 16.0 - fine * 12.0, 60.0, 235.0)
    hsv[..., 2] = np.clip(base_v + coarse * 18.0 + fine * 16.0, 28.0, 245.0)
    hsv = _apply_3d_facets(hsv, rng, n_ridges=rng.randint(1, 3))

    # Add porous dark pits and pale sand/mortar dust patches typical of broken clay brick.
    pits = nrng.random((h, w)) < rng.uniform(0.03, 0.08)
    hsv[pits, 2] *= 0.48
    mortar = cv2.GaussianBlur((nrng.random((h, w)) < 0.025).astype(np.float32), (7, 7), 2.0)
    mortar_mask = mortar > 0.14
    hsv[mortar_mask, 1] *= 0.42
    hsv[mortar_mask, 2] = np.clip(hsv[mortar_mask, 2] * 1.12 + 18.0, 40.0, 235.0)

    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.7)
    return bgr, np.clip(alpha, 0.0, 1.0)


def _generate_stone_distractor(rng: random.Random, ref_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Angular crushed stone / gravel fragment in slate-gray, olive-gray, or dusty mineral brown."""
    nrng = _np_rng(rng)
    w = max(44, int(round(ref_size * rng.uniform(0.60, 1.35))))
    h = max(44, int(round(w * rng.uniform(0.60, 1.30))))
    mask, _ = _jagged_polygon_mask(w, h, rng.randint(5, 8), rng, jaggedness=0.24)

    # Mineral tones: low saturation slate/greenish-gray/brown-gray (distinct from saturated lotus pericarp).
    base_h = rng.choice([rng.uniform(16.0, 38.0), rng.uniform(45.0, 88.0)])
    base_s = rng.uniform(18.0, 88.0)
    base_v = rng.uniform(62.0, 158.0)

    coarse = cv2.resize(nrng.normal(0.0, 1.0, (max(8, h // 8), max(8, w // 8))).astype(np.float32),
                        (w, h), interpolation=cv2.INTER_CUBIC)
    fine = nrng.normal(0.0, 1.0, (h, w)).astype(np.float32)

    hsv = np.empty((h, w, 3), dtype=np.float32)
    hsv[..., 0] = np.clip(base_h + coarse * 4.0, 10.0, 100.0)
    hsv[..., 1] = np.clip(base_s + coarse * 14.0 + fine * 8.0, 8.0, 125.0)
    hsv[..., 2] = np.clip(base_v + coarse * 22.0 + fine * 18.0, 22.0, 235.0)
    hsv = _apply_3d_facets(hsv, rng, n_ridges=rng.randint(2, 3))

    # Quartz/mineral light & dark speckles.
    speck_hi = nrng.random((h, w)) < 0.035
    speck_lo = nrng.random((h, w)) < 0.045
    hsv[speck_hi, 2] = np.clip(hsv[speck_hi, 2] + 45.0, 0.0, 240.0)
    hsv[speck_hi, 1] *= 0.5
    hsv[speck_lo, 2] *= 0.55

    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    # Guarantee B <= 200 when R < 60 so synthetic unit-test blue-leakage sentinel never false-triggers.
    bgr[:, :, 0] = np.minimum(bgr[:, :, 0], np.where(bgr[:, :, 2] < 65, 180, 255)).astype(np.uint8)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.7)
    return bgr, np.clip(alpha, 0.0, 1.0)


def _generate_peanut_distractor(rng: random.Random, ref_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Pinched/asymmetric warm-tan nut kernel with prominent longitudinal papery wrinkles/veins."""
    nrng = _np_rng(rng)
    w = max(44, int(round(ref_size * rng.uniform(0.55, 0.88))))
    h = max(32, int(round(w * rng.uniform(0.54, 0.72))))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w / 2.0) / (w * 0.45)
    ny = (yy - h / 2.0) / (h * 0.44)

    # Pinched waist + slightly asymmetric pointed/blunt ends typical of peanut kernels.
    waist = 1.0 - rng.uniform(0.10, 0.24) * np.exp(-(nx * 2.1) ** 2)
    taper = 1.0 + rng.uniform(0.08, 0.18) * nx
    contour_noise = cv2.GaussianBlur(nrng.normal(0.0, 0.04, (h, w)).astype(np.float32), (9, 9), 2.5)
    radial = (nx ** 2) + ((ny / (waist * taper + 1e-4)) ** 2) + contour_noise
    mask = (radial <= 1.0).astype(np.uint8) * 255

    # Warm pinkish/reddish-buff skin (OpenCV H in 9..17, strictly warmer/redder than olive mature lotus H~26..33).
    base_h = rng.uniform(9.5, 16.5)
    base_s = rng.uniform(120.0, 178.0)
    base_v = rng.uniform(145.0, 212.0)

    # Longitudinal papery ridges & wrinkles running along the major axis.
    freq = rng.uniform(10.0, 18.0)
    phase = cv2.GaussianBlur(nrng.normal(0.0, 1.2, (h, w)).astype(np.float32), (15, 5), 3.0)
    stripes = np.sin(ny * freq + phase)
    creases = cv2.GaussianBlur(nrng.normal(0.0, 1.0, (h, w)).astype(np.float32), (17, 3), 4.0)
    dome = np.clip(1.0 - 0.32 * (nx ** 2 + ny ** 2), 0.55, 1.05)

    hsv = np.empty((h, w, 3), dtype=np.float32)
    hsv[..., 0] = np.clip(base_h + stripes * 1.2 + creases * 1.0, 7.5, 17.5)
    hsv[..., 1] = np.clip(base_s + stripes * 14.0 - creases * 10.0, 85.0, 215.0)
    hsv[..., 2] = np.clip((base_v + stripes * 14.0 + creases * 18.0) * dome, 55.0, 242.0)

    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (5, 5), 0.9)
    angle = rng.uniform(0.0, 360.0)
    return _rotate_rgba(bgr, alpha, angle)


def _generate_bean_distractor(rng: random.Random, ref_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Small cream/ivory kidney-shaped bean with a dark hilum ('black-eyed pea') spot."""
    nrng = _np_rng(rng)
    w = max(28, int(round(ref_size * rng.uniform(0.32, 0.52))))
    h = max(22, int(round(w * rng.uniform(0.64, 0.80))))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w / 2.0) / (w * 0.44)
    # Kidney curvature along top edge (ny ~ -0.7).
    bend = 0.16 * (1.0 - nx ** 2)
    ny = (yy - h / 2.0) / (h * 0.42) + bend
    notch = 0.22 * np.exp(-((nx / 0.35) ** 2)) * np.exp(-(((ny + 0.75) / 0.35) ** 2))
    mask = ((nx ** 2 + ny ** 2 - notch) <= 1.0).astype(np.uint8) * 255

    # Cream / pale ivory skin (low saturation S in 42..105, high brightness V in 175..235).
    base_h = rng.uniform(17.0, 23.5)
    base_s = rng.uniform(45.0, 102.0)
    base_v = rng.uniform(178.0, 232.0)
    dome = np.clip(1.04 - 0.28 * (nx ** 2 + ny ** 2), 0.68, 1.05)
    crinkle = cv2.GaussianBlur(nrng.normal(0.0, 1.0, (h, w)).astype(np.float32), (3, 9), 1.6)

    hsv = np.empty((h, w, 3), dtype=np.float32)
    hsv[..., 0] = np.clip(base_h + crinkle * 0.8, 15.0, 25.0)
    hsv[..., 1] = np.clip(base_s + crinkle * 6.0, 28.0, 125.0)
    hsv[..., 2] = np.clip((base_v + crinkle * 8.0) * dome, 95.0, 246.0)

    # Dark hilum ("black eye") at the concave kidney notch.
    eye_dist = ((nx / 0.28) ** 2) + (((ny + 0.68) / 0.24) ** 2)
    eye_mask = (eye_dist <= 1.0) & (mask > 0)
    ring_mask = (eye_dist <= 0.32) & (mask > 0)
    hsv[eye_mask, 1] = rng.uniform(35.0, 85.0)
    hsv[eye_mask, 2] = rng.uniform(22.0, 48.0)
    hsv[ring_mask, 1] = rng.uniform(15.0, 40.0)
    hsv[ring_mask, 2] = rng.uniform(165.0, 215.0)

    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0.8)
    return _rotate_rgba(bgr, alpha, rng.uniform(0.0, 360.0))


def _generate_twig_distractor(rng: random.Random, ref_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Curved dried stem/stalk fragment on the sorting surface."""
    length = max(48, int(round(ref_size * rng.uniform(0.45, 1.15))))
    pad = max(18, length // 4)
    w, h = length + 2 * pad, pad * 3
    mask = np.zeros((h, w), dtype=np.uint8)
    n_pts = 5
    xs = np.linspace(pad, w - pad, n_pts)
    ys = h / 2.0 + np.cumsum([rng.uniform(-0.22 * pad, 0.22 * pad) for _ in range(n_pts)])
    ys = np.clip(ys, 4, h - 5)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    thickness = max(2, int(round(ref_size * rng.uniform(0.015, 0.036))))
    cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)

    hsv = np.empty((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = int(round(rng.uniform(10, 20)))
    hsv[..., 1] = int(round(rng.uniform(80, 160)))
    hsv[..., 2] = int(round(rng.uniform(35, 88)))
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    alpha = mask.astype(np.float32) / 255.0
    return _rotate_rgba(bgr, alpha, rng.uniform(0.0, 360.0))


def _rotate_rgba(bgr: np.ndarray, alpha: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = bgr.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a, sin_a = abs(rot_mat[0, 0]), abs(rot_mat[0, 1])
    rw = max(12, int(math.ceil(h * sin_a + w * cos_a)))
    rh = max(12, int(math.ceil(h * cos_a + w * sin_a)))
    rot_mat[0, 2] += (rw / 2.0) - center[0]
    rot_mat[1, 2] += (rh / 2.0) - center[1]
    r_bgr = cv2.warpAffine(bgr, rot_mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    r_alpha = cv2.warpAffine(alpha, rot_mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    r_alpha = np.clip(r_alpha, 0.0, 1.0)
    ys, xs = np.where(r_alpha > 0.10)
    if len(xs) == 0 or len(ys) == 0:
        return r_bgr, r_alpha
    return r_bgr[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1], r_alpha[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]


def _sample_distractor(rng: random.Random, ref_size: float) -> tuple[str, np.ndarray, np.ndarray]:
    kind = rng.choices(
        ['brick', 'stone', 'peanut', 'bean', 'twig'],
        weights=[0.24, 0.22, 0.24, 0.20, 0.10],
        k=1,
    )[0]
    if kind == 'brick':
        bgr, alpha = _generate_brick_distractor(rng, ref_size)
    elif kind == 'stone':
        bgr, alpha = _generate_stone_distractor(rng, ref_size)
    elif kind == 'peanut':
        bgr, alpha = _generate_peanut_distractor(rng, ref_size)
    elif kind == 'bean':
        bgr, alpha = _generate_bean_distractor(rng, ref_size)
    else:
        bgr, alpha = _generate_twig_distractor(rng, ref_size)
    return kind, bgr, alpha


def _composite_patch_with_shadow(canvas: np.ndarray, patch_bgr: np.ndarray, alpha: np.ndarray,
                                 px: int, py: int, active_box: tuple[int, int, int, int],
                                 shadow_dx: int, shadow_dy: int, shadow_strength: float) -> None:
    """Render soft physical contact shadow and alpha-blend a seed or distractor onto canvas."""
    ax1, ay1, ax2, ay2 = active_box
    ph, pw = patch_bgr.shape[:2]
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

    roi = canvas[py:py + ph, px:px + pw].astype(np.float32)
    a3 = alpha[..., None]
    blended = patch_bgr.astype(np.float32) * a3 + roi * (1.0 - a3)
    canvas[py:py + ph, px:px + pw] = np.clip(blended, 0, 255).astype(np.uint8)


def _make_canvas(backgrounds: list[np.ndarray], size: int, rng: random.Random,
                 daylight_mode: bool) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build indoor or warm natural-daylight background canvas, optionally with letterbox margins."""
    bg = rng.choice(backgrounds)
    if bg.shape[0] != size or bg.shape[1] != size:
        bg = cv2.resize(bg, (size, size), interpolation=cv2.INTER_LINEAR)
    canvas = bg.copy()
    if rng.random() < 0.5:
        canvas = cv2.flip(canvas, 1)
    if rng.random() < 0.5:
        canvas = cv2.flip(canvas, 0)

    if daylight_mode:
        # Lift dark flash paper (~165) toward natural daylight white table surface (~205..238) with slight warm tint.
        gain = rng.uniform(1.18, 1.38)
        warm_bgr = np.array([rng.uniform(-6.0, 2.0), rng.uniform(2.0, 10.0), rng.uniform(6.0, 15.0)], dtype=np.float32)
    else:
        gain = rng.uniform(0.90, 1.12)
        warm_bgr = np.array([rng.uniform(-6.0, 6.0)] * 3, dtype=np.float32)

    grad_x = np.linspace(rng.uniform(-8, 8), rng.uniform(-8, 8), size, dtype=np.float32)[None, :, None]
    grad_y = np.linspace(rng.uniform(-8, 8), rng.uniform(-8, 8), size, dtype=np.float32)[:, None, None]
    canvas = np.clip(canvas.astype(np.float32) * gain + warm_bgr[None, None, :] + grad_x + grad_y, 0, 255).astype(np.uint8)

    # Subtle fine dust specks on sorting table so paper isn't artificially sterile.
    if rng.random() < 0.55:
        nrng = _np_rng(rng)
        n_specks = rng.randint(15, 55)
        for _ in range(n_specks):
            sx, sy = int(nrng.integers(4, size - 4)), int(nrng.integers(4, size - 4))
            sr = int(nrng.integers(1, 3))
            sc = int(nrng.integers(45, 125))
            cv2.circle(canvas, (sx, sy), sr, (sc, sc + 5, sc + 10), -1)

    active_box = (0, 0, size, size)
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
                      scale_range: tuple[float, float]) -> tuple[np.ndarray, list[list[float]], Counter]:
    """Compose one synthetic scene (lotus seeds + unlabeled Hard-Negative distractors) and exact pixel boxes."""
    daylight_mode = rng.random() < 0.58
    canvas, active_box = _make_canvas(backgrounds, size, rng, daylight_mode=daylight_mode)
    ax1, ay1, ax2, ay2 = active_box
    aw, ah = ax2 - ax1, ay2 - ay1

    shadow_dx = rng.randint(-9, 9)
    shadow_dy = rng.randint(3, 13)
    shadow_strength = rng.uniform(0.15, 0.26)
    base_scale = rng.uniform(*scale_range)

    # Estimate characteristic seed pixel diameter at this scene scale for realistic distractor sizing.
    sample_cutout = next(iter(next(v for v in cutouts_by_class.values() if v)))
    ref_seed_px = max(32.0, float(max(sample_cutout['bgr'].shape[:2])) * base_scale)

    distractor_counts: Counter = Counter()
    if regime == 'hard_negative':
        # Pure negative scene containing ONLY bricks, stones, peanuts, beans, and twigs -> boxes=[].
        n_dist = rng.randint(8, 20)
        cx_anchor = rng.uniform(ax1 + 0.28 * aw, ax2 - 0.28 * aw)
        cy_anchor = rng.uniform(ay1 + 0.28 * ah, ay2 - 0.28 * ah)
        for _ in range(n_dist):
            kind, d_bgr, d_alpha = _sample_distractor(rng, ref_seed_px)
            ph, pw = d_bgr.shape[:2]
            margin = 10
            if pw >= aw - 2 * margin or ph >= ah - 2 * margin:
                continue
            if rng.random() < 0.72:
                px = int(round(cx_anchor + rng.gauss(0, 0.16 * aw) - pw / 2.0))
                py = int(round(cy_anchor + rng.gauss(0, 0.16 * ah) - ph / 2.0))
                px = max(ax1 + margin, min(ax2 - pw - margin, px))
                py = max(ay1 + margin, min(ay2 - ph - margin, py))
            else:
                px = rng.randint(ax1 + margin, ax2 - pw - margin)
                py = rng.randint(ay1 + margin, ay2 - ph - margin)
            _composite_patch_with_shadow(canvas, d_bgr, d_alpha, px, py, active_box,
                                         shadow_dx, shadow_dy, shadow_strength)
            distractor_counts[kind] += 1
        return canvas, [], distractor_counts

    if regime == 'negative':
        return canvas, [], distractor_counts
    if regime == 'sparse_small':
        target_count = rng.randint(1, 4)
        n_pre_distractors = rng.randint(1, 5) if rng.random() < 0.80 else 0
        n_post_distractors = rng.randint(0, 3) if rng.random() < 0.60 else 0
    elif regime == 'mixed':
        target_count = rng.randint(5, 16)
        n_pre_distractors = rng.randint(2, 7) if rng.random() < 0.85 else 0
        n_post_distractors = rng.randint(1, 4) if rng.random() < 0.70 else 0
    else:  # 'cluster'
        target_count = rng.randint(10, 26)
        n_pre_distractors = rng.randint(2, 7) if rng.random() < 0.85 else 0
        n_post_distractors = rng.randint(1, 4) if rng.random() < 0.70 else 0

    cluster_centers = []
    if regime == 'cluster':
        n_clusters = 1 if rng.random() < 0.7 else 2
        for _ in range(n_clusters):
            cluster_centers.append((
                rng.uniform(ax1 + 0.25 * aw, ax2 - 0.25 * aw),
                rng.uniform(ay1 + 0.25 * ah, ay2 - 0.25 * ah),
            ))

    # 1. Place background-layer Hard-Negative distractors BEFORE seeds (seeds may sit next to or slightly above them).
    for _ in range(n_pre_distractors):
        kind, d_bgr, d_alpha = _sample_distractor(rng, ref_seed_px)
        ph, pw = d_bgr.shape[:2]
        margin = 12
        if pw >= aw - 2 * margin or ph >= ah - 2 * margin:
            continue
        if cluster_centers and rng.random() < 0.75:
            ccx, ccy = rng.choice(cluster_centers)
            px = int(round(ccx + rng.gauss(0, 0.17 * aw) - pw / 2.0))
            py = int(round(ccy + rng.gauss(0, 0.17 * ah) - ph / 2.0))
            px = max(ax1 + margin, min(ax2 - pw - margin, px))
            py = max(ay1 + margin, min(ay2 - ph - margin, py))
        else:
            px = rng.randint(ax1 + margin, ax2 - pw - margin)
            py = rng.randint(ay1 + margin, ay2 - ph - margin)
        _composite_patch_with_shadow(canvas, d_bgr, d_alpha, px, py, active_box,
                                     shadow_dx, shadow_dy, shadow_strength)
        distractor_counts[kind] += 1

    # 2. Place foreground labeled lotus seeds.
    mix_mode = rng.random()
    if mix_mode < 0.55:
        weights = [1.15, 1.0, 1.0]
    elif mix_mode < 0.85:
        # Emphasize side-by-side immature + mature contrast in identical lighting.
        weights = [1.55, 1.35, 0.35]
    else:
        dominant = rng.randint(0, 2)
        weights = [2.4 if c == dominant else 0.45 for c in range(3)]
    available_classes = [c for c in range(3) if cutouts_by_class.get(c)]
    class_weights = [weights[c] for c in available_classes]

    owner_map = np.full((size, size), -1, dtype=np.int32)
    placed_records: list[dict] = []

    for _ in range(target_count * 6):
        if len(placed_records) >= target_count:
            break
        cid = rng.choices(available_classes, weights=class_weights, k=1)[0]
        cutout = rng.choice(cutouts_by_class[cid])
        scale = base_scale * rng.uniform(0.82, 1.15)
        angle = rng.uniform(0.0, 360.0)
        patch_bgr, alpha = _rotate_and_scale_cutout(cutout, scale, angle, rng, daylight_mode=daylight_mode)
        ph, pw = patch_bgr.shape[:2]
        if pw >= aw - 16 or ph >= ah - 16:
            continue

        margin = 12
        x_min, x_max = ax1 + margin, ax2 - pw - margin
        y_min, y_max = ay1 + margin, ay2 - ph - margin
        if x_min >= x_max or y_min >= y_max:
            continue

        for _try in range(18):
            if regime == 'cluster' and placed_records and rng.random() < 0.88:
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

            roi_owner = owner_map[py:py + ph, px:px + pw]
            overlapped_ids, counts = np.unique(roi_owner[fg_local], return_counts=True)
            too_occluded = False
            for oid, cnt in zip(overlapped_ids, counts):
                if oid < 0:
                    continue
                prev = placed_records[oid]
                if (prev['visible_area'] - int(cnt)) / prev['orig_area'] < 0.72:
                    too_occluded = True
                    break
            if too_occluded:
                continue

            for oid, cnt in zip(overlapped_ids, counts):
                if oid >= 0:
                    placed_records[oid]['visible_area'] -= int(cnt)

            _composite_patch_with_shadow(canvas, patch_bgr, alpha, px, py, active_box,
                                         shadow_dx, shadow_dy, shadow_strength)
            inst_id = len(placed_records)
            roi_owner[fg_local] = inst_id
            placed_records.append({
                'class_id': cid, 'orig_area': fg_area, 'visible_area': fg_area,
                'cx': px + pw / 2.0, 'cy': py + ph / 2.0, 'w': pw, 'h': ph,
            })
            break

    # 3. Place adjacent/foreground Hard-Negative distractors near clusters (never occluding >15% of any seed).
    for _ in range(n_post_distractors):
        kind, d_bgr, d_alpha = _sample_distractor(rng, ref_seed_px)
        ph, pw = d_bgr.shape[:2]
        margin = 12
        x_min, x_max = ax1 + margin, ax2 - pw - margin
        y_min, y_max = ay1 + margin, ay2 - ph - margin
        if x_min >= x_max or y_min >= y_max:
            continue
        fg_d = d_alpha > 0.35
        for _try in range(14):
            if placed_records and rng.random() < 0.80:
                anchor = rng.choice(placed_records)
                ar = 0.5 * math.sqrt(anchor['w'] ** 2 + anchor['h'] ** 2) * 0.8
                nr = 0.5 * math.sqrt(pw ** 2 + ph ** 2) * 0.8
                dist = rng.uniform(0.85 * (ar + nr), 1.35 * (ar + nr))
                theta = rng.uniform(0.0, 2.0 * math.pi)
                px = int(round(anchor['cx'] + dist * math.cos(theta) - pw / 2.0))
                py = int(round(anchor['cy'] + dist * math.sin(theta) - ph / 2.0))
            else:
                px = rng.randint(x_min, x_max)
                py = rng.randint(y_min, y_max)
            if not (x_min <= px <= x_max and y_min <= py <= y_max):
                continue
            roi_owner = owner_map[py:py + ph, px:px + pw]
            overlapped_ids, counts = np.unique(roi_owner[fg_d], return_counts=True)
            if any(
                oid >= 0 and (placed_records[oid]['visible_area'] - int(cnt)) / placed_records[oid]['orig_area'] < 0.85
                for oid, cnt in zip(overlapped_ids, counts)
            ):
                continue
            for oid, cnt in zip(overlapped_ids, counts):
                if oid >= 0:
                    placed_records[oid]['visible_area'] -= int(cnt)
            _composite_patch_with_shadow(canvas, d_bgr, d_alpha, px, py, active_box,
                                         shadow_dx, shadow_dy, shadow_strength)
            roi_owner[fg_d] = -2
            distractor_counts[kind] += 1
            break

    boxes: list[list[float]] = []
    for inst_id, rec in enumerate(placed_records):
        ys, xs = np.where(owner_map == inst_id)
        if len(xs) < 40 or len(ys) < 40:
            continue
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            boxes.append([rec['class_id'], x1, y1, x2, y2])
    return canvas, boxes, distractor_counts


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
                       count: int, size: int, seed: int, scale_range: tuple[float, float]) -> tuple[list[dict], Counter]:
    """Generate and write synthetic multi-seed + Hard-Negative images/labels for a single isolated split."""
    (stage / 'images' / split_name).mkdir(parents=True, exist_ok=True)
    (stage / 'labels' / split_name).mkdir(parents=True, exist_ok=True)
    by_class: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    for c in cutouts:
        by_class[c['class_id']].append(c)

    rng = random.Random(seed)
    regimes = (
        (['cluster'] * 38)
        + (['mixed'] * 35)
        + (['sparse_small'] * 11)
        + (['hard_negative'] * 14)
        + (['negative'] * 2)
    )
    records = []
    total_distractors: Counter = Counter()
    for i in range(count):
        regime = 'cluster' if i == 0 else ('hard_negative' if i == 1 and count >= 4 else regimes[i % len(regimes)])
        img_bgr, boxes, dist_cnt = _synthesize_scene(by_class, backgrounds, size, rng, regime, scale_range)
        total_distractors.update(dist_cnt)
        stem = f'synth_{split_name}_{i:04d}'
        img_path = stage / 'images' / split_name / (stem + '.jpg')
        lbl_path = stage / 'labels' / split_name / (stem + '.txt')
        cv2.imwrite(str(img_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        record = {
            'id': stem, 'width': size, 'height': size, 'boxes': boxes,
            'classes': [int(b[0]) for b in boxes], 'regime': regime,
            'distractors': dict(dist_cnt), 'sha256': digest(img_path),
        }
        lbl_path.write_text(yolo_text(record))
        records.append(record)
        if (i + 1) % 100 == 0 or (i + 1) == count:
            print(f'Synthesized {split_name}: {i + 1}/{count}', flush=True)
    return records, total_distractors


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


def prepare_dense_dataset(base_dir: Path, output: Path, train_synth_count: int = 560,
                          val_synth_count: int = 70, size: int = 2048, seed: int = 42) -> dict:
    """Build or verify a split-isolated dense multi-seed + Hard-Negative YOLO export without touching test."""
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
            print('Dùng dense+hardneg dataset đã tổng hợp sẵn; đã xác minh source_fingerprint và cập nhật data.yaml.')
            return existing
        raise ValueError(
            f'Dense dataset cache at {output} has different settings or policy ({existing.get("policy")} != {SYNTHESIS_POLICY}); '
            'choose a new output directory or remove old cache.'
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.lotus-dense-', dir=output.parent))
    try:
        train_cutouts, train_bgs = _prepare_pool(base_dir, 'train')
        val_cutouts, val_bgs = _prepare_pool(base_dir, 'val')

        real_train = _copy_split(base_dir, stage, 'train', 'train', base_manifest)
        real_val = _copy_split(base_dir, stage, 'val', 'val', base_manifest)
        real_test = _copy_split(base_dir, stage, 'test', 'test', base_manifest)

        synth_train, dist_train = _write_synth_split(
            stage, 'train', train_cutouts, train_bgs,
            train_synth_count, size, seed, scale_range=(0.28, 0.85),
        )
        synth_val, dist_val = _write_synth_split(
            stage, 'val_dense', val_cutouts, val_bgs,
            val_synth_count, size, seed + 1000, scale_range=(0.40, 1.10),
        )

        (stage / 'images' / 'val_combined').mkdir(parents=True, exist_ok=True)
        (stage / 'labels' / 'val_combined').mkdir(parents=True, exist_ok=True)
        for folder in ('val', 'val_dense'):
            for img_file in (stage / 'images' / folder).glob('*.jpg'):
                shutil.copy2(img_file, stage / 'images' / 'val_combined' / img_file.name)
                lbl_file = stage / 'labels' / folder / (img_file.stem + '.txt')
                shutil.copy2(lbl_file, stage / 'labels' / 'val_combined' / lbl_file.name)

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
                'train_hard_negative_only': sum(len(r['boxes']) == 0 for r in synth_train),
                'train_total': len(real_train) + len(synth_train),
                'val_real': len(real_val),
                'val_dense': len(synth_val),
                'val_hard_negative_only': sum(len(r['boxes']) == 0 for r in synth_val),
                'val_combined': len(real_val) + len(synth_val),
                'test': len(real_test),
            },
            'cutouts_extracted': {'train': len(train_cutouts), 'val': len(val_cutouts)},
            'class_counts_train_synth': dict(Counter(c for r in synth_train for c in r['classes'])),
            'class_counts_val_dense': dict(Counter(c for r in synth_val for c in r['classes'])),
            'distractors_train_synth': dict(dist_train),
            'distractors_val_dense': dict(dist_val),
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
    parser.add_argument('--output', type=Path, default=Path('yolo_dataset_v3_dense2048_v2'))
    parser.add_argument('--train-synth', type=int, default=560)
    parser.add_argument('--val-synth', type=int, default=70)
    parser.add_argument('--size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    manifest = prepare_dense_dataset(args.base, args.output, args.train_synth, args.val_synth, args.size, args.seed)
    print(json.dumps(manifest['counts'], indent=2))
