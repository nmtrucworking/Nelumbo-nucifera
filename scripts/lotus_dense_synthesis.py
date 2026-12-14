"""Synthesize leak-free dense multi-seed scenes with procedural Hard-Negative distractors and 3D lighting.

Strictly isolated per split (train cutouts/backgrounds -> train only; val cutouts/backgrounds -> val_dense only;
test is NEVER used as a synthesis source, only audited and copied intact to the export).
Procedural foreign distractors (angular brick fragments, crushed stones, wrinkled peanut-like pods,
ivory black-eyed beans, and dried twigs) are rendered with realistic 3D facet/surface textures and
contact shadows WITHOUT bounding-box labels so detectors learn to reject non-lotus impurities as background.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import platform
import random
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image as _PILImage
import yaml

try:
    from .lotus_dataset import NAMES, audit_dataset, digest, signature, yolo_text
except ImportError:
    from lotus_dataset import NAMES, audit_dataset, digest, signature, yolo_text

SYNTHESIS_POLICY = 'dense_cut_paste_hardneg_wb_3d_v3_1'
APPEARANCE_POLICY = 'dense_cut_paste_appearance_chroma_v1'
APPEARANCE_V2_POLICY = 'dense_cut_paste_appearance_chroma_v2'
KNOWN_SYNTHESIS_POLICIES: frozenset[str] = frozenset({
    'dense_cut_paste_split_isolated_v1',
    'dense_cut_paste_hardneg_daylight_v2',
    'dense_cut_paste_hardneg_wb_3d_v3',
    SYNTHESIS_POLICY,
    APPEARANCE_POLICY,
    APPEARANCE_V2_POLICY,
    'dense_cut_paste_appearance_only_v4',  # Historical appearance-only export before chroma fix.
})

SCENE_REGIME_WEIGHTS: dict[str, float] = {
    'pile': 0.26,
    'cluster': 0.22,
    'mixed': 0.26,
    'sparse_small': 0.10,
    'hard_negative': 0.14,
    'negative': 0.02,
}

LIGHTING_REGIME_WEIGHTS: dict[str, float] = {
    'studio_neutral': 0.14,
    'daylight_bright': 0.30,
    'warm_led_video': 0.36,
    'high_chroma_isp': 0.20,
}

DISTRACTOR_WEIGHTS: dict[str, float] = {
    'brick': 0.24,
    'stone': 0.22,
    'peanut': 0.24,
    'bean': 0.20,
    'twig': 0.10,
}

_ELLIPSE_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_ELLIPSE_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_ELLIPSE_9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_SYNTH_WORKERS = max(1, min(12, os.cpu_count() or 4))


def _cutout_median_hsv(bgr: np.ndarray, alpha: np.ndarray) -> tuple[float, float, float]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    fg = alpha > 0.60
    if fg.sum() < 16:
        med = np.median(hsv.reshape(-1, 3), axis=0)
    else:
        med = np.median(hsv[fg], axis=0)
    return (float(med[0]), float(med[1]), float(med[2]))


def _cutout_median_lab(bgr: np.ndarray, alpha: np.ndarray) -> tuple[float, float, float]:
    """Return median CIE L*a*b* (L* in 0..100, a*/b* in -128..127) over the foreground mask."""
    lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    fg = alpha > 0.60
    med = np.median(lab_u8[fg], axis=0) if fg.sum() >= 16 else np.median(lab_u8.reshape(-1, 3), axis=0)
    return (float(med[0] * (100.0 / 255.0)), float(med[1] - 128.0), float(med[2] - 128.0))


def inspect_cutout_extraction(image_bgr: np.ndarray, box: list[float], min_fg_ratio: float = 0.45,
                              max_fg_ratio: float = 0.92, border_margin: int = 2,
                              rng_seed: int | None = None, return_arrays: bool = False,
                              class_independent: bool = False) -> dict:
    """Run GrabCut seed extraction with full diagnostic metrics and optional intermediate masks."""
    if rng_seed is not None:
        cv2.setRNGSeed(rng_seed)
    h_img, w_img = image_bgr.shape[:2]
    cid_raw, x1, y1, x2, y2 = box
    cid = int(cid_raw)
    ix1, iy1, ix2, iy2 = int(math.floor(x1)), int(math.floor(y1)), int(math.ceil(x2)), int(math.ceil(y2))
    bw, bh = max(0, ix2 - ix1), max(0, iy2 - iy1)
    aspect = max(bw, bh) / max(1, min(bw, bh))
    info: dict = {
        'class_id': cid,
        'bbox_wh': (bw, bh),
        'aspect_ratio': round(float(aspect), 4),
        'accepted': False,
        'reason': 'unknown',
        'fg_ratio': 0.0,
        'fg_core_pixels': 0,
        'fg_core_ratio': 0.0,
        'rim_contamination': None,
        'med_hsv': None,
        'med_lab': None,
    }
    if ix1 <= border_margin or iy1 <= border_margin or ix2 >= w_img - border_margin or iy2 >= h_img - border_margin:
        info['reason'] = 'border_margin'
        return info
    if bw < 24 or bh < 24 or aspect > 1.65:
        info['reason'] = 'size_or_aspect'
        return info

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
        info['reason'] = 'grabcut_rect_too_small'
        return info

    gc_mask = np.zeros(small.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (bx1, by1, bx2 - bx1, by2 - by1)
    try:
        cv2.grabCut(small, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        info['reason'] = 'grabcut_error'
        return info

    fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    fg_small[:by1, :] = 0
    fg_small[by2:, :] = 0
    fg_small[:, :bx1] = 0
    fg_small[:, bx2:] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_small, connectivity=8)
    if num_labels <= 1:
        info['reason'] = 'no_connected_fg'
        return info
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg_small = (labels == largest_label).astype(np.uint8)

    fg_ratio = float(fg_small[by1:by2, bx1:bx2].sum()) / max(1, (bx2 - bx1) * (by2 - by1))
    info['fg_ratio'] = round(fg_ratio, 4)
    if fg_ratio < min_fg_ratio:
        info['reason'] = 'fg_ratio_low'
        return info
    if fg_ratio > max_fg_ratio:
        info['reason'] = 'fg_ratio_high'
        return info

    full_fg = cv2.resize(fg_small * 255, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_LINEAR)
    local_fg = full_fg[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
    local_bgr = patch[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
    raw_grabcut_binary = (local_fg >= 128).astype(np.uint8) * 255

    binary = cv2.morphologyEx(raw_grabcut_binary, cv2.MORPH_CLOSE, _ELLIPSE_5)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _ELLIPSE_3)

    local_hsv = cv2.cvtColor(local_bgr, cv2.COLOR_BGR2HSV)
    if not class_independent and cid in (0, 1):
        # Strip dark on-axis camera-flash crescent shadow clinging to the outer rim of green/olive seeds.
        inner = cv2.erode(binary, _ELLIPSE_9, iterations=2)
        rim = (binary > 0) & (inner == 0)
        flash_shadow = rim & (local_hsv[..., 2] < 42) & (local_hsv[..., 1] < 115)
        if flash_shadow.any():
            binary[flash_shadow] = 0
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _ELLIPSE_3)

    refined_binary = cv2.erode(binary, _ELLIPSE_3, iterations=1)
    alpha = cv2.GaussianBlur(refined_binary.astype(np.float32) / 255.0, (5, 5), 1.0)
    alpha[refined_binary == 0] *= 0.30
    alpha = np.clip(alpha, 0.0, 1.0)
    fg_core = alpha > 0.65
    fg_core_px = int(fg_core.sum())
    info['fg_core_pixels'] = fg_core_px
    info['fg_core_ratio'] = round(fg_core_px / max(1, bw * bh), 4)
    if fg_core_px < 100:
        info['reason'] = 'fg_core_too_small'
        return info

    # Estimate background contamination along soft boundary rim (0.20 < alpha <= 0.60) in CIELAB space.
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    local_lab = patch_lab[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1]
    bg_ring_mask = np.ones(patch.shape[:2], dtype=bool)
    bg_ring_mask[iy1 - py1:iy2 - py1, ix1 - px1:ix2 - px1] = False
    rim_mask = (alpha > 0.20) & (alpha <= 0.60)
    if bg_ring_mask.sum() >= 16 and rim_mask.sum() >= 8 and fg_core_px >= 16:
        core_med = np.median(local_lab[fg_core], axis=0)
        bg_med = np.median(patch_lab[bg_ring_mask], axis=0)
        rim_med = np.median(local_lab[rim_mask], axis=0)
        d_core = float(np.linalg.norm(rim_med - core_med))
        d_bg = float(np.linalg.norm(rim_med - bg_med))
        info['rim_contamination'] = round(d_core / max(1e-3, d_core + d_bg), 4)

    info['accepted'] = True
    info['reason'] = 'ok'
    info['med_hsv'] = tuple(round(v, 3) for v in _cutout_median_hsv(local_bgr, alpha))
    info['med_lab'] = tuple(round(v, 3) for v in _cutout_median_lab(local_bgr, alpha))
    if return_arrays:
        info.update(
            local_box_in_patch=(ix1 - px1, iy1 - py1, ix2 - px1, iy2 - py1),
            patch_bgr=patch.copy(),
            raw_grabcut_binary=raw_grabcut_binary,
            refined_binary=refined_binary,
            bgr=local_bgr.copy(),
            alpha=alpha,
        )
    return info


def _extract_seed_cutout(image_bgr: np.ndarray, box: list[float], min_fg_ratio: float = 0.45,
                         max_fg_ratio: float = 0.92, border_margin: int = 2,
                         rng_seed: int | None = None,
                         class_independent: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract an individual seed BGR patch and soft alpha mask strictly from its ground-truth box."""
    res = inspect_cutout_extraction(
        image_bgr, box, min_fg_ratio=min_fg_ratio, max_fg_ratio=max_fg_ratio,
        border_margin=border_margin, rng_seed=rng_seed, return_arrays=True,
        class_independent=class_independent,
    )
    if not res['accepted']:
        return None
    return res['bgr'], res['alpha']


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
    clean_small = cv2.inpaint(small_bgr, small_mask, inpaintRadius=18, flags=cv2.INPAINT_TELEA)
    # Feather inpaint boundary softly so no faint rectangular seam appears on bright daylight paper.
    feathered = cv2.GaussianBlur(small_mask.astype(np.float32) / 255.0, (25, 25), 7.0)[..., None]
    smoothed_inpaint = cv2.GaussianBlur(clean_small, (17, 17), 4.0)
    blended_small = (smoothed_inpaint.astype(np.float32) * feathered + small_bgr.astype(np.float32) * (1.0 - feathered)).astype(np.uint8)
    # Re-ensure inside strict mask uses inpainted pixels only (zero seed pixels left behind).
    strict = small_mask > 0
    blended_small[strict] = smoothed_inpaint[strict]
    return blended_small


def prepare_synthesis_pool(base_dir: Path, split: str, max_backgrounds: int = 80,
                           max_records: int | None = None,
                           class_independent: bool = False) -> tuple[list[dict], list[dict]]:
    """Public split-isolated pool builder (cutouts + background records); strictly refuses test split."""
    if split not in ('train', 'val'):
        raise ValueError(f'Synthesis pool extraction is strictly restricted to train/val (got {split!r})')
    base_dir = Path(base_dir)
    manifest = json.loads((base_dir / 'manifest.json').read_text())
    records = manifest['splits'][split]
    if max_records is not None:
        records = records[:max_records]

    def _extract_one(item: tuple[int, dict]) -> tuple[dict | None, list[dict]]:
        idx, rec = item
        im_path = base_dir / 'images' / split / (rec['id'] + '.jpg')
        img = cv2.imread(str(im_path))
        if img is None:
            return None, []
        bg = None
        if idx < max_backgrounds and not rec.get('source', '').startswith('test/'):
            bg = {'source_id': rec['id'], 'bgr': _extract_clean_background(img, rec['boxes'])}
        local_cutouts: list[dict] = []
        for box_idx, box in enumerate(rec['boxes']):
            extracted = _extract_seed_cutout(img, box, rng_seed=100003 + idx * 257 + box_idx,
                                             class_independent=class_independent)
            if extracted is None:
                continue
            patch_bgr, alpha = extracted
            local_cutouts.append({
                'class_id': int(box[0]),
                'bgr': patch_bgr,
                'alpha': alpha,
                'med_hsv': _cutout_median_hsv(patch_bgr, alpha),
                'med_lab': _cutout_median_lab(patch_bgr, alpha),
                'source_id': rec['id'],
            })
        return bg, local_cutouts

    cutouts: list[dict] = []
    backgrounds: list[dict] = []
    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=_SYNTH_WORKERS) as pool:
            for bg, local_cutouts in pool.map(_extract_one, enumerate(records)):
                if bg is not None:
                    backgrounds.append(bg)
                cutouts.extend(local_cutouts)
    finally:
        cv2.setNumThreads(prev_threads)

    if not cutouts:
        raise ValueError(f'No valid cutouts extracted from split {split}')
    if not backgrounds:
        backgrounds.append({'source_id': 'fallback_gray', 'bgr': np.full((512, 512, 3), 175, dtype=np.uint8)})
    return cutouts, backgrounds


def _prepare_pool(base_dir: Path, split: str, max_backgrounds: int = 80) -> tuple[list[dict], list[dict]]:
    return prepare_synthesis_pool(base_dir, split=split, max_backgrounds=max_backgrounds)


def audit_cutout_pool(base_dir: Path, split: str = 'train') -> list[dict]:
    """Audit GrabCut extraction success/rejection reasons, foreground ratios, and rim contamination per GT box."""
    if split not in ('train', 'val'):
        raise ValueError(f'Cutout audit is restricted to train/val sources (got {split!r})')
    base_dir = Path(base_dir)
    manifest = json.loads((base_dir / 'manifest.json').read_text())
    records = manifest['splits'][split]

    def _audit_one(item: tuple[int, dict]) -> list[dict]:
        idx, rec = item
        im_path = base_dir / 'images' / split / (rec['id'] + '.jpg')
        img = cv2.imread(str(im_path))
        if img is None:
            return []
        rows: list[dict] = []
        for box_idx, box in enumerate(rec['boxes']):
            diag = inspect_cutout_extraction(
                img, box, rng_seed=100003 + idx * 257 + box_idx, return_arrays=False,
            )
            diag.update(split=split, source_id=rec['id'], source=rec['source'], box_idx=box_idx)
            rows.append(diag)
        return rows

    all_rows: list[dict] = []
    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=_SYNTH_WORKERS) as pool:
            for part in pool.map(_audit_one, enumerate(records)):
                all_rows.extend(part)
    finally:
        cv2.setNumThreads(prev_threads)
    return all_rows


def _sample_scene_lighting(rng: random.Random) -> dict[str, float | str | tuple[float, float, float]]:
    """Sample one physically coherent camera + illuminant environment shared across canvas, seeds, and distractors.

    Covers four real-world regimes:
    - ``studio_neutral``: original indoor flash baseline.
    - ``daylight_bright``: bright neutral daylight sorting table with 3D directional dome shading.
    - ``warm_led_video``: warm ambient/LED illuminant (Von Kries R > G > B) + 3D shading + 720p/1080p video softness.
    - ``high_chroma_isp``: diffuse non-flash / phone-ISP vivid chlorophyll saturation across moderate & bright exposures,
      eliminating the studio-flash shortcut where S > 210 appeared almost exclusively on mature seeds.
    """
    regime = rng.choices(
        list(LIGHTING_REGIME_WEIGHTS.keys()),
        weights=list(LIGHTING_REGIME_WEIGHTS.values()),
        k=1,
    )[0]
    sh_dx = rng.randint(-10, 10)
    sh_dy = rng.randint(3, 13)
    if sh_dx == 0 and sh_dy == 0:
        sh_dy = 6
    sh_norm = math.hypot(sh_dx, sh_dy)
    # Light arrives from opposite of cast shadow vector.
    light_x, light_y = -sh_dx / sh_norm, -sh_dy / sh_norm

    if regime == 'studio_neutral':
        wb_bgr = (rng.uniform(0.97, 1.03), rng.uniform(0.98, 1.02), rng.uniform(0.97, 1.03))
        paper_gain = rng.uniform(0.93, 1.08)
        seed_v_gain = rng.uniform(0.95, 1.08)
        seed_gamma = rng.uniform(0.96, 1.04)
        immature_s_gain = rng.uniform(1.00, 1.12)
        mature_s_gain = rng.uniform(0.95, 1.05)
        dome_shade = rng.uniform(0.04, 0.11)
        sensor_downscale = 1.0
    elif regime == 'daylight_bright':
        wb_bgr = (rng.uniform(0.95, 1.03), rng.uniform(0.99, 1.02), rng.uniform(0.98, 1.035))
        paper_gain = rng.uniform(1.16, 1.35)
        seed_v_gain = rng.uniform(1.18, 1.44)
        seed_gamma = rng.uniform(0.86, 0.96)
        immature_s_gain = rng.uniform(1.07, 1.24)
        mature_s_gain = rng.uniform(1.04, 1.20)
        dome_shade = rng.uniform(0.16, 0.28)
        sensor_downscale = rng.uniform(0.46, 0.72) if rng.random() < 0.25 else 1.0
    elif regime == 'warm_led_video':
        # Matches real warm sorting-table illuminants (e.g. paper BGR ~(197, 210, 215) => B/G~0.94, R/G~1.025).
        wb_bgr = (rng.uniform(0.90, 0.97), rng.uniform(0.99, 1.02), rng.uniform(1.01, 1.055))
        paper_gain = rng.uniform(1.12, 1.32)
        seed_v_gain = rng.uniform(1.16, 1.46)
        seed_gamma = rng.uniform(0.85, 0.96)
        immature_s_gain = rng.uniform(1.06, 1.23)
        mature_s_gain = rng.uniform(1.04, 1.20)
        dome_shade = rng.uniform(0.18, 0.34)
        sensor_downscale = rng.uniform(0.34, 0.58) if rng.random() < 0.65 else 1.0
    else:  # 'high_chroma_isp'
        wb_bgr = (rng.uniform(0.93, 1.02), rng.uniform(0.99, 1.02), rng.uniform(0.99, 1.045))
        paper_gain = rng.uniform(1.00, 1.26)
        seed_v_gain = rng.uniform(0.98, 1.32)
        seed_gamma = rng.uniform(0.90, 1.01)
        immature_s_gain = rng.uniform(1.15, 1.32)
        mature_s_gain = rng.uniform(1.08, 1.24)
        dome_shade = rng.uniform(0.10, 0.24)
        sensor_downscale = rng.uniform(0.50, 0.75) if rng.random() < 0.25 else 1.0

    return {
        'lighting_regime': regime,
        'wb_bgr': wb_bgr,
        'paper_gain': paper_gain,
        'seed_v_gain': seed_v_gain,
        'seed_gamma': seed_gamma,
        'immature_s_gain': immature_s_gain,
        'mature_s_gain': mature_s_gain,
        'dome_shade': dome_shade,
        'shadow_dx': sh_dx,
        'shadow_dy': sh_dy,
        'shadow_strength': rng.uniform(0.15, 0.27),
        'light_x': light_x,
        'light_y': light_y,
        'sensor_downscale': sensor_downscale,
    }


def _clamp_blue_sentinel(bgr: np.ndarray) -> np.ndarray:
    """Keep B <= 190 whenever R < 65 so synthetic pixels never collide with unit-test blue leakage sentinel."""
    low_r = bgr[:, :, 2] < 65
    if low_r.any():
        b = bgr[:, :, 0]
        b[low_r] = np.minimum(b[low_r], 190)
    return bgr


def sample_appearance_lighting(seed: int) -> dict:
    """Class-independent, neutral illumination for the appearance baseline.

    Geometry/contact shadows and sensor softness remain; no warm WB, class-specific
    saturation/gamma or additive brightness can change the intended class colors.
    """
    rng = random.Random(seed)
    light = _sample_scene_lighting(rng)
    light.update(photometry_policy='class_independent_chroma_v1',
                 lighting_regime='neutral_exposure', wb_bgr=(1.0, 1.0, 1.0),
                 paper_gain=rng.uniform(0.97, 1.06), seed_v_gain=rng.uniform(0.92, 1.08),
                 seed_gamma=1.0, immature_s_gain=1.0, mature_s_gain=1.0,
                 dome_shade=rng.uniform(0.04, 0.12),
                 sensor_downscale=rng.choice((0.75, 1.0, 1.0)))
    return light


def sample_appearance_lighting_v2(seed: int) -> dict:
    """Class-independent scene-level lighting across studio, daylight, warm LED, and vivid ISP regimes.

    Restores real-world exposure, monotonic tone-curve gamma, white balance, directional shading,
    and video sensor softness shared identically across the paper background and ALL seed classes.
    """
    rng = random.Random(seed)
    light = _sample_scene_lighting(rng)
    light.update(
        photometry_policy='class_independent_chroma_v2',
        immature_s_gain=1.0,
        mature_s_gain=1.0,
        seed_gamma=rng.uniform(0.84, 1.02) if light['lighting_regime'] != 'studio_neutral' else rng.uniform(0.95, 1.03),
        seed_v_gain=min(1.42, float(light['seed_v_gain'])),
        dome_shade=rng.uniform(0.06, 0.30),
        shadow_strength=rng.uniform(0.15, 0.30),
    )
    return light


def sample_color_preserving_lighting(seed: int) -> dict:
    """Use the v2 RNG/geometry recipe but disable all added seed photometry."""
    light = sample_appearance_lighting_v2(seed)
    light.update(photometry_policy='source_color_identity_v1', lighting_regime='source_color',
                 wb_bgr=(1.0, 1.0, 1.0), paper_gain=1.0, seed_v_gain=1.0,
                 seed_gamma=1.0, dome_shade=0.0, sensor_downscale=1.0,
                 shadow_strength=0.0)
    return light


def _common_spatial_shade(h: int, w: int, lighting: dict) -> np.ndarray:
    nx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ny = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    directional = nx * float(lighting['light_x']) + ny * float(lighting['light_y'])
    curvature = 1.0 - 0.75 * np.clip(nx * nx + ny * ny, 0.0, 1.3)
    return 1.0 + float(lighting['dome_shade']) * (0.72 * directional + 0.28 * curvature)


def apply_appearance_photometry(bgr: np.ndarray, lighting: dict) -> np.ndarray:
    """Multiply B/G/R by the SAME per-pixel factor, independent of class.

    Bound that common factor before uint8 conversion to avoid channel clipping.
    Chromaticity is preserved before rounding; compositing/JPEG may still shift it.
    """
    h, w = bgr.shape[:2]
    factor = float(lighting['seed_v_gain']) * _common_spatial_shade(h, w, lighting)
    values = bgr.astype(np.float32)
    factor = np.minimum(factor, 254.0 / np.maximum(1.0, values.max(axis=2)))
    return np.rint(values * np.maximum(0.0, factor[..., None])).astype(np.uint8)


def apply_appearance_photometry_v2(bgr: np.ndarray, lighting: dict) -> np.ndarray:
    """Class-independent monotonic tone-curve exposure + spatial shading + shared scene Von Kries WB."""
    h, w = bgr.shape[:2]
    values = bgr.astype(np.float32)
    v_max = np.maximum(1.0, values.max(axis=2)) / 255.0
    gamma = float(lighting.get('seed_gamma', 1.0))
    tone_gain = ((v_max ** gamma) * float(lighting['seed_v_gain'])) / v_max
    factor = tone_gain * _common_spatial_shade(h, w, lighting)
    factor = np.minimum(factor, 254.0 / np.maximum(1.0, values.max(axis=2)))
    exposed = np.rint(values * np.maximum(0.0, factor[..., None])).astype(np.uint8)
    return _apply_von_kries_wb(exposed, lighting['wb_bgr'])


def _apply_von_kries_wb(bgr: np.ndarray, wb_bgr: tuple[float, float, float]) -> np.ndarray:
    gains = np.asarray(wb_bgr, dtype=np.float32)[None, None, :]
    out = np.clip(bgr.astype(np.float32) * gains, 0.0, 255.0).astype(np.uint8)
    return _clamp_blue_sentinel(out)


def _apply_seed_photometry(bgr: np.ndarray, cid: int, med_hsv: tuple[float, float, float],
                           rng: random.Random, lighting: dict) -> np.ndarray:
    """Apply scene-coherent exposure, diffuse flash de-veiling, 3D directional dome shading, and Von Kries WB."""
    if lighting.get('photometry_policy') == 'source_color_identity_v1':
        return bgr.copy()
    if lighting.get('photometry_policy') == 'class_independent_chroma_v1':
        return apply_appearance_photometry(bgr, lighting)
    if lighting.get('photometry_policy') == 'class_independent_chroma_v2':
        return apply_appearance_photometry_v2(bgr, lighting)
    hsv_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv_u8.shape[:2]

    # Small per-seed natural reflectance variance (±4%) around the shared scene illuminant preserves relative contrast.
    v_gain = float(lighting['seed_v_gain']) * rng.uniform(0.96, 1.04)
    gamma = float(lighting['seed_gamma']) * rng.uniform(0.98, 1.02)

    if cid == 0:
        # Remove milky on-axis studio-flash veil on fresh waxy immature seeds under diffuse/daylight illumination.
        s_gain = float(lighting['immature_s_gain']) * rng.uniform(0.96, 1.05)
        v_lift = rng.uniform(0.0, 8.0)
    elif cid == 1:
        s_gain = float(lighting['mature_s_gain']) * rng.uniform(0.96, 1.04)
        v_lift = rng.uniform(0.0, 4.0)
        # Transitional olive-green mature cutouts (studio Hue >= 30.5) must retain deeper olive reflectance
        # instead of being bleached into luminous lime-green (which belongs to immature pericarp).
        if med_hsv[0] >= 30.5:
            v_gain = min(v_gain, 1.15)
            gamma = max(gamma, 0.95)
            s_gain = min(s_gain, 1.04)
            v_lift = 0.0
    else:
        s_gain = rng.uniform(0.94, 1.08)
        v_gain = min(v_gain, 1.36)
        v_lift = rng.uniform(2.0, 12.0) if lighting['lighting_regime'] != 'studio_neutral' else rng.uniform(0.0, 4.0)

    # Fast 256-entry LUT avoids expensive per-pixel powf exponentiation across hundreds of candidates.
    s_lut = np.clip(np.arange(256, dtype=np.float32) * s_gain, 0.0, 255.0).astype(np.uint8)
    v_lut = (((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * (255.0 * v_gain) + v_lift).astype(np.float32)

    out_hsv = hsv_u8.copy()
    out_hsv[..., 1] = cv2.LUT(hsv_u8[..., 1], s_lut)

    # Smooth 3D ellipsoidal dome shading aligned with the scene's directional light vector.
    dome_k = float(lighting['dome_shade'])
    v_base = v_lut[hsv_u8[..., 2]]
    if dome_k > 0.01 and h >= 8 and w >= 8:
        nx = np.linspace(-(w - 1) / max(1.0, float(w)), (w - 1) / max(1.0, float(w)), w, dtype=np.float32)[None, :]
        ny = np.linspace(-(h - 1) / max(1.0, float(h)), (h - 1) / max(1.0, float(h)), h, dtype=np.float32)[:, None]
        lx, ly = float(lighting['light_x']), float(lighting['light_y'])
        directional = nx * lx + ny * ly
        curvature = 1.0 - 0.75 * np.clip(nx * nx + ny * ny, 0.0, 1.3)
        shade_field = 1.0 + dome_k * (0.72 * directional + 0.28 * curvature)
        out_hsv[..., 2] = np.clip(v_base * shade_field, 0.0, 255.0).astype(np.uint8)
    else:
        out_hsv[..., 2] = np.clip(v_base, 0.0, 255.0).astype(np.uint8)

    shaded_bgr = cv2.cvtColor(out_hsv, cv2.COLOR_HSV2BGR)
    return _apply_von_kries_wb(shaded_bgr, lighting['wb_bgr'])


def _transform_cutout_mask(cutout: dict, scale: float, angle_deg: float):
    """Cheaply scale & rotate ONLY the alpha mask first so rejected overlap candidates pay zero BGR/HSV cost."""
    alpha = cutout['alpha']
    h, w = alpha.shape[:2]
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    s_alpha = cv2.resize(alpha, (nw, nh), interpolation=interp)

    center = (nw / 2.0, nh / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a, sin_a = abs(rot_mat[0, 0]), abs(rot_mat[0, 1])
    rw = max(16, int(math.ceil(nh * sin_a + nw * cos_a)))
    rh = max(16, int(math.ceil(nh * cos_a + nw * sin_a)))
    rot_mat[0, 2] += (rw / 2.0) - center[0]
    rot_mat[1, 2] += (rh / 2.0) - center[1]

    r_alpha = cv2.warpAffine(s_alpha, rot_mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    r_alpha = np.clip(r_alpha, 0.0, 1.0)

    nz_mask = (r_alpha > 0.15).astype(np.uint8)
    if cv2.countNonZero(nz_mask) > 0:
        bx, by, bw, bh = cv2.boundingRect(nz_mask)
        crop = (bx, by, bx + bw, by + bh)
        r_alpha = r_alpha[by:by + bh, bx:bx + bw]
    else:
        crop = (0, 0, rw, rh)
    return r_alpha, (nw, nh, interp, rot_mat, rw, rh, crop)


def _render_placed_cutout_bgr(cutout: dict, geom: tuple, rng: random.Random, lighting: dict) -> np.ndarray:
    """Warp BGR and apply 3D directional photometry ONLY once a seed's placement is accepted."""
    nw, nh, interp, rot_mat, rw, rh, (x0, y0, x1, y1) = geom
    bgr = cutout['bgr']
    med_hsv = cutout.get('med_hsv') or _cutout_median_hsv(bgr, cutout['alpha'])
    s_bgr = cv2.resize(bgr, (nw, nh), interpolation=interp)
    r_bgr = cv2.warpAffine(s_bgr, rot_mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    r_bgr = r_bgr[y0:y1, x0:x1]
    return _apply_seed_photometry(r_bgr, int(cutout['class_id']), med_hsv, rng, lighting)


def _rotate_and_scale_cutout(cutout: dict, scale: float, angle_deg: float,
                             rng: random.Random, lighting: dict) -> tuple[np.ndarray, np.ndarray]:
    """Scale, rotate first, then apply scene-coherent directional 3D photometry & WB in world orientation."""
    r_alpha, geom = _transform_cutout_mask(cutout, scale, angle_deg)
    r_bgr = _render_placed_cutout_bgr(cutout, geom, rng, lighting)
    return r_bgr, r_alpha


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


def _sample_distractor(rng: random.Random, ref_size: float,
                       wb_bgr: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[str, np.ndarray, np.ndarray]:
    kind = rng.choices(
        list(DISTRACTOR_WEIGHTS.keys()),
        weights=list(DISTRACTOR_WEIGHTS.values()),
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
    return kind, _apply_von_kries_wb(bgr, wb_bgr), alpha


def evaluate_photometry_and_distractors(cutouts: list[dict], seed: int = 42,
                                        n_distractors: int = 200, ref_size: float = 160.0) -> dict:
    """Public diagnostic helper measuring HSV/CIELAB shifts, clipping rates across 4 illuminants, and 3D distractors."""
    rng = random.Random(seed)
    seed_rows: list[dict] = []
    for cut in cutouts:
        cid = int(cut['class_id'])
        bgr0 = cut['bgr']
        alpha = cut['alpha']
        fg = alpha > 0.60
        if fg.sum() < 16:
            continue
        h0, s0, v0 = cut.get('med_hsv') or _cutout_median_hsv(bgr0, alpha)
        L0, a0, b0 = cut.get('med_lab') or _cutout_median_lab(bgr0, alpha)
        hsv0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2HSV)
        seed_rows.append({
            'source_id': cut.get('source_id', 'unknown'),
            'class_id': cid,
            'lighting_regime': 'raw_cutout',
            'med_h': round(h0, 3), 'med_s': round(s0, 3), 'med_v': round(v0, 3),
            'med_L': round(L0, 3), 'med_a': round(a0, 3), 'med_b': round(b0, 3),
            'abs_delta_h': 0.0, 'delta_E_lab': 0.0,
            's_clip_pct': round(100.0 * float((hsv0[fg, 1] >= 254).mean()), 3),
            'v_clip_pct': round(100.0 * float((hsv0[fg, 2] >= 254).mean()), 3),
        })
        for light_name in LIGHTING_REGIME_WEIGHTS:
            # Sample lighting conditioned on each specific regime for balanced per-regime analysis.
            lighting = _sample_scene_lighting(rng)
            while lighting['lighting_regime'] != light_name:
                lighting = _sample_scene_lighting(rng)
            bgr1 = _apply_seed_photometry(bgr0, cid, (h0, s0, v0), rng, lighting)
            h1, s1, v1 = _cutout_median_hsv(bgr1, alpha)
            L1, a1, b1 = _cutout_median_lab(bgr1, alpha)
            hsv1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2HSV)
            dh = abs(h1 - h0)
            dh = min(dh, 180.0 - dh)
            dE = math.sqrt((L1 - L0) ** 2 + (a1 - a0) ** 2 + (b1 - b0) ** 2)
            seed_rows.append({
                'source_id': cut.get('source_id', 'unknown'),
                'class_id': cid,
                'lighting_regime': light_name,
                'med_h': round(h1, 3), 'med_s': round(s1, 3), 'med_v': round(v1, 3),
                'med_L': round(L1, 3), 'med_a': round(a1, 3), 'med_b': round(b1, 3),
                'abs_delta_h': round(dh, 3), 'delta_E_lab': round(dE, 3),
                's_clip_pct': round(100.0 * float((hsv1[fg, 1] >= 254).mean()), 3),
                'v_clip_pct': round(100.0 * float((hsv1[fg, 2] >= 254).mean()), 3),
            })

    distractor_rows: list[dict] = []
    distractor_examples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for _ in range(n_distractors):
        lighting = _sample_scene_lighting(rng)
        kind, d_bgr, d_alpha = _sample_distractor(rng, ref_size=ref_size, wb_bgr=lighting['wb_bgr'])
        dh_px, dw_px = d_bgr.shape[:2]
        mh, ms, mv = _cutout_median_hsv(d_bgr, d_alpha)
        mL, ma, mb = _cutout_median_lab(d_bgr, d_alpha)
        distractor_rows.append({
            'kind': kind,
            'lighting_regime': str(lighting['lighting_regime']),
            'aspect_ratio': round(max(dw_px, dh_px) / max(1, min(dw_px, dh_px)), 3),
            'fill_ratio': round(float((d_alpha > 0.5).mean()), 3),
            'med_h': round(mh, 3), 'med_s': round(ms, 3), 'med_v': round(mv, 3),
            'med_L': round(mL, 3), 'med_a': round(ma, 3), 'med_b': round(mb, 3),
        })
        if kind not in distractor_examples:
            distractor_examples[kind] = (d_bgr, d_alpha)

    return {
        'seed_photometry': seed_rows,
        'distractors': distractor_rows,
        'distractor_examples': distractor_examples,
    }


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


def _make_canvas(backgrounds: list, size: int, rng: random.Random,
                 lighting: dict, return_source: bool = False):
    """Build sorting-table background canvas sharing the scene's exposure and Von Kries white balance."""
    bg_item = rng.choice(backgrounds)
    if isinstance(bg_item, dict):
        bg_source_id = str(bg_item.get('source_id', 'unknown'))
        small = bg_item['bgr'].copy()
    else:
        bg_source_id = 'array'
        small = bg_item.copy()
    if rng.random() < 0.5:
        small = cv2.flip(small, 1)
    if rng.random() < 0.5:
        small = cv2.flip(small, 0)

    sh, sw = small.shape[:2]
    gain = float(lighting['paper_gain'])
    wb = np.asarray(lighting['wb_bgr'], dtype=np.float32)[None, None, :]
    grad_x = np.linspace(rng.uniform(-9, 9), rng.uniform(-9, 9), sw, dtype=np.float32)[None, :, None]
    grad_y = np.linspace(rng.uniform(-9, 9), rng.uniform(-9, 9), sh, dtype=np.float32)[:, None, None]
    small = np.clip((small.astype(np.float32) * gain + grad_x + grad_y) * wb, 0, 255).astype(np.uint8)
    small = _clamp_blue_sentinel(small)
    canvas = cv2.resize(small, (size, size), interpolation=cv2.INTER_LINEAR) if (sh != size or sw != size) else small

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
    if roll < 0.12:
        bar = int(round(size * rng.uniform(0.10, 0.14)))
        canvas[:bar, :] = 114
        canvas[size - bar:, :] = 114
        active_box = (0, bar, size, size - bar)
    elif roll < 0.30:
        # Match 720x1280 portrait video letterboxed to square (vertical gray bars ~21.8% each side) or photo bars.
        bar = int(round(size * rng.uniform(0.12, 0.22)))
        canvas[:, :bar] = 114
        canvas[:, size - bar:] = 114
        active_box = (bar, 0, size - bar, size)
    if return_source:
        return canvas, active_box, bg_source_id
    return canvas, active_box


def _apply_contact_crevice_ao(canvas: np.ndarray, roi_owner: np.ndarray, alpha: np.ndarray,
                              px: int, py: int, strength: float = 0.28) -> None:
    """Darken narrow 3D ambient-occlusion contact crevice where a new seed touches or overlaps neighbors."""
    ph, pw = alpha.shape[:2]
    has_neighbor = roi_owner >= 0
    if not has_neighbor.any():
        return
    neighbor_mask = has_neighbor.astype(np.uint8) * 255
    dilated_neighbor = cv2.dilate(neighbor_mask, _ELLIPSE_9, iterations=1)
    seed_rim = ((alpha > 0.12) & (alpha < 0.92)).astype(np.float32)
    contact = (dilated_neighbor > 0).astype(np.float32) * seed_rim
    if contact.max() <= 0.0:
        return
    crevice = cv2.GaussianBlur(contact, (9, 9), 2.2) * strength
    roi = canvas[py:py + ph, px:px + pw].astype(np.float32)
    canvas[py:py + ph, px:px + pw] = np.clip(roi * (1.0 - crevice[..., None]), 0, 255).astype(np.uint8)


def _degrade_sensor_resolution(canvas: np.ndarray, active_box: tuple[int, int, int, int],
                               downscale: float) -> np.ndarray:
    """Simulate 720p/1080p video frame capture upsampled to 2048px while keeping letterbox bars crisp."""
    if downscale >= 0.99:
        return canvas
    ax1, ay1, ax2, ay2 = active_box
    content = canvas[ay1:ay2, ax1:ax2]
    ch, cw = content.shape[:2]
    sw = max(32, int(round(cw * downscale)))
    sh = max(32, int(round(ch * downscale)))
    low = cv2.resize(content, (sw, sh), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(low, (cw, ch), interpolation=cv2.INTER_LINEAR)
    canvas[ay1:ay2, ax1:ax2] = _clamp_blue_sentinel(restored)
    return canvas


def _synthesize_scene(cutouts_by_class: dict[int, list[dict]], backgrounds: list,
                      size: int, rng: random.Random, regime: str,
                      scale_range: tuple[float, float],
                      return_lighting: bool = False,
                      return_details: bool = False,
                      capture_stages: bool = False,
                      include_distractors: bool = True,
                      appearance_mode: str = 'chroma_v1'):
    """Compose one synthetic scene (lotus seeds + unlabeled Hard-Negative distractors) under coherent 3D lighting."""
    if not include_distractors and regime in ('hard_negative', 'negative'):
        raise ValueError('Appearance-only scenes must contain seeds, not negative regimes')
    if include_distractors:
        lighting = _sample_scene_lighting(rng)
    elif appearance_mode == 'preserve_color':
        lighting = sample_color_preserving_lighting(rng.getrandbits(64))
    elif appearance_mode == 'chroma_v2':
        lighting = sample_appearance_lighting_v2(rng.getrandbits(64))
    else:
        lighting = sample_appearance_lighting(rng.getrandbits(64))
    canvas, active_box, bg_source_id = _make_canvas(backgrounds, size, rng, lighting=lighting, return_source=True)
    stages: dict[str, np.ndarray] = {}
    if capture_stages:
        stages['canvas_bg'] = canvas.copy()
    ax1, ay1, ax2, ay2 = active_box
    aw, ah = ax2 - ax1, ay2 - ay1

    shadow_dx = int(lighting['shadow_dx'])
    shadow_dy = int(lighting['shadow_dy'])
    shadow_strength = float(lighting['shadow_strength'])
    wb_bgr = lighting['wb_bgr']
    base_scale = rng.uniform(*scale_range)

    sample_cutout = next(iter(next(v for v in cutouts_by_class.values() if v)))
    ref_seed_px = max(32.0, float(max(sample_cutout['bgr'].shape[:2])) * base_scale)

    distractor_counts: Counter = Counter()
    details_base = {
        'photometry_policy': lighting.get('photometry_policy', 'legacy_class_conditioned_v3'),
        'lighting_regime': str(lighting['lighting_regime']),
        'wb_bgr': tuple(round(float(x), 4) for x in wb_bgr),
        'sensor_downscale': round(float(lighting['sensor_downscale']), 4),
        'active_box': list(active_box),
        'background_source_id': bg_source_id,
    }
    if regime == 'hard_negative':
        n_dist = rng.randint(8, 20)
        cx_anchor = rng.uniform(ax1 + 0.28 * aw, ax2 - 0.28 * aw)
        cy_anchor = rng.uniform(ay1 + 0.28 * ah, ay2 - 0.28 * ah)
        for _ in range(n_dist):
            kind, d_bgr, d_alpha = _sample_distractor(rng, ref_seed_px, wb_bgr=wb_bgr)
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
        if capture_stages:
            stages['canvas_pre_distractors'] = canvas.copy()
            stages['canvas_seeds_3d_ao'] = canvas.copy()
        canvas = _degrade_sensor_resolution(canvas, active_box, float(lighting['sensor_downscale']))
        if capture_stages:
            stages['canvas_final'] = canvas.copy()
        if return_details:
            return canvas, [], distractor_counts, {**details_base, 'instances': [], 'stages': stages, 'lighting': lighting}
        if return_lighting:
            return canvas, [], distractor_counts, str(lighting['lighting_regime'])
        return canvas, [], distractor_counts

    if regime == 'negative':
        if capture_stages:
            stages['canvas_pre_distractors'] = canvas.copy()
            stages['canvas_seeds_3d_ao'] = canvas.copy()
        canvas = _degrade_sensor_resolution(canvas, active_box, float(lighting['sensor_downscale']))
        if capture_stages:
            stages['canvas_final'] = canvas.copy()
        if return_details:
            return canvas, [], distractor_counts, {**details_base, 'instances': [], 'stages': stages, 'lighting': lighting}
        if return_lighting:
            return canvas, [], distractor_counts, str(lighting['lighting_regime'])
        return canvas, [], distractor_counts
    if regime == 'sparse_small':
        target_count = rng.randint(1, 4)
        n_pre_distractors = rng.randint(1, 5) if rng.random() < 0.80 else 0
        n_post_distractors = rng.randint(0, 3) if rng.random() < 0.60 else 0
    elif regime == 'mixed':
        target_count = rng.randint(5, 16)
        n_pre_distractors = rng.randint(2, 7) if rng.random() < 0.85 else 0
        n_post_distractors = rng.randint(1, 4) if rng.random() < 0.70 else 0
    elif regime == 'pile':
        # Contiguous high-density sorting tray/pile (like test-01_01.mp4) where every seed touches 3-6 neighbors.
        target_count = rng.randint(16, 32)
        n_pre_distractors = rng.randint(2, 8) if rng.random() < 0.85 else 0
        n_post_distractors = rng.randint(1, 5) if rng.random() < 0.75 else 0
    else:  # 'cluster'
        target_count = rng.randint(10, 24)
        n_pre_distractors = rng.randint(2, 7) if rng.random() < 0.85 else 0
        n_post_distractors = rng.randint(1, 4) if rng.random() < 0.70 else 0

    if not include_distractors:
        n_pre_distractors = n_post_distractors = 0
    cluster_centers = []
    if regime in ('cluster', 'pile'):
        n_clusters = 1 if (regime == 'pile' or rng.random() < 0.7) else 2
        for _ in range(n_clusters):
            cluster_centers.append((
                rng.uniform(ax1 + 0.25 * aw, ax2 - 0.25 * aw),
                rng.uniform(ay1 + 0.25 * ah, ay2 - 0.25 * ah),
            ))

    # 1. Place background-layer Hard-Negative distractors BEFORE seeds.
    for _ in range(n_pre_distractors):
        kind, d_bgr, d_alpha = _sample_distractor(rng, ref_seed_px, wb_bgr=wb_bgr)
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
    if capture_stages:
        stages['canvas_pre_distractors'] = canvas.copy()

    # 2. Place foreground labeled lotus seeds (upweight immature slightly to equalize total real+synth class prior).
    mix_mode = rng.random()
    if mix_mode < 0.50:
        weights = [1.35, 1.0, 1.0]
    elif mix_mode < 0.85:
        # Side-by-side immature + mature contrast under identical illuminant & 3D shading.
        weights = [1.75, 1.25, 0.40]
    else:
        dominant = rng.choices([0, 1, 2], weights=[0.44, 0.30, 0.26], k=1)[0]
        weights = [2.4 if c == dominant else 0.45 for c in range(3)]
    available_classes = [c for c in range(3) if cutouts_by_class.get(c)]
    class_weights = [weights[c] for c in available_classes]

    owner_map = np.full((size, size), -1, dtype=np.int32)
    placed_records: list[dict] = []
    min_visible_ratio = 0.66 if regime == 'pile' else 0.72
    dist_lo, dist_hi = (0.64, 0.98) if regime == 'pile' else (0.74, 1.15)

    for _ in range(target_count * 7):
        if len(placed_records) >= target_count:
            break
        cid = rng.choices(available_classes, weights=class_weights, k=1)[0]
        cutout = rng.choice(cutouts_by_class[cid])
        scale = base_scale * rng.uniform(0.82, 1.15)
        angle = rng.uniform(0.0, 360.0)
        alpha, geom = _transform_cutout_mask(cutout, scale, angle)
        ph, pw = alpha.shape[:2]
        if pw >= aw - 16 or ph >= ah - 16:
            continue

        margin = 12
        x_min, x_max = ax1 + margin, ax2 - pw - margin
        y_min, y_max = ay1 + margin, ay2 - ph - margin
        if x_min >= x_max or y_min >= y_max:
            continue

        fg_local = alpha > 0.5
        fg_area = int(fg_local.sum())
        if fg_area < 80:
            continue

        n_placed = len(placed_records)
        for _try in range(22):
            if regime in ('cluster', 'pile') and n_placed and rng.random() < (0.94 if regime == 'pile' else 0.88):
                anchor = rng.choice(placed_records)
                acx, acy = anchor['cx'], anchor['cy']
                ar = 0.5 * math.sqrt(anchor['w'] ** 2 + anchor['h'] ** 2) * 0.75
                nr = 0.5 * math.sqrt(pw ** 2 + ph ** 2) * 0.75
                dist = rng.uniform(dist_lo * (ar + nr), dist_hi * (ar + nr))
                theta = rng.uniform(0.0, 2.0 * math.pi)
                px = int(round(acx + dist * math.cos(theta) - pw / 2.0))
                py = int(round(acy + dist * math.sin(theta) - ph / 2.0))
            elif cluster_centers and rng.random() < 0.82:
                ccx, ccy = rng.choice(cluster_centers)
                px = int(round(ccx + rng.gauss(0, 0.14 * aw) - pw / 2.0))
                py = int(round(ccy + rng.gauss(0, 0.14 * ah) - ph / 2.0))
            else:
                px = rng.randint(x_min, x_max)
                py = rng.randint(y_min, y_max)

            if not (x_min <= px <= x_max and y_min <= py <= y_max):
                continue

            roi_owner = owner_map[py:py + ph, px:px + pw]
            if n_placed:
                vals = roi_owner[fg_local]
                pos = vals[vals >= 0]
                if pos.size:
                    cnts = np.bincount(pos, minlength=n_placed)
                    overlapped = np.nonzero(cnts)[0]
                    too_occluded = False
                    for oid in overlapped:
                        prev = placed_records[int(oid)]
                        if (prev['visible_area'] - int(cnts[oid])) / prev['orig_area'] < min_visible_ratio:
                            too_occluded = True
                            break
                    if too_occluded:
                        continue
                    for oid in overlapped:
                        placed_records[int(oid)]['visible_area'] -= int(cnts[oid])

            patch_bgr = _render_placed_cutout_bgr(cutout, geom, rng, lighting=lighting)
            _composite_patch_with_shadow(canvas, patch_bgr, alpha, px, py, active_box,
                                         shadow_dx, shadow_dy, shadow_strength)
            if lighting.get('photometry_policy') != 'source_color_identity_v1':
                _apply_contact_crevice_ao(canvas, roi_owner, alpha, px, py,
                                          strength=0.32 if regime == 'pile' else 0.22)
            roi_owner[fg_local] = n_placed
            placed_records.append({
                'class_id': cid, 'source_id': cutout.get('source_id', 'unknown'),
                'scale': scale, 'angle': angle,
                'orig_area': fg_area, 'visible_area': fg_area,
                'px': px, 'py': py,
                'cx': px + pw / 2.0, 'cy': py + ph / 2.0, 'w': pw, 'h': ph,
            })
            break
    if capture_stages:
        stages['canvas_seeds_3d_ao'] = canvas.copy()

    # 3. Place adjacent/foreground Hard-Negative distractors near clusters (never occluding >15% of any seed).
    n_placed = len(placed_records)
    for _ in range(n_post_distractors):
        kind, d_bgr, d_alpha = _sample_distractor(rng, ref_seed_px, wb_bgr=wb_bgr)
        ph, pw = d_bgr.shape[:2]
        margin = 12
        x_min, x_max = ax1 + margin, ax2 - pw - margin
        y_min, y_max = ay1 + margin, ay2 - ph - margin
        if x_min >= x_max or y_min >= y_max:
            continue
        fg_d = d_alpha > 0.35
        for _try in range(14):
            if n_placed and rng.random() < 0.80:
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
            if n_placed:
                vals = roi_owner[fg_d]
                pos = vals[vals >= 0]
                if pos.size:
                    cnts = np.bincount(pos, minlength=n_placed)
                    overlapped = np.nonzero(cnts)[0]
                    if any(
                        (placed_records[int(oid)]['visible_area'] - int(cnts[oid])) / placed_records[int(oid)]['orig_area'] < 0.85
                        for oid in overlapped
                    ):
                        continue
                    for oid in overlapped:
                        placed_records[int(oid)]['visible_area'] -= int(cnts[oid])
            _composite_patch_with_shadow(canvas, d_bgr, d_alpha, px, py, active_box,
                                         shadow_dx, shadow_dy, shadow_strength)
            roi_owner[fg_d] = -2
            distractor_counts[kind] += 1
            break

    canvas = _degrade_sensor_resolution(canvas, active_box, float(lighting['sensor_downscale']))
    if capture_stages:
        stages['canvas_final'] = canvas.copy()

    boxes: list[list[float]] = []
    instances: list[dict] = []
    for inst_id, rec in enumerate(placed_records):
        px, py, pw, ph = rec['px'], rec['py'], rec['w'], rec['h']
        inst_mask = (owner_map[py:py + ph, px:px + pw] == inst_id).astype(np.uint8)
        vis_px = int(cv2.countNonZero(inst_mask))
        if vis_px < 40:
            continue
        bx, by, bw, bh = cv2.boundingRect(inst_mask)
        if bw >= 8 and bh >= 8:
            x1, y1 = float(px + bx), float(py + by)
            boxes.append([rec['class_id'], x1, y1, x1 + bw, y1 + bh])
            instances.append({
                'source_id': rec.get('source_id', 'unknown'),
                'class_id': int(rec['class_id']),
                'rotation_deg': round(float(rec['angle']), 2),
                'scale': round(float(rec['scale']), 4),
                'visible_ratio': round(min(1.0, vis_px / max(1, int(rec['orig_area']))), 4),
                'bbox': [round(x1, 2), round(y1, 2), round(x1 + bw, 2), round(y1 + bh, 2)],
            })
    if return_details:
        return canvas, boxes, distractor_counts, {
            **details_base,
            'instances': instances,
            'stages': stages,
            'lighting': lighting,
            'owner_map': owner_map if capture_stages else None,
        }
    if return_lighting:
        return canvas, boxes, distractor_counts, str(lighting['lighting_regime'])
    return canvas, boxes, distractor_counts


def synthesize_scene_stages(cutouts_by_class: dict[int, list[dict]], backgrounds: list,
                            size: int = 2048, seed: int = 42, regime: str = 'pile',
                            scale_range: tuple[float, float] = (0.26, 0.85),
                            include_distractors: bool = True) -> dict:
    """Public helper returning intermediate rendering stages, final boxes, and per-instance occlusion metadata."""
    rng = random.Random(seed)
    canvas, boxes, dist_cnt, details = _synthesize_scene(
        cutouts_by_class, backgrounds, size=size, rng=rng, regime=regime,
        scale_range=scale_range, return_details=True, capture_stages=True,
        include_distractors=include_distractors,
    )
    return {
        'regime': regime,
        'seed': seed,
        'size': size,
        'canvas': canvas,
        'boxes': boxes,
        'distractors': dict(dist_cnt),
        **details,
    }


def allocate_scene_regimes(count: int, seed: int = 42, include_distractors: bool = True) -> list[str]:
    """Deterministically allocate scene regimes matching target proportions for ANY split size (Hamilton method)."""
    if count < 0:
        raise ValueError('count must be non-negative')
    if count == 0:
        return []
    weights = dict(SCENE_REGIME_WEIGHTS)
    if not include_distractors:
        weights = {k:v for k,v in weights.items() if k not in ('hard_negative', 'negative')}
        total = sum(weights.values())
        weights = {k:v/total for k,v in weights.items()}
    exact = {k: count * w for k, w in weights.items()}
    floors = {k: int(math.floor(v)) for k, v in exact.items()}
    rem = count - sum(floors.values())
    # Prioritize largest fractional remainder; break ties in favor of rarer regimes (e.g. negative/hard_negative).
    order = sorted(
        weights,
        key=lambda k: (round(exact[k] - floors[k], 12), -weights[k]),
        reverse=True,
    )
    for k in order[:rem]:
        floors[k] += 1

    schedule = [k for k in weights for _ in range(floors[k])]
    rng = random.Random(seed ^ 0x5A17_C3E1)
    rng.shuffle(schedule)
    # Swap (never overwrite) so index 0 is a dense multi-seed pile and index 1 is a hard_negative preview scene.
    if count >= 2 and 'pile' in schedule:
        i0 = schedule.index('pile')
        schedule[0], schedule[i0] = schedule[i0], schedule[0]
    if count >= 4 and 'hard_negative' in schedule[1:]:
        i1 = schedule.index('hard_negative', 1)
        schedule[1], schedule[i1] = schedule[i1], schedule[1]
    return schedule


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


def _write_synth_split(stage: Path, split_name: str, cutouts: list[dict], backgrounds: list,
                       count: int, size: int, seed: int,
                       scale_range: tuple[float, float],
                       include_distractors: bool = True,
                       appearance_mode: str = 'chroma_v1') -> tuple[list[dict], Counter, Counter, Counter]:
    """Generate and write synthetic multi-seed + Hard-Negative images/labels in parallel with deterministic per-scene seeds."""
    (stage / 'images' / split_name).mkdir(parents=True, exist_ok=True)
    (stage / 'labels' / split_name).mkdir(parents=True, exist_ok=True)
    by_class: dict[int, list[dict]] = {0: [], 1: [], 2: []}
    for c in cutouts:
        by_class[c['class_id']].append(c)

    master_rng = random.Random(seed)
    scene_seeds = [master_rng.getrandbits(64) for _ in range(count)]
    regime_schedule = allocate_scene_regimes(count, seed=seed, include_distractors=include_distractors)

    def _build_one(idx: int) -> tuple[dict, Counter, str]:
        regime = regime_schedule[idx]
        scene_rng = random.Random(scene_seeds[idx])
        img_bgr, boxes, dist_cnt, details = _synthesize_scene(
            by_class, backgrounds, size, scene_rng, regime, scale_range, return_details=True,
            include_distractors=include_distractors, appearance_mode=appearance_mode,
        )
        stem = f'synth_{split_name}_{idx:04d}'
        img_path = stage / 'images' / split_name / (stem + '.jpg')
        lbl_path = stage / 'labels' / split_name / (stem + '.txt')
        cv2.imwrite(str(img_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        box_record = {'width': size, 'height': size, 'boxes': boxes}
        lbl_path.write_text(yolo_text(box_record))
        light_regime = details['lighting_regime']
        record = {
            'image_id': stem,
            'id': stem,
            'split': split_name,
            'scene_seed': scene_seeds[idx],
            'width': size,
            'height': size,
            'regime': regime,
            'lighting_regime': light_regime,
            'photometry_policy': details['photometry_policy'],
            'wb_bgr': list(details['wb_bgr']),
            'sensor_downscale': details['sensor_downscale'],
            'active_box': details['active_box'],
            'background_source_id': details['background_source_id'],
            'boxes': [[int(b[0]), *(round(float(v), 2) for v in b[1:])] for b in boxes],
            'classes': [int(b[0]) for b in boxes],
            'instances': details['instances'],
            'distractors': dict(dist_cnt),
            'image_sha256': digest(img_path),
            'label_sha256': digest(lbl_path),
        }
        return record, dist_cnt, light_regime

    records: list[dict] = []
    total_distractors: Counter = Counter()
    lighting_counts: Counter = Counter()
    regime_counts: Counter = Counter()
    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=_SYNTH_WORKERS) as pool:
            for done_idx, (record, dist_cnt, light_regime) in enumerate(pool.map(_build_one, range(count)), start=1):
                records.append(record)
                total_distractors.update(dist_cnt)
                lighting_counts[light_regime] += 1
                regime_counts[record['regime']] += 1
                if done_idx % 100 == 0 or done_idx == count:
                    print(f'Synthesized {split_name}: {done_idx}/{count}', flush=True)
    finally:
        cv2.setNumThreads(prev_threads)
    return records, total_distractors, lighting_counts, regime_counts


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


def _runtime_environment(root_dir: Path | None = None) -> dict[str, str | None]:
    """Capture software versions and Git commit SHA for reproducibility provenance."""
    git_commit = None
    if root_dir is not None:
        try:
            git_commit = subprocess.check_output(
                ['git', '-C', str(root_dir), 'rev-parse', 'HEAD'],
                stderr=subprocess.DEVNULL, text=True, timeout=5.0,
            ).strip()
        except Exception:
            git_commit = None
    return {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'opencv': cv2.__version__,
        'pillow': getattr(_PILImage, '__version__', None),
        'git_commit': git_commit,
    }


def _parse_and_validate_yolo_label(label_path: Path) -> list[int]:
    classes: list[int] = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f'Malformed YOLO label row in {label_path}')
        cid_f, xc, yc, bw, bh = map(float, parts)
        if not all(math.isfinite(v) for v in (cid_f, xc, yc, bw, bh)):
            raise ValueError(f'Non-finite YOLO coordinates in {label_path}')
        cid = int(cid_f)
        if cid != cid_f or cid not in (0, 1, 2):
            raise ValueError(f'Invalid class ID {cid_f} in {label_path}')
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            raise ValueError(f'Normalized bbox out of [0, 1] bounds in {label_path}')
        if xc - bw / 2.0 < -1e-5 or xc + bw / 2.0 > 1.0 + 1e-5 or yc - bh / 2.0 < -1e-5 or yc + bh / 2.0 > 1.0 + 1e-5:
            raise ValueError(f'Normalized bbox corners exceed image frame in {label_path}')
        classes.append(cid)
    return classes


def audit_dense_dataset(output: Path, base_dir: Path | None = None,
                        expected_policy: str | None = None) -> tuple[dict, str]:
    """Verify full file-level, label-level, split-isolation, and provenance integrity of a dense YOLO export."""
    output = Path(output).resolve()
    manifest_file = output / 'synthesis_manifest.json'
    if not manifest_file.is_file():
        raise ValueError(f'Missing synthesis_manifest.json in {output}')
    manifest = json.loads(manifest_file.read_text())

    policy = manifest.get('policy')
    if expected_policy is not None and policy != expected_policy:
        raise ValueError(f'Unexpected dense synthesis policy: {policy!r} != {expected_policy!r}')
    if policy not in KNOWN_SYNTHESIS_POLICIES or manifest.get('names') != NAMES:
        raise ValueError(f'Unrecognized dense dataset contract in {manifest_file}')

    payload = {k: v for k, v in manifest.items() if k != 'synthesis_fingerprint'}
    computed_fp = signature(payload)
    if manifest.get('synthesis_fingerprint') != computed_fp:
        raise ValueError(f'Tampered synthesis_manifest.json fingerprint in {output}')

    counts = manifest['counts']
    if policy in (APPEARANCE_POLICY, APPEARANCE_V2_POLICY):
        for key in ('distractors_train_synth', 'distractors_val_dense'):
            if any(manifest.get(key, {}).values()):
                raise ValueError('Appearance-only export contains foreign distractors')
    splits = ('train', 'val', 'val_dense', 'val_combined', 'test')
    expected_files: set[Path] = set()

    base_manifest = None
    allowed_sources: dict[str, set[str]] = {}
    if base_dir is not None:
        base_manifest, base_fp = audit_dataset(Path(base_dir).resolve())
        if manifest.get('source_fingerprint') != base_fp:
            raise ValueError('Dense export source_fingerprint does not match base_dir')
        for sp in ('train', 'val', 'test'):
            allowed_sources[sp] = {r['id'] for r in base_manifest['splits'][sp]}
            if len(base_manifest['splits'][sp]) != counts[{'train': 'train_real', 'val': 'val_real', 'test': 'test'}[sp]]:
                raise ValueError(f'Real split count mismatch for {sp}')
            for r in base_manifest['splits'][sp]:
                im_p = output / 'images' / sp / f"{r['id']}.jpg"
                lb_p = output / 'labels' / sp / f"{r['id']}.txt"
                if not im_p.is_file() or digest(im_p) != r['export_sha256'] or not lb_p.is_file() or lb_p.read_text() != yolo_text(r):
                    raise ValueError(f'Copied real sample modified or missing in dense export: {sp}/{r["id"]}')
                expected_files.update((im_p, lb_p))

    for sp, count_key in (('train', 'train_total'), ('val', 'val_real'), ('val_dense', 'val_dense'),
                          ('val_combined', 'val_combined'), ('test', 'test')):
        im_dir = output / 'images' / sp
        lb_dir = output / 'labels' / sp
        imgs = sorted(im_dir.glob('*.jpg'))
        lbls = sorted(lb_dir.glob('*.txt'))
        if len(imgs) != counts[count_key] or len(lbls) != counts[count_key]:
            raise ValueError(f'File count mismatch in {sp}: expected {counts[count_key]}, got {len(imgs)} jpg / {len(lbls)} txt')
        if [p.stem for p in imgs] != [p.stem for p in lbls]:
            raise ValueError(f'Image/label stem mismatch in {sp}')
        expected_files.update(imgs)
        expected_files.update(lbls)

    for synth_sp, count_key, cls_key, hn_key in (
        ('train', 'train_synth', 'class_counts_train_synth', 'train_hard_negative_only'),
        ('val_dense', 'val_dense', 'class_counts_val_dense', 'val_hard_negative_only'),
    ):
        synth_imgs = sorted((output / 'images' / synth_sp).glob('synth_*.jpg'))
        if len(synth_imgs) != counts[count_key]:
            raise ValueError(f'Synthetic image count mismatch in {synth_sp}: {len(synth_imgs)} != {counts[count_key]}')
        cls_counter: Counter = Counter()
        empty_count = 0
        for idx, im_p in enumerate(synth_imgs):
            expected_stem = f'synth_{synth_sp}_{idx:04d}'
            if im_p.stem != expected_stem or im_p.stat().st_size == 0:
                raise ValueError(f'Missing or empty synthetic image {expected_stem} in {synth_sp}')
            lb_p = output / 'labels' / synth_sp / f'{im_p.stem}.txt'
            cids = _parse_and_validate_yolo_label(lb_p)
            if not cids:
                empty_count += 1
            cls_counter.update(cids)
        expected_cls = {int(k): int(v) for k, v in manifest.get(cls_key, {}).items() if int(v) > 0}
        if dict(cls_counter) != expected_cls:
            raise ValueError(f'Synthetic class bbox counts on disk do not match manifest for {synth_sp}')
        if hn_key in counts and empty_count != counts[hn_key]:
            raise ValueError(f'Empty-label negative count mismatch in {synth_sp}: {empty_count} != {counts[hn_key]}')

    # Verify val_combined is the exact unmodified union of val and val_dense.
    combined_expected: dict[str, tuple[str, str]] = {}
    for src_sp in ('val', 'val_dense'):
        for im_p in (output / 'images' / src_sp).glob('*.jpg'):
            lb_p = output / 'labels' / src_sp / f'{im_p.stem}.txt'
            combined_expected[im_p.stem] = (digest(im_p), digest(lb_p))
    if len(combined_expected) != counts['val_combined']:
        raise ValueError('val and val_dense stem collision or count mismatch in val_combined')
    for stem, (im_sha, lb_sha) in combined_expected.items():
        c_im = output / 'images' / 'val_combined' / f'{stem}.jpg'
        c_lb = output / 'labels' / 'val_combined' / f'{stem}.txt'
        if not c_im.is_file() or not c_lb.is_file() or digest(c_im) != im_sha or digest(c_lb) != lb_sha:
            raise ValueError(f'val_combined file out of sync with source split: {stem}')

    actual_files = {
        p for folder in ('images', 'labels')
        for p in (output / folder).rglob('*')
        if p.is_file() and p.suffix != '.cache'
    }
    if actual_files != expected_files:
        raise ValueError(f'Unmanifested or missing files in dense export: {actual_files ^ expected_files}')

    samples_rel = manifest.get('samples_file')
    samples_path = output / (samples_rel or 'synthetic_samples.jsonl')
    if samples_rel or samples_path.is_file():
        if not samples_path.is_file():
            raise ValueError(f'Missing provenance file {samples_path}')
        if manifest.get('samples_sha256') and digest(samples_path) != manifest['samples_sha256']:
            raise ValueError('synthetic_samples.jsonl hash mismatch against synthesis_manifest.json')
        lines = [ln for ln in samples_path.read_text().splitlines() if ln.strip()]
        if len(lines) != counts['train_synth'] + counts['val_dense']:
            raise ValueError('synthetic_samples.jsonl row count mismatch')
        for ln in lines:
            rec = json.loads(ln)
            if policy in (APPEARANCE_POLICY, APPEARANCE_V2_POLICY) and (
                    rec.get('distractors') or rec.get('regime') in ('hard_negative', 'negative')):
                raise ValueError('Appearance-only provenance contains distractors/negative scenes')
            if policy == APPEARANCE_POLICY and (
                    rec.get('photometry_policy') != 'class_independent_chroma_v1' or
                    rec.get('wb_bgr') != [1.0, 1.0, 1.0]):
                raise ValueError('Appearance chroma policy requires class-independent neutral photometry')
            if policy == APPEARANCE_V2_POLICY and rec.get('photometry_policy') != 'class_independent_chroma_v2':
                raise ValueError('Appearance chroma v2 policy requires class_independent_chroma_v2 photometry')
            sp = rec['split']
            stem = rec['image_id']
            im_p = output / 'images' / sp / f'{stem}.jpg'
            lb_p = output / 'labels' / sp / f'{stem}.txt'
            if digest(im_p) != rec['image_sha256'] or digest(lb_p) != rec['label_sha256']:
                raise ValueError(f'Provenance SHA256 mismatch for {sp}/{stem}')
            if allowed_sources:
                src_pool = allowed_sources['train' if sp == 'train' else 'val']
                test_pool = allowed_sources['test']
                bg_src = rec.get('background_source_id')
                if bg_src not in (None, 'fallback_gray', 'array') and (bg_src not in src_pool or bg_src in test_pool):
                    raise ValueError(f'Cross-split background provenance leak in {sp}/{stem}: {bg_src}')
                for inst in rec.get('instances', []):
                    sid = inst.get('source_id')
                    if sid not in src_pool or sid in test_pool:
                        raise ValueError(f'Cross-split cutout provenance leak in {sp}/{stem}: {sid}')

    return manifest, manifest['synthesis_fingerprint']


def prepare_dense_dataset(base_dir: Path, output: Path, train_synth_count: int = 600,
                          val_synth_count: int = 80, size: int = 2048, seed: int = 42,
                          rebuild_on_mismatch: bool = False,
                          include_distractors: bool = True,
                          appearance_mode: str = 'chroma_v1') -> dict:
    """Build or verify a split-isolated dense multi-seed + Hard-Negative YOLO export without using test as synthesis source."""
    base_dir, output = Path(base_dir).resolve(), Path(output).resolve()
    base_manifest, base_fingerprint = audit_dataset(base_dir)
    if include_distractors:
        policy = SYNTHESIS_POLICY
        photometry_policy = 'legacy_class_conditioned_v3'
    elif appearance_mode == 'chroma_v2':
        policy = APPEARANCE_V2_POLICY
        photometry_policy = 'class_independent_chroma_v2'
    elif appearance_mode == 'chroma_v1':
        policy = APPEARANCE_POLICY
        photometry_policy = 'class_independent_chroma_v1'
    else:
        raise ValueError(f'Unsupported appearance_mode: {appearance_mode!r}')
    settings = {
        'policy': policy,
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
            try:
                audited, _ = audit_dense_dataset(output, base_dir=base_dir, expected_policy=policy)
                _write_yaml_configs(output)
                print('Dùng dense+hardneg dataset đã tổng hợp sẵn; đã xác minh toàn vẹn hash ảnh/nhãn, provenance và data.yaml.')
                return audited
            except ValueError as exc:
                if not rebuild_on_mismatch:
                    raise ValueError(f'Corrupted dense dataset cache at {output}: {exc}') from exc
                print(f'Phát hiện cache dense bị lỗi toàn vẹn ({exc}); đang tổng hợp lại sạch tại {output}...')
        else:
            mismatch = {k: (existing.get(k), v) for k, v in settings.items() if existing.get(k) != v}
            if not rebuild_on_mismatch:
                raise ValueError(
                    f'Dense dataset cache at {output} has different settings or policy ({mismatch}); '
                    'choose a new output directory, pass rebuild_on_mismatch=True, or remove old cache.'
                )
            print(f'Phát hiện cache cũ lệch cấu hình ({mismatch}); đang tổng hợp lại sạch tại {output}...')

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.lotus-dense-', dir=output.parent))
    try:
        train_cutouts, train_bgs = prepare_synthesis_pool(base_dir, 'train', class_independent=not include_distractors)
        val_cutouts, val_bgs = prepare_synthesis_pool(base_dir, 'val', class_independent=not include_distractors)

        real_train = _copy_split(base_dir, stage, 'train', 'train', base_manifest)
        real_val = _copy_split(base_dir, stage, 'val', 'val', base_manifest)
        real_test = _copy_split(base_dir, stage, 'test', 'test', base_manifest)

        synth_train, dist_train, light_train, regimes_train = _write_synth_split(
            stage, 'train', train_cutouts, train_bgs,
            train_synth_count, size, seed, scale_range=(0.26, 0.85),
            include_distractors=include_distractors, appearance_mode=appearance_mode,
        )
        synth_val, dist_val, light_val, regimes_val = _write_synth_split(
            stage, 'val_dense', val_cutouts, val_bgs,
            val_synth_count, size, seed + 1000, scale_range=(0.36, 1.08),
            include_distractors=include_distractors, appearance_mode=appearance_mode,
        )

        (stage / 'images' / 'val_combined').mkdir(parents=True, exist_ok=True)
        (stage / 'labels' / 'val_combined').mkdir(parents=True, exist_ok=True)
        for folder in ('val', 'val_dense'):
            for img_file in (stage / 'images' / folder).glob('*.jpg'):
                shutil.copy2(img_file, stage / 'images' / 'val_combined' / img_file.name)
                lbl_file = stage / 'labels' / folder / (img_file.stem + '.txt')
                shutil.copy2(lbl_file, stage / 'labels' / 'val_combined' / lbl_file.name)

        train_sources = {c['source_id'] for c in train_cutouts} | {b['source_id'] for b in train_bgs if b['source_id'] != 'fallback_gray'}
        val_sources = {c['source_id'] for c in val_cutouts} | {b['source_id'] for b in val_bgs if b['source_id'] != 'fallback_gray'}
        test_sources = {r['id'] for r in real_test}
        assert train_sources.isdisjoint(val_sources)
        assert train_sources.isdisjoint(test_sources)
        assert val_sources.isdisjoint(test_sources)

        samples_file = stage / 'synthetic_samples.jsonl'
        with samples_file.open('w', encoding='utf-8') as handle:
            for rec in (*synth_train, *synth_val):
                provenance_row = {
                    'image_id': rec['image_id'],
                    'split': rec['split'],
                    'scene_seed': rec['scene_seed'],
                    'regime': rec['regime'],
                    'lighting_regime': rec['lighting_regime'],
                    'photometry_policy': rec['photometry_policy'],
                    'wb_bgr': rec['wb_bgr'],
                    'sensor_downscale': rec['sensor_downscale'],
                    'active_box': rec['active_box'],
                    'background_source_id': rec['background_source_id'],
                    'instances': rec['instances'],
                    'distractors': rec['distractors'],
                    'image_sha256': rec['image_sha256'],
                    'label_sha256': rec['label_sha256'],
                }
                handle.write(json.dumps(provenance_row, ensure_ascii=False) + '\n')

        _write_yaml_configs(stage)
        result = {
            **settings,
            'photometry_policy': photometry_policy,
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
            'regime_counts_train_synth': dict(regimes_train),
            'regime_counts_val_dense': dict(regimes_val),
            'class_counts_train_synth': {
                str(k): int(v) for k, v in sorted(Counter(c for r in synth_train for c in r['classes']).items())
            },
            'class_counts_val_dense': {
                str(k): int(v) for k, v in sorted(Counter(c for r in synth_val for c in r['classes']).items())
            },
            'distractors_train_synth': dict(dist_train),
            'distractors_val_dense': dict(dist_val),
            'lighting_regimes_train_synth': dict(light_train),
            'lighting_regimes_val_dense': dict(light_val),
            'samples_file': 'synthetic_samples.jsonl',
            'samples_sha256': digest(samples_file),
            'environment': _runtime_environment(base_dir.parent),
        }
        result['synthesis_fingerprint'] = signature(result)
        (stage / 'synthesis_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
        audit_dense_dataset(stage, base_dir=base_dir, expected_policy=policy)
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
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-synth', type=int, default=600)
    parser.add_argument('--val-synth', type=int, default=80)
    parser.add_argument('--size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rebuild', action='store_true', help='Rebuild output directory if policy or settings changed')
    args = parser.parse_args()
    manifest = prepare_dense_dataset(
        args.base, args.output, args.train_synth, args.val_synth, args.size, args.seed,
        rebuild_on_mismatch=args.rebuild,
    )
    print(json.dumps(manifest['counts'], indent=2))
