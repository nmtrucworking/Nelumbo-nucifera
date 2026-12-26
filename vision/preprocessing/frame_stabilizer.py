"""Color-preserving frame stabilization & quality gating for Lotus AI Studio.

Designed specifically for lotus seed grading (`immature` / `mature` / `overripe`),
where subtle green-vs-yellow chroma cues MUST be preserved:
- Measures frame sharpness (Laplacian variance), brightness, and highlight clipping
  on a fast downscaled luminance view (< 1.5 ms).
- Provides EMA-smoothed and lockable Von Kries white balance (`auto_paper_wb`)
  so color temperature never jitters frame-to-frame.
- Optional luminance-only (CIELAB L-channel) gentle denoising that leaves `a`/`b`
  chroma channels strictly untouched.
- Geometry & border sanity filtering to reject giant background false positives
  (e.g. shadows, walls, hands) and down-weight seeds partially clipped at frame edges.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from scripts.lotus_video import apply_von_kries_gains, estimate_paper_wb_gains


@dataclass
class FrameQualityMetrics:
    sharpness: float
    brightness: float
    overexposed_pct: float
    quality_weight: float
    is_blurry: bool
    is_low_light: bool
    is_overexposed: bool
    status_code: str      # 'good' | 'blur' | 'dark' | 'bright'
    status_label: str     # Vietnamese label for operator HUD
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    wb_locked: bool = False


@dataclass
class StabilizationConfig:
    enabled: bool = True
    wb_ema_alpha: float = 0.08
    wb_locked: bool = False
    denoise_luma: bool = False
    skip_blurry_frames: bool = True
    min_sharpness: float = 35.0
    min_brightness: float = 32.0
    max_overexposed_pct: float = 0.18
    filter_geometry: bool = True
    min_box_px: int = 14
    max_box_area_ratio: float = 0.35
    max_aspect_ratio: float = 3.5
    downweight_border_px: int = 16
    switch_hysteresis: float = 0.12
    box_ema_alpha: float = 0.65

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> 'StabilizationConfig':
        if not data:
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def analyze_frame_quality(
    frame_bgr: np.ndarray,
    roi_pixels: tuple[int, int, int, int] | None = None,
    min_sharpness: float = 35.0,
    min_brightness: float = 32.0,
    max_overexposed_pct: float = 0.18,
) -> FrameQualityMetrics:
    """Fast frame sharpness & exposure assessment on a downscaled grayscale crop."""
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr
    if roi_pixels is not None:
        rx1, ry1, rx2, ry2 = roi_pixels
        rx1, ry1 = max(0, min(w - 1, rx1)), max(0, min(h - 1, ry1))
        rx2, ry2 = max(rx1 + 1, min(w, rx2)), max(ry1 + 1, min(h, ry2))
        if (rx2 - rx1) >= 32 and (ry2 - ry1) >= 32:
            crop = frame_bgr[ry1:ry2, rx1:rx2]

    ch, cw = crop.shape[:2]
    target_w = 320
    if cw > target_w:
        scale = target_w / float(cw)
        small = cv2.resize(crop, (target_w, max(16, int(round(ch * scale)))), interpolation=cv2.INTER_AREA)
    else:
        small = crop

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    overexposed_pct = float((gray >= 250).mean())

    is_blurry = sharpness < float(min_sharpness)
    is_low_light = brightness < float(min_brightness)
    is_overexposed = overexposed_pct > float(max_overexposed_pct)

    # Continuous quality weight in [0.25, 1.0] for temporal vote weighting
    sharp_norm = min(1.0, max(0.0, sharpness / max(float(min_sharpness) * 3.0, 1.0)))
    weight = 0.30 + 0.70 * sharp_norm
    if is_low_light or is_overexposed:
        weight *= 0.65
    if is_blurry:
        weight *= 0.35
    weight = round(max(0.10, min(1.0, weight)), 3)

    if is_blurry:
        code, label = 'blur', f'Mờ ({sharpness:.0f})'
    elif is_low_light:
        code, label = 'dark', f'Thiếu sáng ({brightness:.0f})'
    elif is_overexposed:
        code, label = 'bright', f'Chói sáng ({overexposed_pct * 100:.0f}%)'
    else:
        code, label = 'good', f'Tốt ({sharpness:.0f})'

    return FrameQualityMetrics(
        sharpness=round(sharpness, 1),
        brightness=round(brightness, 1),
        overexposed_pct=round(overexposed_pct, 4),
        quality_weight=weight,
        is_blurry=is_blurry,
        is_low_light=is_low_light,
        is_overexposed=is_overexposed,
        status_code=code,
        status_label=label,
    )


def denoise_luminance_only(frame_bgr: np.ndarray) -> np.ndarray:
    """Gentle bilateral smoothing on CIELAB L-channel only; preserves a/b seed chroma 100%."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_smooth = cv2.bilateralFilter(l_ch, d=5, sigmaColor=22, sigmaSpace=22)
    merged = cv2.merge((l_smooth, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


class FrameStabilizer:
    """Stateful per-stream stabilizer combining EMA/locked WB, quality gating, and box filtering."""

    def __init__(self, config: StabilizationConfig | None = None) -> None:
        self.cfg = config or StabilizationConfig()
        self._ema_wb_gains: np.ndarray | None = None
        self._locked_wb_gains: np.ndarray | None = None
        self._prev_small_gray: np.ndarray | None = None
        self._sharpness_ema: float | None = None
        self._consecutive_blur_skips: int = 0
        self.skipped_blur_frames: int = 0
        self.rejected_geometry_boxes: int = 0

    def reset(self) -> None:
        self._ema_wb_gains = None
        if not self.cfg.wb_locked:
            self._locked_wb_gains = None
        self._prev_small_gray = None
        self._sharpness_ema = None
        self._consecutive_blur_skips = 0
        self.skipped_blur_frames = 0
        self.rejected_geometry_boxes = 0

    def update_config(self, cfg: StabilizationConfig) -> None:
        was_locked = self.cfg.wb_locked
        self.cfg = cfg
        if not cfg.wb_locked and was_locked:
            self._locked_wb_gains = None

    def lock_white_balance(self, frame_bgr: np.ndarray | None = None) -> tuple[float, float, float]:
        """Freeze current (or freshly estimated) Von Kries BGR white-balance gains."""
        if frame_bgr is not None:
            gains = estimate_paper_wb_gains(frame_bgr)
        elif self._ema_wb_gains is not None:
            gains = self._ema_wb_gains.copy()
        else:
            gains = np.ones(3, dtype=np.float32)
        self._locked_wb_gains = gains.astype(np.float32)
        self._ema_wb_gains = gains.astype(np.float32)
        self.cfg.wb_locked = True
        return (round(float(gains[0]), 3), round(float(gains[1]), 3), round(float(gains[2]), 3))

    def unlock_white_balance(self) -> None:
        self.cfg.wb_locked = False
        self._locked_wb_gains = None

    @property
    def current_wb_gains(self) -> np.ndarray:
        if self.cfg.wb_locked and self._locked_wb_gains is not None:
            return self._locked_wb_gains
        if self._ema_wb_gains is not None:
            return self._ema_wb_gains
        return np.ones(3, dtype=np.float32)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        color_balance: str = 'none',
        roi_pixels: tuple[int, int, int, int] | None = None,
    ) -> tuple[np.ndarray, FrameQualityMetrics, np.ndarray | None]:
        """Evaluate frame quality, update smoothed/locked WB gains, and optionally denoise luma.

        Returns:
            (stabilized_bgr, quality_metrics, wb_gains_bgr_or_None)
        """
        metrics = analyze_frame_quality(
            frame_bgr,
            roi_pixels=roi_pixels,
            min_sharpness=self.cfg.min_sharpness,
            min_brightness=self.cfg.min_brightness,
            max_overexposed_pct=self.cfg.max_overexposed_pct,
        )

        # Compute fast frame-to-frame motion delta so an empty smooth white conveyor
        # (naturally low texture, zero camera shake) is never misidentified as motion blur.
        small_gray = cv2.cvtColor(
            cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        motion_score = 0.0
        if self._prev_small_gray is not None and self._prev_small_gray.shape == small_gray.shape:
            motion_score = float(cv2.absdiff(small_gray, self._prev_small_gray).mean())
        self._prev_small_gray = small_gray

        if not metrics.is_blurry:
            if self._sharpness_ema is None:
                self._sharpness_ema = metrics.sharpness
            elif metrics.sharpness > self._sharpness_ema:
                self._sharpness_ema = 0.65 * self._sharpness_ema + 0.35 * metrics.sharpness
            else:
                self._sharpness_ema = 0.90 * self._sharpness_ema + 0.10 * metrics.sharpness

        # Only flag active blur-skip when sharpness is low AND either motion shake or
        # a sudden defocus drop occurred; cap consecutive skips so entering seeds are never starved.
        sudden_drop = (self._sharpness_ema is not None) and (self._sharpness_ema > self.cfg.min_sharpness * 1.4) and (
            metrics.sharpness < 0.55 * self._sharpness_ema
        )
        active_blur = metrics.is_blurry and (motion_score > 5.0 or sudden_drop)
        if not active_blur:
            self._consecutive_blur_skips = 0
        metrics.is_blurry = bool(active_blur and self._consecutive_blur_skips < 3)

        gains_to_apply: np.ndarray | None = None
        if self.cfg.wb_locked and self._locked_wb_gains is not None:
            gains_to_apply = self._locked_wb_gains
        elif color_balance == 'auto_paper_wb':
            raw_gains = estimate_paper_wb_gains(frame_bgr)
            if self._ema_wb_gains is None:
                self._ema_wb_gains = raw_gains.copy()
            else:
                alpha = max(0.01, min(1.0, float(self.cfg.wb_ema_alpha)))
                self._ema_wb_gains = ((1.0 - alpha) * self._ema_wb_gains + alpha * raw_gains).astype(np.float32)
            gains_to_apply = self._ema_wb_gains

        work = frame_bgr
        if self.cfg.enabled:
            if gains_to_apply is not None:
                work = apply_von_kries_gains(work, gains_to_apply)
            if self.cfg.denoise_luma:
                work = denoise_luminance_only(work)

        g = gains_to_apply if gains_to_apply is not None else np.ones(3, dtype=np.float32)
        metrics.wb_gains = (round(float(g[0]), 3), round(float(g[1]), 3), round(float(g[2]), 3))
        metrics.wb_locked = bool(self.cfg.wb_locked and self._locked_wb_gains is not None)
        return work, metrics, gains_to_apply

    def note_blur_skip(self) -> None:
        self._consecutive_blur_skips += 1
        self.skipped_blur_frames += 1

    def filter_and_weight_detections(
        self,
        detections: list[dict[str, Any]],
        frame_w: int,
        frame_h: int,
        quality: FrameQualityMetrics,
        frame_bgr: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Filter geometrically impossible false positives and attach per-seed quality weights."""
        if not self.cfg.enabled:
            for d in detections:
                d['vote_weight'] = 1.0
            return detections

        frame_area = max(1.0, float(frame_w * frame_h))
        min_px = max(4, int(self.cfg.min_box_px))
        max_area_ratio = max(0.02, min(1.0, float(self.cfg.max_box_area_ratio)))
        max_ar = max(1.2, float(self.cfg.max_aspect_ratio))
        border_px = max(0, int(self.cfg.downweight_border_px))

        kept: list[dict[str, Any]] = []
        for det in detections:
            x1, y1, x2, y2 = (float(v) for v in det['xyxy'])
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)

            if self.cfg.filter_geometry:
                if bw < min_px or bh < min_px:
                    self.rejected_geometry_boxes += 1
                    continue
                area_ratio = (bw * bh) / frame_area
                if area_ratio > max_area_ratio:
                    self.rejected_geometry_boxes += 1
                    continue
                ar = max(bw / max(bh, 1e-3), bh / max(bw, 1e-3))
                if ar > max_ar:
                    self.rejected_geometry_boxes += 1
                    continue

            # Down-weight partially visible seeds clipped against the frame edge
            border_weight = 1.0
            if border_px > 0:
                near_edge = (
                    x1 <= border_px
                    or y1 <= border_px
                    or x2 >= (frame_w - border_px)
                    or y2 >= (frame_h - border_px)
                )
                if near_edge:
                    border_weight = 0.45

            # Optional fast per-box glare / local focus weight
            local_weight = 1.0
            if frame_bgr is not None:
                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(frame_w, int(x2)), min(frame_h, int(y2))
                if (ix2 - ix1) >= 16 and (iy2 - iy1) >= 16:
                    crop_g = cv2.cvtColor(frame_bgr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2GRAY)
                    glare_frac = float((crop_g >= 250).mean())
                    if glare_frac > 0.22:
                        local_weight *= 0.55

            det_copy = dict(det)
            det_copy['vote_weight'] = round(float(quality.quality_weight) * border_weight * local_weight, 3)
            kept.append(det_copy)
        return kept
