"""Preprocessing & frame stabilization adapter for Lotus AI Studio."""
from __future__ import annotations

from scripts.lotus_video import (
    apply_von_kries_gains,
    estimate_paper_wb_gains,
    map_box_to_original,
    preprocess_frame_bgr,
)
from vision.preprocessing.frame_stabilizer import (
    FrameQualityMetrics,
    FrameStabilizer,
    StabilizationConfig,
    analyze_frame_quality,
    denoise_luminance_only,
)

__all__ = [
    'FrameQualityMetrics',
    'FrameStabilizer',
    'StabilizationConfig',
    'analyze_frame_quality',
    'apply_von_kries_gains',
    'denoise_luminance_only',
    'estimate_paper_wb_gains',
    'map_box_to_original',
    'preprocess_frame_bgr',
]
