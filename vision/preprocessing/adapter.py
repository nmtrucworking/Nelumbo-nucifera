"""Thin preprocessing adapter reusing scripts.lotus_video."""
from __future__ import annotations

from scripts.lotus_video import (
    apply_von_kries_gains,
    estimate_paper_wb_gains,
    map_box_to_original,
    preprocess_frame_bgr,
)

__all__ = [
    'apply_von_kries_gains',
    'estimate_paper_wb_gains',
    'map_box_to_original',
    'preprocess_frame_bgr',
]
