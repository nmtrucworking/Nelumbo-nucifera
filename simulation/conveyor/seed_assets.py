"""Real photographic lotus seed cutout library loader for realistic conveyor simulation."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent.parent / 'assets' / 'seeds'


class SeedSpriteLibrary:
    """Caches real RGBA/BGRA lotus seed cutouts extracted from the project dataset."""

    def __init__(self, assets_dir: Path = ASSETS_DIR) -> None:
        self.assets_dir = Path(assets_dir)
        self._sprites: Dict[str, List[np.ndarray]] = {}
        self._rotated_cache: Dict[tuple[str, int, int, int], np.ndarray] = {}
        self.load()

    def load(self) -> None:
        self._sprites.clear()
        self._rotated_cache.clear()
        for cls_name in ('immature', 'mature', 'overripe'):
            folder = self.assets_dir / cls_name
            items: List[np.ndarray] = []
            if folder.is_dir():
                for p in sorted(folder.glob('*.png')):
                    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                    if img is not None and img.ndim == 3 and img.shape[2] == 4:
                        items.append(img)
            self._sprites[cls_name] = items

    def count(self, cls_name: str | None = None) -> int:
        if cls_name is None:
            return sum(len(v) for v in self._sprites.values())
        return len(self._sprites.get(cls_name, []))

    def has_real_assets(self) -> bool:
        return all(len(self._sprites.get(c, [])) > 0 for c in ('immature', 'mature', 'overripe'))

    def get_sprite(self, cls_name: str, variant_idx: int, target_size: int = 58, angle_deg: float = 0.0) -> np.ndarray | None:
        items = self._sprites.get(cls_name)
        if not items:
            return None
        v_idx = variant_idx % len(items)
        q_angle = int(round(angle_deg / 15.0) * 15) % 360
        key = (cls_name, v_idx, int(target_size), q_angle)
        cached = self._rotated_cache.get(key)
        if cached is not None:
            return cached

        src = items[v_idx]
        h, w = src.shape[:2]
        scale = float(target_size) / max(h, w, 1)
        nw = max(8, int(round(w * scale)))
        nh = max(8, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(src, (nw, nh), interpolation=interp)

        if q_angle != 0:
            side = int(np.ceil(np.hypot(nw, nh))) + 4
            canvas = np.zeros((side, side, 4), dtype=np.uint8)
            oy, ox = (side - nh) // 2, (side - nw) // 2
            canvas[oy:oy + nh, ox:ox + nw] = resized
            mat = cv2.getRotationMatrix2D((side / 2.0, side / 2.0), q_angle, 1.0)
            rotated = cv2.warpAffine(
                canvas,
                mat,
                (side, side),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
            # Tight crop
            ys, xs = np.where(rotated[..., 3] > 8)
            if len(xs) > 0:
                resized = rotated[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            else:
                resized = rotated

        if len(self._rotated_cache) > 600:
            self._rotated_cache.clear()
        self._rotated_cache[key] = resized
        return resized


def alpha_blit_bgra(
    dst_bgr: np.ndarray,
    sprite_bgra: np.ndarray,
    cx: int,
    cy: int,
    add_shadow: bool = True,
) -> tuple[int, int, int, int] | None:
    """Alpha-composite a real BGRA lotus seed sprite centered at (cx, cy) with contact shadow."""
    dh, dw = dst_bgr.shape[:2]
    sh, sw = sprite_bgra.shape[:2]
    x1 = cx - sw // 2
    y1 = cy - sh // 2
    x2 = x1 + sw
    y2 = y1 + sh

    if x2 <= 0 or y2 <= 0 or x1 >= dw or y1 >= dh:
        return None

    # Realistic soft contact drop shadow
    if add_shadow:
        sx1, sy1 = max(0, x1 + 4), max(0, y1 + 5)
        sx2, sy2 = min(dw, x2 + 4), min(dh, y2 + 5)
        if sx2 > sx1 and sy2 > sy1:
            sa = sprite_bgra[sy1 - (y1 + 5):sy2 - (y1 + 5), sx1 - (x1 + 4):sx2 - (x1 + 4), 3].astype(np.float32) / 255.0
            shadow_mask = cv2.GaussianBlur(sa, (7, 7), 2.2) * 0.42
            roi = dst_bgr[sy1:sy2, sx1:sx2].astype(np.float32)
            dst_bgr[sy1:sy2, sx1:sx2] = (roi * (1.0 - shadow_mask[..., None])).astype(np.uint8)

    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = min(dw, x2), min(dh, y2)
    rx1, ry1 = dx1 - x1, dy1 - y1
    rx2, ry2 = rx1 + (dx2 - dx1), ry1 + (dy2 - dy1)

    fg = sprite_bgra[ry1:ry2, rx1:rx2, :3].astype(np.float32)
    alpha = sprite_bgra[ry1:ry2, rx1:rx2, 3:4].astype(np.float32) / 255.0
    bg = dst_bgr[dy1:dy2, dx1:dx2].astype(np.float32)
    dst_bgr[dy1:dy2, dx1:dx2] = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    return (dx1, dy1, dx2, dy2)
