"""Calibration profile dataclass for pixel-to-physical and timing sync."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CalibrationProfile:
    name: str = 'Default Profile'
    roi_norm: list[float] = field(default_factory=lambda: [0.05, 0.08, 0.95, 0.92])
    use_roi_filter: bool = False
    counting_line_norm: list[list[float]] = field(default_factory=lambda: [[0.10, 0.55], [0.90, 0.55]])
    px_per_cm: float = 18.0
    camera_to_pusher_cm: float = 40.0
    belt_speed_cms: float = 25.0
    encoder_pulses_per_cm: float = 12.0
    processing_latency_ms: float = 50.0
    sync_mode: str = 'encoder'  # 'encoder' | 'time_delay'

    def point_in_roi(self, cx: float, cy: float, width: int, height: int) -> bool:
        rx1, ry1, rx2, ry2 = self.roi_pixels(width, height)
        return (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)

    def travel_time_sec(self) -> float:
        return self.camera_to_pusher_cm / max(self.belt_speed_cms, 0.1)

    def trigger_delay_ms(self) -> float:
        raw_ms = self.travel_time_sec() * 1000.0 - self.processing_latency_ms
        return max(0.0, raw_ms)

    def counting_line_pixels(self, width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
        p1, p2 = self.counting_line_norm
        return (
            (int(round(p1[0] * width)), int(round(p1[1] * height))),
            (int(round(p2[0] * width)), int(round(p2[1] * height))),
        )

    def roi_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.roi_norm
        return (
            int(round(x1 * width)),
            int(round(y1 * height)),
            int(round(x2 * width)),
            int(round(y2 * height)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'CalibrationProfile':
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> 'CalibrationProfile':
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
