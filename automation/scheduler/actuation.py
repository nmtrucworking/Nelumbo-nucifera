"""Actuation scheduler synchronizing AI detections with downstream diverter/pusher.

Supports both:
- `encoder` mode: triggers when conveyor encoder position reaches target_encoder_cm
- `time_delay` mode: triggers after t_delay = d / v - t_latency
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class ScheduledActuation:
    track_id: int
    tray: str
    sync_mode: str
    scheduled_at: float
    trigger_time: float
    delay_ms: float
    target_encoder_cm: float
    fired: bool = False


class ActuationScheduler:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._queue: list[ScheduledActuation] = []
        self.total_scheduled = 0
        self.total_fired = 0
        self.total_expired = 0

    def schedule(
        self,
        track_id: int,
        tray: str,
        distance_cm: float,
        belt_speed_cms: float,
        latency_ms: float,
        current_encoder_cm: float,
        sync_mode: str = 'encoder',
    ) -> ScheduledActuation:
        travel_sec = float(distance_cm) / max(float(belt_speed_cms), 0.1)
        delay_ms = max(0.0, travel_sec * 1000.0 - float(latency_ms))
        now = time.monotonic()
        item = ScheduledActuation(
            track_id=int(track_id),
            tray=tray,
            sync_mode=sync_mode,
            scheduled_at=now,
            trigger_time=now + delay_ms / 1000.0,
            delay_ms=delay_ms,
            target_encoder_cm=float(current_encoder_cm) + float(distance_cm),
        )
        with self._lock:
            self._queue.append(item)
            self.total_scheduled += 1
        return item

    def pop_due(
        self,
        current_encoder_cm: float,
        now: float | None = None,
        max_overdue_sec: float = 1.2,
        max_overshoot_cm: float = 12.0,
    ) -> list[ScheduledActuation]:
        """Return items ready to fire; expire stale/overshot items instead of firing on the wrong seed."""
        now = time.monotonic() if now is None else now
        due: list[ScheduledActuation] = []
        keep: list[ScheduledActuation] = []
        with self._lock:
            for item in self._queue:
                if item.sync_mode == 'encoder':
                    overshoot = current_encoder_cm - item.target_encoder_cm
                    if overshoot > max_overshoot_cm:
                        self.total_expired += 1
                        continue
                    ready = overshoot >= 0.0
                else:
                    overdue = now - item.trigger_time
                    if overdue > max_overdue_sec:
                        self.total_expired += 1
                        continue
                    ready = overdue >= 0.0
                if ready:
                    item.fired = True
                    due.append(item)
                    self.total_fired += 1
                else:
                    keep.append(item)
            self._queue = keep
        return due

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def clear(self) -> int:
        with self._lock:
            dropped = len(self._queue)
            self._queue.clear()
            self.total_expired += dropped
            return dropped

    def reset_stats(self) -> None:
        with self._lock:
            self._queue.clear()
            self.total_scheduled = 0
            self.total_fired = 0
            self.total_expired = 0
