"""Software safety supervisor & E-STOP latch.

IMPORTANT: Real industrial machines MUST include an independent hardware E-STOP
circuit that cuts actuator power without relying on this software module or AI loop.
"""
from __future__ import annotations

import threading
import time


class SafetyController:
    def __init__(self, heartbeat_timeout_ms: float = 2000.0) -> None:
        self._lock = threading.RLock()
        self.estop_active = False
        self.estop_reason = ''
        self.heartbeat_timeout_ms = float(heartbeat_timeout_ms)
        self._last_heartbeat = time.monotonic()

    def trigger_estop(self, reason: str = 'Người vận hành kích hoạt dừng khẩn cấp') -> None:
        with self._lock:
            self.estop_active = True
            self.estop_reason = reason

    def reset_estop(self) -> None:
        with self._lock:
            self.estop_active = False
            self.estop_reason = ''
            self._last_heartbeat = time.monotonic()

    def beat(self) -> None:
        with self._lock:
            self._last_heartbeat = time.monotonic()

    def is_heartbeat_ok(self) -> bool:
        with self._lock:
            return (time.monotonic() - self._last_heartbeat) * 1000.0 <= self.heartbeat_timeout_ms
