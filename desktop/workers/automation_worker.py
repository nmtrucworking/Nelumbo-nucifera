"""Dedicated background QThread for conveyor physics, encoder sync & actuation queue."""
from __future__ import annotations

import threading
import time
from typing import Any

from PySide6.QtCore import QThread, Signal

from automation.devices.base import DeviceInterface
from automation.scheduler.actuation import ActuationScheduler
from simulation.conveyor.engine import ConveyorSimulator


class AutomationWorker(QThread):
    telemetry_updated = Signal(dict)        # combined sim + device + scheduler state
    actuation_fired = Signal(dict)          # {track_id, tray, sync_mode, delay_ms, target_encoder_cm, ok}
    log_event = Signal(str, str, str)

    def __init__(
        self,
        simulator: ConveyorSimulator,
        scheduler: ActuationScheduler,
        device_getter,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.simulator = simulator
        self.scheduler = scheduler
        self._device_getter = device_getter
        self._stop_event = threading.Event()
        self.sorting_enabled = False
        self._total_uptime_sec = 0.0
        self._connected_uptime_sec = 0.0

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        self._stop_event.clear()
        last = time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = max(0.0, min(0.1, now - last))
            last = now

            self.simulator.step(dt)
            device: DeviceInterface = self._device_getter()
            status = device.read_status()
            self._total_uptime_sec += dt
            if status.connected and status.healthy:
                self._connected_uptime_sec += dt
            uptime_pct = (
                100.0 * self._connected_uptime_sec / self._total_uptime_sec
                if self._total_uptime_sec > 0
                else 100.0
            )
            encoder_cm = status.encoder_cm if status.connected else self.simulator.encoder_cm

            if self.sorting_enabled and status.connected and status.healthy and not status.estop_active:
                due_items = self.scheduler.pop_due(encoder_cm, now=now)
                for item in due_items:
                    ok = device.actuate(
                        tray=item.tray,
                        track_id=item.track_id,
                        delay_ms=item.delay_ms,
                        target_encoder_cm=item.target_encoder_cm,
                        sync_mode=item.sync_mode,
                    )
                    self.actuation_fired.emit({
                        'track_id': item.track_id,
                        'tray': item.tray,
                        'sync_mode': item.sync_mode,
                        'delay_ms': item.delay_ms,
                        'target_encoder_cm': item.target_encoder_cm,
                        'ok': ok,
                    })

            snap = self.simulator.snapshot()
            snap['device'] = {
                'name': status.name,
                'protocol': status.protocol,
                'connected': status.connected,
                'healthy': status.healthy,
                'heartbeat_age_ms': status.heartbeat_age_ms,
                'uptime_pct': round(uptime_pct, 1),
                'message': status.message,
                'estop_active': status.estop_active,
            }
            snap['pending_actuations'] = self.scheduler.pending_count()
            snap['scheduler_scheduled'] = self.scheduler.total_scheduled
            snap['scheduler_fired'] = self.scheduler.total_fired
            snap['scheduler_expired'] = self.scheduler.total_expired
            self.telemetry_updated.emit(snap)
            time.sleep(0.04)  # 25 Hz smooth conveyor animation & responsive encoder trigger
