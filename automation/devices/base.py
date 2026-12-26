"""Unified DeviceInterface shared by Simulation, Inspection, and Automatic Sorting modes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class DeviceStatus:
    name: str
    protocol: str
    connected: bool
    healthy: bool = True
    encoder_cm: float = 0.0
    belt_speed_cms: float = 0.0
    optical_sensor: bool = False
    estop_active: bool = False
    heartbeat_age_ms: float = 0.0
    message: str = 'Disconnected'


class DeviceInterface(ABC):
    """Hardware-agnostic interface so switching Simulation -> ESP32 replaces only this layer."""

    @abstractmethod
    def connect(self) -> bool: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def is_connected(self) -> bool: ...

    @abstractmethod
    def read_status(self) -> DeviceStatus: ...

    @abstractmethod
    def actuate(
        self,
        tray: str,
        track_id: int | None = None,
        delay_ms: float = 0.0,
        target_encoder_cm: float = 0.0,
        sync_mode: str = 'encoder',
    ) -> bool: ...

    @abstractmethod
    def set_estop(self, active: bool) -> None: ...

    @abstractmethod
    def ping(self) -> tuple[bool, str]: ...

    def read_metadata(self) -> dict[str, Any]:
        st = self.read_status()
        return {
            'name': st.name,
            'protocol': st.protocol,
            'connected': st.connected,
            'message': st.message,
        }
