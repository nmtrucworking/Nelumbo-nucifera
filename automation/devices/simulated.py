"""Simulated device controller backed by ConveyorSimulator."""
from __future__ import annotations

from automation.devices.base import DeviceInterface, DeviceStatus
from simulation.conveyor.engine import ConveyorSimulator


class SimulatedDeviceController(DeviceInterface):
    def __init__(self, simulator: ConveyorSimulator) -> None:
        self.simulator = simulator
        self._connected = True

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False
        self.simulator.running = False

    def is_connected(self) -> bool:
        return self._connected

    def read_status(self) -> DeviceStatus:
        snap = self.simulator.snapshot()
        return DeviceStatus(
            name='ESP32 Virtual Simulator',
            protocol='Simulation',
            connected=self._connected,
            healthy=not snap['estop_active'],
            encoder_cm=snap['encoder_cm'],
            belt_speed_cms=snap['belt_speed_cms'],
            optical_sensor=snap['optical_sensor_triggered'],
            estop_active=snap['estop_active'],
            message='Đang chạy mô phỏng' if snap['running'] else ('E-STOP đang khóa' if snap['estop_active'] else 'Sẵn sàng (ảo)'),
        )

    def actuate(
        self,
        tray: str,
        track_id: int | None = None,
        delay_ms: float = 0.0,
        target_encoder_cm: float = 0.0,
        sync_mode: str = 'encoder',
    ) -> bool:
        if not self._connected:
            return False
        return self.simulator.fire_diverter(tray, track_id=track_id)

    def set_estop(self, active: bool) -> None:
        self.simulator.estop_active = bool(active)
        if active:
            self.simulator.running = False

    def ping(self) -> tuple[bool, str]:
        return (self._connected, 'Simulator OK (<1 ms)' if self._connected else 'Simulator disconnected')
