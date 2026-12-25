"""Optional real hardware controllers (PySerial & MQTT for ESP32).

Gracefully degrade with informative Vietnamese status messages when optional
libraries (`pyserial`, `paho-mqtt`) or hardware devices are unavailable.
"""
from __future__ import annotations

import json
from typing import Any

from automation.devices.base import DeviceInterface, DeviceStatus
from automation.protocols.messages import build_actuate_cmd, build_estop_cmd, encode_json_line


class SerialESP32Controller(DeviceInterface):
    def __init__(self, port: str = '/dev/ttyUSB0', baudrate: int = 115200, timeout_sec: float = 0.5) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_sec = float(timeout_sec)
        self._serial: Any = None
        self._last_msg = 'Chưa kết nối Serial'
        self._encoder_cm = 0.0
        self._speed_cms = 0.0
        self._sensor = False
        self._estop = False

    def connect(self) -> bool:
        try:
            import serial  # type: ignore
        except ImportError:
            self._last_msg = 'Thiếu thư viện pyserial (pip install pyserial)'
            return False
        try:
            self._serial = serial.Serial(self.port, self.baudrate, timeout=self.timeout_sec)
            self._last_msg = f'Đã kết nối {self.port} @ {self.baudrate}'
            return True
        except Exception as exc:
            self._serial = None
            self._last_msg = f'Lỗi mở cổng {self.port}: {exc}'
            return False

    def disconnect(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
        self._last_msg = 'Đã ngắt kết nối Serial'

    def is_connected(self) -> bool:
        return self._serial is not None and bool(getattr(self._serial, 'is_open', False))

    def read_status(self) -> DeviceStatus:
        if self.is_connected():
            try:
                while getattr(self._serial, 'in_waiting', 0) > 0:
                    line = self._serial.readline().decode('utf-8', errors='ignore').strip()
                    if line.startswith('{'):
                        data = json.loads(line)
                        self._encoder_cm = float(data.get('encoder_cm', self._encoder_cm))
                        self._speed_cms = float(data.get('belt_speed_cms', self._speed_cms))
                        self._sensor = bool(data.get('sensor', self._sensor))
                        self._estop = bool(data.get('estop', self._estop))
            except Exception as exc:
                self._last_msg = f'Lỗi đọc Serial: {exc}'
        return DeviceStatus(
            name=f'ESP32 Serial ({self.port})',
            protocol='PySerial / UART',
            connected=self.is_connected(),
            healthy=self.is_connected() and not self._estop,
            encoder_cm=self._encoder_cm,
            belt_speed_cms=self._speed_cms,
            optical_sensor=self._sensor,
            estop_active=self._estop,
            message=self._last_msg,
        )

    def actuate(
        self,
        tray: str,
        track_id: int | None = None,
        delay_ms: float = 0.0,
        target_encoder_cm: float = 0.0,
        sync_mode: str = 'encoder',
    ) -> bool:
        if not self.is_connected():
            return False
        try:
            payload = build_actuate_cmd(track_id or -1, tray, delay_ms, target_encoder_cm, sync_mode)
            self._serial.write(encode_json_line(payload))
            return True
        except Exception as exc:
            self._last_msg = f'Lỗi gửi lệnh Serial: {exc}'
            return False

    def set_estop(self, active: bool) -> None:
        self._estop = bool(active)
        if self.is_connected():
            try:
                self._serial.write(encode_json_line(build_estop_cmd(active)))
            except Exception:
                pass

    def ping(self) -> tuple[bool, str]:
        if not self.is_connected():
            return False, self._last_msg
        try:
            self._serial.write(encode_json_line({'type': 'ping'}))
            return True, f'Đã gửi PING tới {self.port}'
        except Exception as exc:
            return False, str(exc)


class MqttESP32Controller(DeviceInterface):
    def __init__(
        self,
        host: str = 'localhost',
        port: int = 1883,
        topic_cmd: str = 'lotus/sorter/cmd',
        topic_telemetry: str = 'lotus/sorter/telemetry',
        client_id: str = 'lotus-ai-studio',
    ) -> None:
        self.host = host
        self.port = int(port)
        self.topic_cmd = topic_cmd
        self.topic_telemetry = topic_telemetry
        self.client_id = client_id
        self._client: Any = None
        self._connected = False
        self._last_msg = 'Chưa kết nối MQTT'
        self._encoder_cm = 0.0
        self._speed_cms = 0.0
        self._sensor = False
        self._estop = False

    def connect(self) -> bool:
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except ImportError:
            self._last_msg = 'Thiếu thư viện paho-mqtt (pip install paho-mqtt)'
            return False
        try:
            client = mqtt.Client(client_id=self.client_id)

            def _on_msg(_cli: Any, _ud: Any, msg: Any) -> None:
                try:
                    data = json.loads(msg.payload.decode('utf-8'))
                    self._encoder_cm = float(data.get('encoder_cm', self._encoder_cm))
                    self._speed_cms = float(data.get('belt_speed_cms', self._speed_cms))
                    self._sensor = bool(data.get('sensor', self._sensor))
                    self._estop = bool(data.get('estop', self._estop))
                except Exception:
                    pass

            client.on_message = _on_msg
            client.connect(self.host, self.port, keepalive=30)
            client.subscribe(self.topic_telemetry)
            client.loop_start()
            self._client = client
            self._connected = True
            self._last_msg = f'Đã kết nối MQTT {self.host}:{self.port}'
            return True
        except Exception as exc:
            self._connected = False
            self._last_msg = f'Lỗi kết nối MQTT: {exc}'
            return False

    def disconnect(self) -> None:
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass
            self._client = None
        self._connected = False
        self._last_msg = 'Đã ngắt kết nối MQTT'

    def is_connected(self) -> bool:
        return self._connected

    def read_status(self) -> DeviceStatus:
        return DeviceStatus(
            name=f'ESP32 MQTT ({self.host}:{self.port})',
            protocol='MQTT',
            connected=self._connected,
            healthy=self._connected and not self._estop,
            encoder_cm=self._encoder_cm,
            belt_speed_cms=self._speed_cms,
            optical_sensor=self._sensor,
            estop_active=self._estop,
            message=self._last_msg,
        )

    def actuate(
        self,
        tray: str,
        track_id: int | None = None,
        delay_ms: float = 0.0,
        target_encoder_cm: float = 0.0,
        sync_mode: str = 'encoder',
    ) -> bool:
        if not self._connected or self._client is None:
            return False
        payload = build_actuate_cmd(track_id or -1, tray, delay_ms, target_encoder_cm, sync_mode)
        self._client.publish(self.topic_cmd, json.dumps(payload))
        return True

    def set_estop(self, active: bool) -> None:
        self._estop = bool(active)
        if self._connected and self._client is not None:
            self._client.publish(self.topic_cmd, json.dumps(build_estop_cmd(active)))

    def ping(self) -> tuple[bool, str]:
        if not self._connected:
            return False, self._last_msg
        self._client.publish(self.topic_cmd, json.dumps({'type': 'ping'}))
        return True, f'Đã publish PING lên {self.topic_cmd}'
