"""Industrial hardware controllers (PySerial & MQTT for ESP32) with heartbeat & disconnect detection.

Gracefully degrade with informative Vietnamese status messages when optional
libraries (`pyserial`, `paho-mqtt`) or hardware devices are unavailable.
"""
from __future__ import annotations

import json
import time
from typing import Any

from automation.devices.base import DeviceInterface, DeviceStatus
from automation.protocols.messages import build_actuate_cmd, build_estop_cmd, encode_json_line


class SerialESP32Controller(DeviceInterface):
    def __init__(
        self,
        port: str = '/dev/cu.usbserial-0001',
        baudrate: int = 115200,
        timeout_sec: float = 0.5,
        heartbeat_timeout_ms: float = 2000.0,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout_sec = float(timeout_sec)
        self.heartbeat_timeout_ms = float(heartbeat_timeout_ms)
        self._serial: Any = None
        self._last_msg = 'Chưa kết nối Serial'
        self._encoder_cm = 0.0
        self._speed_cms = 0.0
        self._sensor = False
        self._estop = False
        self._last_rx_mono: float = 0.0
        self._last_pong_mono: float = 0.0

    def connect(self) -> bool:
        try:
            import serial  # type: ignore
        except ImportError:
            self._last_msg = 'Thiếu thư viện pyserial (pip install pyserial)'
            return False
        try:
            self._serial = serial.Serial(self.port, self.baudrate, timeout=self.timeout_sec)
            self._last_rx_mono = time.monotonic()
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

    def _poll_serial_lines(self) -> None:
        if not self.is_connected():
            return
        try:
            while getattr(self._serial, 'in_waiting', 0) > 0:
                line = self._serial.readline().decode('utf-8', errors='ignore').strip()
                if not line.startswith('{'):
                    continue
                data = json.loads(line)
                now = time.monotonic()
                self._last_rx_mono = now
                if data.get('type') == 'pong':
                    self._last_pong_mono = now
                if 'encoder_cm' in data:
                    self._encoder_cm = float(data.get('encoder_cm', self._encoder_cm))
                if 'belt_speed_cms' in data:
                    self._speed_cms = float(data.get('belt_speed_cms', self._speed_cms))
                if 'sensor' in data:
                    self._sensor = bool(data.get('sensor', self._sensor))
                if 'estop' in data:
                    self._estop = bool(data.get('estop', self._estop))
        except OSError as exc:
            self._last_msg = f'Mất kết nối cổng {self.port}: {exc}'
            self.disconnect()
        except Exception as exc:
            self._last_msg = f'Lỗi đọc Serial: {exc}'

    def read_status(self) -> DeviceStatus:
        self._poll_serial_lines()
        connected = self.is_connected()
        age_ms = (time.monotonic() - self._last_rx_mono) * 1000.0 if (connected and self._last_rx_mono > 0) else 0.0
        hb_ok = connected and (age_ms <= self.heartbeat_timeout_ms)
        msg = self._last_msg
        if connected and not hb_ok:
            msg = f'Cảnh báo: quá thời gian heartbeat ({age_ms:.0f} ms > {self.heartbeat_timeout_ms:.0f} ms)'
        return DeviceStatus(
            name=f'ESP32 Serial ({self.port})',
            protocol='PySerial / UART',
            connected=connected,
            healthy=hb_ok and not self._estop,
            encoder_cm=self._encoder_cm,
            belt_speed_cms=self._speed_cms,
            optical_sensor=self._sensor,
            estop_active=self._estop,
            heartbeat_age_ms=round(age_ms, 1),
            message=msg,
        )

    def actuate(
        self,
        tray: str,
        track_id: int | None = None,
        delay_ms: float = 0.0,
        target_encoder_cm: float = 0.0,
        sync_mode: str = 'encoder',
    ) -> bool:
        if not self.is_connected() or self._estop:
            return False
        try:
            payload = build_actuate_cmd(track_id or -1, tray, delay_ms, target_encoder_cm, sync_mode)
            self._serial.write(encode_json_line(payload))
            return True
        except Exception as exc:
            self._last_msg = f'Lỗi gửi lệnh Serial: {exc}'
            self.disconnect()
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
            t0 = time.monotonic()
            prev_pong = self._last_pong_mono
            self._serial.write(encode_json_line({'type': 'ping', 'ts': round(time.time(), 3)}))
            deadline = t0 + min(0.6, self.timeout_sec)
            while time.monotonic() < deadline:
                self._poll_serial_lines()
                if self._last_pong_mono > prev_pong:
                    rtt = (self._last_pong_mono - t0) * 1000.0
                    return True, f'ESP32 phản hồi PONG ({rtt:.0f} ms) tại {self.port}'
                time.sleep(0.02)
            return True, f'Đã gửi PING tới {self.port} (chưa thấy PONG — kiểm tra firmware)'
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
        heartbeat_timeout_ms: float = 2000.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.topic_cmd = topic_cmd
        self.topic_telemetry = topic_telemetry
        self.client_id = client_id
        self.heartbeat_timeout_ms = float(heartbeat_timeout_ms)
        self._client: Any = None
        self._connected = False
        self._last_msg = 'Chưa kết nối MQTT'
        self._encoder_cm = 0.0
        self._speed_cms = 0.0
        self._sensor = False
        self._estop = False
        self._last_rx_mono: float = 0.0

    def connect(self) -> bool:
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except ImportError:
            self._last_msg = 'Thiếu thư viện paho-mqtt (pip install paho-mqtt)'
            return False
        try:
            cb_ver = getattr(mqtt, 'CallbackAPIVersion', None)
            if cb_ver is not None:
                client = mqtt.Client(cb_ver.VERSION1, client_id=self.client_id)
            else:
                client = mqtt.Client(client_id=self.client_id)

            def _on_msg(_cli: Any, _ud: Any, msg: Any) -> None:
                try:
                    data = json.loads(msg.payload.decode('utf-8'))
                    self._last_rx_mono = time.monotonic()
                    if 'encoder_cm' in data:
                        self._encoder_cm = float(data.get('encoder_cm', self._encoder_cm))
                    if 'belt_speed_cms' in data:
                        self._speed_cms = float(data.get('belt_speed_cms', self._speed_cms))
                    if 'sensor' in data:
                        self._sensor = bool(data.get('sensor', self._sensor))
                    if 'estop' in data:
                        self._estop = bool(data.get('estop', self._estop))
                except Exception:
                    pass

            def _on_disconnect(_cli: Any, _ud: Any, rc: Any = 0) -> None:
                self._connected = False
                self._last_msg = f'Mất kết nối MQTT Broker (rc={rc})'

            client.on_message = _on_msg
            client.on_disconnect = _on_disconnect
            client.connect(self.host, self.port, keepalive=30)
            client.subscribe(self.topic_telemetry)
            client.loop_start()
            self._client = client
            self._connected = True
            self._last_rx_mono = time.monotonic()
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
        age_ms = (time.monotonic() - self._last_rx_mono) * 1000.0 if (self._connected and self._last_rx_mono > 0) else 0.0
        hb_ok = self._connected and (age_ms <= self.heartbeat_timeout_ms)
        msg = self._last_msg
        if self._connected and not hb_ok:
            msg = f'Cảnh báo: quá thời gian heartbeat MQTT ({age_ms:.0f} ms)'
        return DeviceStatus(
            name=f'ESP32 MQTT ({self.host}:{self.port})',
            protocol='MQTT',
            connected=self._connected,
            healthy=hb_ok and not self._estop,
            encoder_cm=self._encoder_cm,
            belt_speed_cms=self._speed_cms,
            optical_sensor=self._sensor,
            estop_active=self._estop,
            heartbeat_age_ms=round(age_ms, 1),
            message=msg,
        )

    def actuate(
        self,
        tray: str,
        track_id: int | None = None,
        delay_ms: float = 0.0,
        target_encoder_cm: float = 0.0,
        sync_mode: str = 'encoder',
    ) -> bool:
        if not self._connected or self._client is None or self._estop:
            return False
        payload = build_actuate_cmd(track_id or -1, tray, delay_ms, target_encoder_cm, sync_mode)
        self._client.publish(self.topic_cmd, json.dumps(payload))
        return True

    def set_estop(self, active: bool) -> None:
        self._estop = bool(active)
        if self._connected and self._client is not None:
            self._client.publish(self.topic_cmd, json.dumps(build_estop_cmd(active)))

    def ping(self) -> tuple[bool, str]:
        if not self._connected or self._client is None:
            return False, self._last_msg
        self._client.publish(self.topic_cmd, json.dumps({'type': 'ping', 'ts': round(time.time(), 3)}))
        return True, f'Đã gửi PING lên {self.topic_cmd}'
