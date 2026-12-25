"""Standard JSON message payloads for ESP32 MQTT and Serial communication."""
from __future__ import annotations

import json
import time
from typing import Any


def build_actuate_cmd(
    track_id: int,
    tray: str,
    delay_ms: float,
    target_encoder_cm: float,
    sync_mode: str = 'encoder',
) -> dict[str, Any]:
    return {
        'type': 'actuate',
        'ts': round(time.time(), 3),
        'track_id': int(track_id),
        'tray': tray,
        'sync_mode': sync_mode,
        'delay_ms': round(float(delay_ms), 1),
        'target_encoder_cm': round(float(target_encoder_cm), 2),
    }


def build_estop_cmd(active: bool) -> dict[str, Any]:
    return {
        'type': 'estop',
        'active': bool(active),
        'ts': round(time.time(), 3),
    }


def encode_json_line(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + '\n').encode('utf-8')
