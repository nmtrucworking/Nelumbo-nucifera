"""JSON configuration loader and saver for Lotus AI Studio."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / 'configs' / 'lotus_studio.json'

DEFAULT_SERIAL_PORT = '/dev/cu.usbserial-0001' if sys.platform == 'darwin' else '/dev/ttyUSB0'

DEFAULT_CONFIG: dict[str, Any] = {
    'app_name': 'Lotus AI Studio',
    'version': '1.0.0',
    'default_mode': 'inspection',
    'database_path': 'storage/lotus_studio.db',
    'active_model_path': '',
    'inference': {
        'imgsz': 1280,
        'conf': 0.25,
        'iou': 0.70,
        'max_det': 1000,
        'device': 'auto',
        'preprocess_mode': 'lotus_letterbox',
        'color_balance': 'none',
        'tracker': 'bytetrack.yaml',
        'sample_fps': 10.0,
    },
    'temporal': {
        'count_mode': 'counting_line',
        'vote_strategy': 'confidence_sum',
        'min_track_frames': 3,
        'vote_window': 15,
        'min_vote_share': 0.65,
        'min_track_seconds': 0.2,
        'cross_direction': 'any',
        'route_uncertain_to_recheck': True,
    },
    'stabilization': {
        'enabled': True,
        'wb_ema_alpha': 0.08,
        'wb_locked': False,
        'denoise_luma': False,
        'skip_blurry_frames': True,
        'min_sharpness': 35.0,
        'min_brightness': 32.0,
        'max_overexposed_pct': 0.18,
        'filter_geometry': True,
        'min_box_px': 14,
        'max_box_area_ratio': 0.35,
        'max_aspect_ratio': 3.5,
        'downweight_border_px': 16,
        'switch_hysteresis': 0.12,
        'box_ema_alpha': 0.65,
    },
    'camera': {
        'source_type': 'camera',
        'backend': 'auto',
        'device_id': '',
        'device_name': '',
        'camera_index': 0,
        'stream_url': '',
        'resolution': '1280x720',
        'fps': 30,
        'rotation': 0,
        'mirror': False,
        'warmup_timeout_sec': 8.0,
        'prefer_continuity_camera': True,
        'video_path': 'dataset/mp4/test-01_01.mp4',
        'loop_video': True,
    },
    'calibration': {
        'roi_norm': [0.05, 0.08, 0.95, 0.92],
        'use_roi_filter': False,
        'counting_line_norm': [[0.10, 0.55], [0.90, 0.55]],
        'px_per_cm': 18.0,
        'camera_to_pusher_cm': 40.0,
        'belt_speed_cms': 22.0,
        'encoder_pulses_per_cm': 12.0,
        'processing_latency_ms': 50.0,
        'sync_mode': 'encoder',
    },
    'mqtt': {
        'host': 'localhost',
        'port': 1883,
        'topic_cmd': 'lotus/sorter/cmd',
        'topic_telemetry': 'lotus/sorter/telemetry',
        'client_id': 'lotus-ai-studio',
    },
    'serial': {
        'port': DEFAULT_SERIAL_PORT,
        'baudrate': 115200,
        'timeout_sec': 0.5,
    },
    'modbus': {
        'host': '127.0.0.1',
        'port': 502,
        'unit_id': 1,
    },
    'safety': {
        'heartbeat_timeout_ms': 2000,
        'max_latency_warn_ms': 180.0,
        'auto_pause_on_device_loss': True,
        'max_overripe_warn_pct': 15.0,
        'max_recheck_warn_pct': 10.0,
        'min_lot_sample_for_alarm': 10,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


class ConfigStore:
    """Thread-friendly JSON configuration store."""

    def __init__(self, path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, Any]:
        if not self.path.is_file():
            data = copy.deepcopy(DEFAULT_CONFIG)
            self.save(data)
            return data
        try:
            raw = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict):
                return copy.deepcopy(DEFAULT_CONFIG)
            return _deep_merge(DEFAULT_CONFIG, raw)
        except Exception:
            return copy.deepcopy(DEFAULT_CONFIG)

    def save(self, config: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        tmp.replace(self.path)
