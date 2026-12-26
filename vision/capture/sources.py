"""Unified frame capture sources: macOS Continuity Camera / QtMultimedia, OpenCV, IP stream, and video file."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class CameraDeviceInfo:
    """Metadata describing an available local or Continuity Camera device."""

    index: int
    device_id: str
    name: str
    model_id: str = ''
    is_continuity_phone: bool = False
    is_default: bool = False
    resolutions: list[tuple[int, int]] = field(default_factory=list)

    @property
    def kind_label(self) -> str:
        if self.is_continuity_phone:
            return 'iPhone · Continuity Camera'
        low = f'{self.name} {self.model_id}'.lower()
        if any(k in low for k in ('macbook', 'facetime', 'built-in', 'apple', 'studio display')):
            return 'Tích hợp MacBook'
        return 'Camera USB / Ngoài'

    @property
    def display_label(self) -> str:
        suffix = f' ({self.kind_label})'
        if self.is_continuity_phone:
            return f'📱 {self.name}{suffix}'
        return f'💻 {self.name}{suffix}'


def is_continuity_camera_device(name: str, model_id: str = '') -> bool:
    """Detect whether a macOS camera is an iPhone/iPad Continuity Camera."""
    combined = f'{name} {model_id}'.lower()
    if any(tok in combined for tok in ('iphone', 'ipad', 'continuity', 'desk view')):
        return True
    return False


def parse_resolution(value: str | tuple[int, int] | list[int] | None, default: tuple[int, int] = (1280, 720)) -> tuple[int, int]:
    """Parse a resolution string like '1280x720' or pair into (width, height)."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            w, h = int(value[0]), int(value[1])
            if w > 0 and h > 0:
                return (w, h)
        except (TypeError, ValueError):
            return default
    if isinstance(value, str) and 'x' in value.lower():
        parts = value.lower().replace('×', 'x').split('x', 1)
        try:
            w, h = int(parts[0].strip()), int(parts[1].strip())
            if w > 0 and h > 0:
                return (w, h)
        except ValueError:
            return default
    return default


def apply_frame_transform(
    frame_bgr: np.ndarray,
    rotation_deg: int = 0,
    mirror: bool = False,
) -> np.ndarray:
    """Rotate (0/90/180/270 deg clockwise) and optionally flip a BGR frame horizontally."""
    out = frame_bgr
    rot = int(rotation_deg) % 360
    if rot == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mirror:
        out = cv2.flip(out, 1)
    return out


def _query_macos_camera_profiler(timeout_sec: float = 2.5) -> dict[str, dict[str, str]]:
    """Query macOS system_profiler for camera unique-id -> {name, model_id} mapping."""
    if sys.platform != 'darwin':
        return {}
    try:
        proc = subprocess.run(
            ['system_profiler', 'SPCameraDataType', '-json'],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        payload = json.loads(proc.stdout)
        entries = payload.get('SPCameraDataType', [])
        mapping: dict[str, dict[str, str]] = {}
        for item in entries:
            if not isinstance(item, dict):
                continue
            uid = str(item.get('spcamera_unique-id', '')).strip()
            name = str(item.get('_name', '')).strip()
            model_id = str(item.get('spcamera_model-id', '')).strip()
            if uid:
                mapping[uid] = {'name': name, 'model_id': model_id}
            elif name:
                mapping[name] = {'name': name, 'model_id': model_id}
        return mapping
    except Exception:
        return {}


def parse_macos_profiler_cameras(entries: list[dict[str, Any]]) -> list[CameraDeviceInfo]:
    """Convert raw SPCameraDataType entries into CameraDeviceInfo records."""
    devices: list[CameraDeviceInfo] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            continue
        name = str(item.get('_name', '') or f'Camera #{idx}').strip()
        uid = str(item.get('spcamera_unique-id', '') or f'idx:{idx}').strip()
        model_id = str(item.get('spcamera_model-id', '')).strip()
        devices.append(
            CameraDeviceInfo(
                index=idx,
                device_id=uid,
                name=name,
                model_id=model_id,
                is_continuity_phone=is_continuity_camera_device(name, model_id),
                is_default=(idx == 0),
                resolutions=[(640, 480), (1280, 720), (1920, 1080)],
            )
        )
    return devices


def discover_cameras(include_opencv_fallback: bool = False) -> list[CameraDeviceInfo]:
    """Discover available cameras with friendly names, persistent IDs, and iPhone Continuity tags.

    Uses QtMultimedia (QMediaDevices) when a Qt application is running, enriched with macOS
    system_profiler model IDs so iPhone Continuity Cameras are accurately labeled.
    """
    profiler_map = _query_macos_camera_profiler()

    # 1. Prefer QtMultimedia QMediaDevices when a QCoreApplication is active
    try:
        from PySide6.QtCore import QCoreApplication

        if QCoreApplication.instance() is not None:
            from PySide6.QtMultimedia import QMediaDevices

            qt_inputs = QMediaDevices.videoInputs()
            devices: list[CameraDeviceInfo] = []
            for idx, dev in enumerate(qt_inputs):
                raw_id = bytes(dev.id()).decode('utf-8', errors='replace').strip()
                desc = str(dev.description() or f'Camera #{idx}').strip()
                prof = profiler_map.get(raw_id) or profiler_map.get(desc) or {}
                model_id = prof.get('model_id', '')
                res_set: set[tuple[int, int]] = set()
                try:
                    for fmt in dev.videoFormats():
                        sz = fmt.resolution()
                        if sz.width() > 0 and sz.height() > 0:
                            res_set.add((sz.width(), sz.height()))
                except Exception:
                    pass
                devices.append(
                    CameraDeviceInfo(
                        index=idx,
                        device_id=raw_id or f'idx:{idx}',
                        name=desc,
                        model_id=model_id,
                        is_continuity_phone=is_continuity_camera_device(desc, model_id),
                        is_default=bool(dev.isDefault()),
                        resolutions=sorted(res_set) or [(640, 480), (1280, 720), (1920, 1080)],
                    )
                )
            if devices:
                return devices
    except Exception:
        pass

    # 2. macOS system_profiler fallback (works without Qt app or before event loop)
    if profiler_map:
        entries = [
            {
                '_name': v.get('name', k),
                'spcamera_unique-id': k,
                'spcamera_model-id': v.get('model_id', ''),
            }
            for k, v in profiler_map.items()
        ]
        parsed = parse_macos_profiler_cameras(entries)
        if parsed:
            return parsed

    # 3. Optional OpenCV index probe (non-macOS or explicit fallback)
    if include_opencv_fallback:
        found: list[CameraDeviceInfo] = []
        backend = cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY
        for idx in range(5):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
                found.append(
                    CameraDeviceInfo(
                        index=idx,
                        device_id=f'idx:{idx}',
                        name=f'Camera #{idx}',
                        is_default=(idx == 0),
                        resolutions=[(w, h)],
                    )
                )
            cap.release()
        return found

    return []


def list_serial_ports() -> list[str]:
    """Return available serial ports (macOS /dev/cu.* or Linux /dev/ttyUSB* /dev/ttyACM*)."""
    ports: list[str] = []
    if sys.platform == 'darwin':
        for pattern in ('cu.usbserial*', 'cu.SLAB_USBtoUART*', 'cu.usbmodem*', 'cu.wchusbserial*'):
            ports.extend(sorted(str(p) for p in Path('/dev').glob(pattern)))
    else:
        for pattern in ('ttyUSB*', 'ttyACM*'):
            ports.extend(sorted(str(p) for p in Path('/dev').glob(pattern)))
    return ports


class FrameSource(ABC):
    """Abstract frame source interface for Live Inspection."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]: ...

    @abstractmethod
    def close(self) -> None: ...

    @property
    @abstractmethod
    def fps(self) -> float: ...

    @property
    @abstractmethod
    def frame_size(self) -> tuple[int, int]: ...

    @property
    @abstractmethod
    def source_label(self) -> str: ...

    @property
    def is_live_stream(self) -> bool:
        return False


class OpenCVCameraSource(FrameSource):
    """OpenCV capture supporting local cameras (AVFoundation on macOS) and RTSP/HTTP streams."""

    def __init__(
        self,
        camera_index: int | str = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        rotation: int = 0,
        mirror: bool = False,
        warmup_timeout_sec: float = 8.0,
        label: str = '',
        backend: str = 'auto',
    ) -> None:
        self.camera_source: int | str = camera_index if isinstance(camera_index, str) else int(camera_index)
        self.camera_index = int(camera_index) if isinstance(camera_index, int) else 0
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = float(fps)
        self.rotation = int(rotation) % 360
        self.mirror = bool(mirror)
        self.warmup_timeout_sec = max(1.0, float(warmup_timeout_sec))
        self._label = label
        self.backend = str(backend or 'auto').lower()
        self._cap: cv2.VideoCapture | None = None
        self._fps = self.req_fps if self.req_fps > 0 else 30.0
        self._size = (self.req_width, self.req_height)
        self._buffered_first_frame: np.ndarray | None = None

    @property
    def is_live_stream(self) -> bool:
        return True

    def _open_capture(self) -> cv2.VideoCapture:
        if isinstance(self.camera_source, str):
            return cv2.VideoCapture(self.camera_source)
        if sys.platform == 'darwin' and self.backend in {'auto', 'avfoundation', 'opencv'}:
            cap = cv2.VideoCapture(self.camera_source, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(self.camera_source)

    def open(self) -> None:
        if sys.platform == 'darwin' and not isinstance(self.camera_source, str):
            # Prevent OpenCV's synchronous AVFoundation auth abort on worker threads
            # when permission is managed by macOS TCC / Qt on the main thread.
            os.environ.setdefault('OPENCV_AVFOUNDATION_SKIP_AUTH', '1')

        cap = self._open_capture()
        if not cap.isOpened():
            target = self._label or (
                self.camera_source if isinstance(self.camera_source, str) else f'Camera #{self.camera_source}'
            )
            hint = ''
            if sys.platform == 'darwin' and not isinstance(self.camera_source, str):
                hint = (
                    ' — Hãy kiểm tra Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Camera '
                    '(bật quyền cho Terminal / ứng dụng chạy Lotus AI Studio), hoặc chuyển sang backend QtMultimedia (macOS).'
                )
            raise RuntimeError(f'Không thể mở {target}{hint}')

        if not isinstance(self.camera_source, str):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
            if self.req_fps > 0:
                cap.set(cv2.CAP_PROP_FPS, self.req_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Warmup read: iPhone Continuity Camera can take 1-5s to deliver the first valid frame
        deadline = time.monotonic() + self.warmup_timeout_sec
        first_frame: np.ndarray | None = None
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                first_frame = frame
                break
            time.sleep(0.08)

        if first_frame is None:
            cap.release()
            target = self._label or str(self.camera_source)
            raise RuntimeError(
                f'Đã kết nối {target} nhưng không nhận được khung hình sau {self.warmup_timeout_sec:.0f}s. '
                'Nếu dùng iPhone (Continuity Camera), hãy mở khóa hoặc đặt iPhone gần MacBook / cắm cáp USB.'
            )

        transformed = apply_frame_transform(first_frame, self.rotation, self.mirror)
        self._buffered_first_frame = transformed
        fps = float(cap.get(cv2.CAP_PROP_FPS) or self.req_fps or 30.0)
        self._cap = cap
        self._fps = fps if 1.0 <= fps <= 120.0 else 30.0
        self._size = (transformed.shape[1], transformed.shape[0])

    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        if self._buffered_first_frame is not None:
            frame = self._buffered_first_frame
            self._buffered_first_frame = None
            return True, frame, {'synthetic': False, 'live': True}
        if self._cap is None:
            return False, None, {'live': True}
        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, None, {'synthetic': False, 'live': True, 'transient': True}
        frame = apply_frame_transform(frame, self.rotation, self.mirror)
        self._size = (frame.shape[1], frame.shape[0])
        return True, frame, {'synthetic': False, 'live': True}

    def close(self) -> None:
        self._buffered_first_frame = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    @property
    def source_label(self) -> str:
        if self._label:
            return self._label
        if isinstance(self.camera_source, str):
            return f'Camera mạng ({self.camera_source})'
        return f'Camera #{self.camera_source}'


class QtCameraFrameSource(FrameSource):
    """FrameSource backed by main-thread QtMultimedia QCamera (native macOS & Continuity Camera)."""

    def __init__(
        self,
        bridge: Any,
        device_id: str = '',
        device_name: str = '',
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        rotation: int = 0,
        mirror: bool = False,
        warmup_timeout_sec: float = 8.0,
    ) -> None:
        self._bridge = bridge
        self.device_id = str(device_id or '')
        self.device_name = str(device_name or '')
        self.camera_index = int(camera_index)
        self.req_width = int(width)
        self.req_height = int(height)
        self.req_fps = float(fps)
        self.rotation = int(rotation) % 360
        self.mirror = bool(mirror)
        self.warmup_timeout_sec = max(1.0, float(warmup_timeout_sec))
        self._fps = self.req_fps if self.req_fps > 0 else 30.0
        self._size = (self.req_width, self.req_height)
        self._label = self.device_name or f'Camera #{self.camera_index}'
        self._last_seq = -1
        self._buffered_first_frame: np.ndarray | None = None

    @property
    def is_live_stream(self) -> bool:
        return True

    def open(self) -> None:
        ok, info = self._bridge.open_sync(
            device_id=self.device_id,
            device_name=self.device_name,
            camera_index=self.camera_index,
            width=self.req_width,
            height=self.req_height,
            fps=self.req_fps,
            timeout_sec=self.warmup_timeout_sec,
        )
        if not ok:
            raise RuntimeError(str(info.get('error') or 'Không thể mở camera qua QtMultimedia.'))

        self._label = str(info.get('label') or self._label)
        self._fps = float(info.get('fps') or self._fps or 30.0)
        first_frame = info.get('frame')
        self._last_seq = int(info.get('seq', 0))
        if first_frame is not None:
            transformed = apply_frame_transform(first_frame, self.rotation, self.mirror)
            self._buffered_first_frame = transformed
            self._size = (transformed.shape[1], transformed.shape[0])

    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        if self._buffered_first_frame is not None:
            frame = self._buffered_first_frame
            self._buffered_first_frame = None
            return True, frame, {'synthetic': False, 'live': True}
        frame, seq, err = self._bridge.wait_next_frame(self._last_seq, timeout_sec=1.5)
        if err:
            return False, None, {'synthetic': False, 'live': True, 'error': err}
        if frame is None:
            return False, None, {'synthetic': False, 'live': True, 'transient': True}
        self._last_seq = seq
        transformed = apply_frame_transform(frame, self.rotation, self.mirror)
        self._size = (transformed.shape[1], transformed.shape[0])
        return True, transformed, {'synthetic': False, 'live': True}

    def close(self) -> None:
        self._buffered_first_frame = None
        self._bridge.close_sync()

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    @property
    def source_label(self) -> str:
        return self._label


class VideoFileSource(FrameSource):
    def __init__(self, video_path: str | Path, loop: bool = True) -> None:
        self.video_path = Path(video_path)
        self.loop = bool(loop)
        self._cap: cv2.VideoCapture | None = None
        self._fps = 30.0
        self._size = (1280, 720)
        self.frame_count = 0

    def open(self) -> None:
        if not self.video_path.is_file():
            raise FileNotFoundError(f'Không tìm thấy video: {self.video_path}')
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f'Không thể mở video: {self.video_path}')
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._cap = cap
        self._fps = fps if fps > 0 else 30.0
        self._size = (w, h)

    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        if self._cap is None:
            return False, None, {}
        ok, frame = self._cap.read()
        if (not ok or frame is None) and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            return bool(ok), frame, {'synthetic': False, 'looped': True}
        pos = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
        return bool(ok), frame, {'synthetic': False, 'pos_frame': pos, 'total_frames': self.frame_count}

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return self._size

    @property
    def source_label(self) -> str:
        return f'Video: {self.video_path.name}'
