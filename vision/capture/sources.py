"""Unified frame capture sources: OpenCV camera, video file, and simulated conveyor."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np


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


class OpenCVCameraSource(FrameSource):
    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.camera_index = int(camera_index)
        self.req_width = int(width)
        self.req_height = int(height)
        self._cap: cv2.VideoCapture | None = None
        self._fps = 30.0
        self._size = (self.req_width, self.req_height)

    def open(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f'Không thể mở camera index {self.camera_index}')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.req_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.req_height)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self.req_width)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.req_height)
        self._cap = cap
        self._fps = fps if fps > 0 else 30.0
        self._size = (w, h)

    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        if self._cap is None:
            return False, None, {}
        ok, frame = self._cap.read()
        return bool(ok), frame, {'synthetic': False}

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
        return f'Camera #{self.camera_index}'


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
