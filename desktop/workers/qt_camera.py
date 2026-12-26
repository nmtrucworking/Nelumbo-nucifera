"""Main-thread QtMultimedia camera bridge for native macOS & iPhone Continuity Camera capture."""
from __future__ import annotations

import sys
import threading
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QCoreApplication, QObject, QTimer, QUrl, Qt, Signal, Slot
from PySide6.QtGui import QDesktopServices, QImage

from vision.capture.sources import CameraDeviceInfo, discover_cameras

try:
    from PySide6.QtCore import QCameraPermission
except ImportError:  # pragma: no cover
    QCameraPermission = None  # type: ignore[assignment]

try:
    from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoFrame, QVideoSink

    HAS_QT_MULTIMEDIA = True
except Exception:  # pragma: no cover
    HAS_QT_MULTIMEDIA = False
    QCamera = None  # type: ignore[assignment]
    QMediaCaptureSession = None  # type: ignore[assignment]
    QMediaDevices = None  # type: ignore[assignment]
    QVideoFrame = None  # type: ignore[assignment]
    QVideoSink = None  # type: ignore[assignment]


def open_macos_camera_privacy_settings() -> bool:
    """Open macOS System Settings directly to Privacy & Security -> Camera."""
    if sys.platform != 'darwin':
        return False
    return bool(
        QDesktopServices.openUrl(
            QUrl('x-apple.systempreferences:com.apple.preference.security?Privacy_Camera')
        )
    )


def _select_best_camera_format(qt_dev: Any, req_w: int, req_h: int, req_fps: float) -> Any | None:
    """Choose the closest supported QCameraFormat to requested resolution & FPS."""
    try:
        formats = list(qt_dev.videoFormats())
    except Exception:
        return None
    if not formats:
        return None

    target_area = max(1, req_w * req_h)
    target_fps = max(1.0, float(req_fps or 30.0))

    def _score(fmt: Any) -> tuple[int, float, float, float]:
        sz = fmt.resolution()
        w, h = sz.width(), sz.height()
        exact = 0 if (w == req_w and h == req_h) else 1
        orient_penalty = 0.0 if ((w >= h) == (req_w >= req_h)) else 500000.0
        area_diff = abs(w * h - target_area) + orient_penalty
        max_fps = float(fmt.maxFrameRate() or 30.0)
        fps_diff = abs(max_fps - target_fps) + (20.0 if max_fps < target_fps else 0.0)
        return (exact, area_diff, fps_diff, max_fps)

    formats.sort(key=_score)
    return formats[0]


def _qvideoframe_to_bgr(frame: Any) -> np.ndarray | None:
    """Convert a Qt QVideoFrame into a contiguous OpenCV BGR uint8 numpy array."""
    if frame is None or not frame.isValid():
        return None
    qimg = frame.toImage()
    if qimg.isNull():
        return None
    if qimg.format() != QImage.Format.Format_BGR888:
        qimg = qimg.convertToFormat(QImage.Format.Format_BGR888)
    w = qimg.width()
    h = qimg.height()
    bpl = qimg.bytesPerLine()
    if w <= 0 or h <= 0 or bpl < w * 3:
        return None
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    return arr[:, : w * 3].reshape((h, w, 3)).copy()


class QtCameraBridge(QObject):
    """Lives on the GUI main thread; safely serves native macOS/iPhone camera frames to VisionWorker."""

    devices_changed = Signal(list)       # list[CameraDeviceInfo]
    permission_changed = Signal(str)     # 'granted' | 'denied' | 'undetermined' | 'unsupported'
    camera_error = Signal(str)

    _req_open = Signal(dict)
    _req_close = Signal()
    _req_restart = Signal(int)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._error_msg: str | None = None
        self._active_label: str = ''
        self._active_fps: float = 30.0
        self._session_token: int = 0
        self._last_convert_mono: float = 0.0
        self._closed: bool = True
        self._last_close_mono: float = 0.0

        self._camera: Any = None
        self._capture_session: Any = None
        self._video_sink: Any = None
        self._media_devices: Any = None

        self._req_open.connect(self._do_open_on_main, Qt.ConnectionType.QueuedConnection)
        self._req_close.connect(self._do_close_on_main, Qt.ConnectionType.QueuedConnection)
        self._req_restart.connect(self._do_soft_restart_on_main, Qt.ConnectionType.QueuedConnection)

        if HAS_QT_MULTIMEDIA and QCoreApplication.instance() is not None:
            try:
                self._media_devices = QMediaDevices(self)
                self._media_devices.videoInputsChanged.connect(self._on_video_inputs_changed)
            except Exception:
                self._media_devices = None

    @property
    def is_available(self) -> bool:
        return HAS_QT_MULTIMEDIA and QCoreApplication.instance() is not None

    def list_devices(self) -> list[CameraDeviceInfo]:
        return discover_cameras(include_opencv_fallback=False)

    def check_permission(self) -> str:
        app = QCoreApplication.instance()
        if app is None or QCameraPermission is None:
            return 'unsupported'
        try:
            status = app.checkPermission(QCameraPermission())
            if status == Qt.PermissionStatus.Granted:
                return 'granted'
            if status == Qt.PermissionStatus.Denied:
                return 'denied'
            return 'undetermined'
        except Exception:
            return 'unsupported'

    def request_permission(self, callback: Any | None = None) -> None:
        app = QCoreApplication.instance()
        if app is None or QCameraPermission is None:
            if callback:
                callback('unsupported')
            return
        status = self.check_permission()
        if status in {'granted', 'denied'}:
            self.permission_changed.emit(status)
            if callback:
                callback(status)
            return

        def _done(_perm: Any) -> None:
            new_status = self.check_permission()
            self.permission_changed.emit(new_status)
            if callback:
                callback(new_status)

        try:
            app.requestPermission(QCameraPermission(), self, _done)
        except Exception:
            if callback:
                callback('unsupported')

    @Slot()
    def _on_video_inputs_changed(self) -> None:
        self.devices_changed.emit(self.list_devices())

    # ---------- Worker-thread synchronous interface ----------
    def open_sync(
        self,
        device_id: str = '',
        device_name: str = '',
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        timeout_sec: float = 8.0,
    ) -> tuple[bool, dict[str, Any]]:
        if not self.is_available:
            return False, {'error': 'QtMultimedia không khả dụng trong phiên bản hiện tại.'}

        with self._cond:
            self._session_token += 1
            token = self._session_token
            self._latest_frame = None
            self._error_msg = None
            self._closed = False
            start_seq = self._frame_seq

        req = {
            'token': token,
            'device_id': str(device_id or ''),
            'device_name': str(device_name or ''),
            'camera_index': int(camera_index),
            'width': int(width),
            'height': int(height),
            'fps': float(fps or 30.0),
        }
        self._req_open.emit(req)

        deadline = time.monotonic() + max(2.0, float(timeout_sec))
        with self._cond:
            while (
                self._session_token == token
                and not self._closed
                and self._error_msg is None
                and self._frame_seq == start_seq
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(remaining, 0.25))

            if self._error_msg:
                err = self._error_msg
                self._req_close.emit()
                return False, {'error': err}

            if self._closed or self._session_token != token:
                return False, {'error': 'Đã hủy kết nối camera.'}

            if self._frame_seq == start_seq or self._latest_frame is None:
                label = self._active_label or device_name or f'Camera #{camera_index}'
                self._req_close.emit()
                return False, {
                    'error': (
                        f'Không nhận được hình ảnh từ "{label}" sau {timeout_sec:.0f} giây. '
                        'Nếu là iPhone (Continuity Camera): hãy bật Wi-Fi & Bluetooth cùng Apple ID '
                        '(hoặc cắm cáp USB), mở Cài đặt → Cài đặt chung → AirPlay & Continuity → Camera Thông suốt. '
                        'Đồng thời kiểm tra Cài đặt hệ thống macOS → Quyền riêng tư & Bảo mật → Camera.'
                    )
                }

            return True, {
                'frame': self._latest_frame.copy(),
                'seq': self._frame_seq,
                'label': self._active_label,
                'fps': self._active_fps,
            }

    def wait_next_frame(self, last_seq: int, timeout_sec: float = 1.5) -> tuple[np.ndarray | None, int, str | None]:
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        with self._cond:
            while not self._closed and self._error_msg is None and self._frame_seq <= last_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(remaining, 0.2))

            if self._error_msg:
                return None, self._frame_seq, self._error_msg
            if self._closed:
                return None, self._frame_seq, 'Camera đã đóng.'
            if self._frame_seq > last_seq and self._latest_frame is not None:
                return self._latest_frame.copy(), self._frame_seq, None
            return None, last_seq, None

    def request_soft_restart(self) -> None:
        """Ask main thread to nudge QCamera.start() if Continuity Camera paused transiently."""
        with self._cond:
            if self._closed:
                return
            tok = self._session_token
        self._req_restart.emit(tok)

    def close_sync(self) -> None:
        with self._cond:
            self._closed = True
            self._session_token += 1
            self._cond.notify_all()
        self._req_close.emit()

    # ---------- Main-thread QtMultimedia implementation ----------
    @Slot(dict)
    def _do_open_on_main(self, req: dict[str, Any]) -> None:
        token = int(req.get('token', 0))
        with self._cond:
            if token != self._session_token or self._closed:
                return

        had_prev = self._camera is not None
        self._cleanup_camera_objects()

        # When switching between two AVFoundation cameras (e.g. MacBook <-> iPhone),
        # give macOS AVFoundation 120ms to finish tearing down the previous capture session.
        if had_prev or (time.monotonic() - self._last_close_mono < 0.12):
            QTimer.singleShot(140, lambda tok=token, r=req: self._open_after_settle(tok, r))
            return

        self._open_after_settle(token, req)

    def _open_after_settle(self, token: int, req: dict[str, Any]) -> None:
        with self._cond:
            if token != self._session_token or self._closed:
                return

        perm = self.check_permission()
        if perm == 'denied':
            self._fail(
                token,
                'macOS đang chặn quyền truy cập Camera. Vui lòng mở Cài đặt hệ thống → '
                'Quyền riêng tư & Bảo mật → Camera và bật quyền cho Terminal / ứng dụng chạy Lotus AI Studio, sau đó thử lại.',
            )
            return

        if perm == 'undetermined':
            self.request_permission(
                lambda status: self._continue_open_after_permission(token, req, status)
            )
            return

        self._start_qt_camera(token, req)

    def _continue_open_after_permission(self, token: int, req: dict[str, Any], status: str) -> None:
        with self._cond:
            if token != self._session_token or self._closed:
                return
        if status == 'denied':
            self._fail(
                token,
                'Bạn chưa cấp quyền Camera cho ứng dụng. Mở Cài đặt hệ thống → Quyền riêng tư & Bảo mật → Camera để bật lại.',
            )
            return
        self._start_qt_camera(token, req)

    def _resolve_qt_device(self, device_id: str, device_name: str, camera_index: int) -> Any | None:
        inputs = list(QMediaDevices.videoInputs())
        if not inputs:
            return None
        if device_id:
            for dev in inputs:
                raw_id = bytes(dev.id()).decode('utf-8', errors='replace').strip()
                if raw_id == device_id:
                    return dev
        if device_name:
            for dev in inputs:
                if str(dev.description()).strip() == device_name:
                    return dev
        if 0 <= camera_index < len(inputs):
            return inputs[camera_index]
        default_dev = QMediaDevices.defaultVideoInput()
        if default_dev is not None and not default_dev.isNull():
            return default_dev
        return inputs[0]

    def _start_qt_camera(self, token: int, req: dict[str, Any]) -> None:
        qt_dev = self._resolve_qt_device(
            str(req.get('device_id', '')),
            str(req.get('device_name', '')),
            int(req.get('camera_index', 0)),
        )
        if qt_dev is None or qt_dev.isNull():
            self._fail(
                token,
                'Không tìm thấy camera nào trên máy. Kiểm tra kết nối camera MacBook hoặc iPhone Continuity Camera rồi nhấn "Quét lại".',
            )
            return

        try:
            camera = QCamera(qt_dev, self)
            req_w = int(req.get('width', 1280))
            req_h = int(req.get('height', 720))
            req_fps = float(req.get('fps', 30.0))
            best_fmt = _select_best_camera_format(qt_dev, req_w, req_h, req_fps)
            chosen_fps = req_fps
            if best_fmt is not None:
                camera.setCameraFormat(best_fmt)
                if float(best_fmt.maxFrameRate() or 0) > 0:
                    chosen_fps = min(req_fps, float(best_fmt.maxFrameRate()))

            sink = QVideoSink(self)
            session = QMediaCaptureSession(self)
            session.setCamera(camera)
            session.setVideoSink(sink)

            sink.videoFrameChanged.connect(lambda frame, tok=token: self._on_video_frame(tok, frame))
            camera.errorOccurred.connect(lambda err, msg, tok=token: self._on_camera_error(tok, err, msg))

            self._camera = camera
            self._capture_session = session
            self._video_sink = sink

            with self._cond:
                self._active_label = str(qt_dev.description() or 'Camera')
                self._active_fps = chosen_fps if chosen_fps > 0 else 30.0

            camera.start()
        except Exception as exc:
            self._cleanup_camera_objects()
            self._fail(token, f'Lỗi khởi tạo QtMultimedia camera: {exc}')

    @Slot(int)
    def _do_soft_restart_on_main(self, token: int) -> None:
        with self._cond:
            if token != self._session_token or self._closed:
                return
        if self._camera is not None:
            try:
                if not self._camera.isActive():
                    self._camera.start()
            except Exception:
                pass

    def _on_video_frame(self, token: int, frame: Any) -> None:
        now = time.monotonic()
        if now - self._last_convert_mono < 0.028:
            return
        with self._cond:
            if token != self._session_token or self._closed:
                return
        bgr = _qvideoframe_to_bgr(frame)
        if bgr is None:
            return
        self._last_convert_mono = now
        with self._cond:
            if token != self._session_token or self._closed:
                return
            self._latest_frame = bgr
            self._frame_seq += 1
            self._cond.notify_all()

    def _on_camera_error(self, token: int, _err: Any, msg: str) -> None:
        text = str(msg or 'Lỗi camera không xác định.')
        self._fail(token, f'Lỗi camera ({self._active_label or "macOS"}): {text}')

    def _fail(self, token: int, message: str) -> None:
        with self._cond:
            if token != self._session_token:
                return
            self._error_msg = message
            self._cond.notify_all()
        self.camera_error.emit(message)

    @Slot()
    def _do_close_on_main(self) -> None:
        self._cleanup_camera_objects()

    def _cleanup_camera_objects(self) -> None:
        had_cam = self._camera is not None
        if self._video_sink is not None:
            try:
                self._video_sink.videoFrameChanged.disconnect()
            except Exception:
                pass
        if self._camera is not None:
            try:
                self._camera.stop()
            except Exception:
                pass
            try:
                self._camera.errorOccurred.disconnect()
            except Exception:
                pass
        if self._capture_session is not None:
            try:
                self._capture_session.setCamera(None)
                self._capture_session.setVideoSink(None)
            except Exception:
                pass
        self._camera = None
        self._capture_session = None
        self._video_sink = None
        if had_cam:
            self._last_close_mono = time.monotonic()
