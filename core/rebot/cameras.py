"""The two reBot bench cameras on macOS: the USB wrist camera and the Astra Pro colour stream.

Cameras are chosen by their AVFoundation Unique ID (``system_profiler SPCameraDataType``),
never by a bare index: OpenCV's AVFoundation backend numbers the devices after sorting
them by Unique ID, so the index is derived from the same sort. The ID of a USB camera
contains its USB location, so it changes when the camera moves to another port; the
error then lists the cameras that are present.

Each camera runs a grab thread that keeps only the newest frame (RGB) and the time it
arrived. ``frame_after(t)`` returns the first frame that arrived after ``t`` plus the
capture delay, so an observation taken after the arm settles shows the settled arm.
No undistortion: the training images were not undistorted either.

``ReBotCameras`` runs those grab threads in a CHILD PROCESS and reads the frames from
shared memory. With the grab threads inside the control process, the SDK's 0.2 s feedback
wait timed out and disabled the arm (2026-11-27: jaw open/close on the table faulted in
cycle 2 with in-process cameras, 10/10 clean with the same two cameras streaming in
another process).
"""
from __future__ import annotations

import multiprocessing as mp
import threading
import time
from dataclasses import asdict, dataclass
from multiprocessing import shared_memory
from typing import Optional

import cv2
import numpy as np


@dataclass
class CameraSpec:
    unique_id: str
    width: int
    height: int
    label: str = ""
    rotate_deg: int = 0          # 0 / 90 / 180 / 270, clockwise, applied after capture


def list_avfoundation_cameras() -> list[tuple[str, str]]:
    """(unique_id, name) of every video device, in OpenCV's index order."""
    import AVFoundation as AV  # noqa: PLC0415 -- pyobjc, macOS only

    devices = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo))
    devices += list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed))
    found = sorted({str(d.uniqueID()): str(d.localizedName()) for d in devices}.items())
    return found


def opencv_index(unique_id: str, cameras: Optional[list[tuple[str, str]]] = None) -> int:
    cameras = list_avfoundation_cameras() if cameras is None else cameras
    for i, (uid, _) in enumerate(cameras):
        if uid == unique_id:
            return i
    present = "; ".join(f"{name} = {uid}" for uid, name in cameras) or "none"
    raise RuntimeError(f"camera {unique_id} not connected. Present: {present}")


_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class ThreadedCamera:
    def __init__(self, spec: CameraSpec, open_timeout_s: float = 8.0) -> None:
        self.spec = spec
        self.open_timeout_s = open_timeout_s
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._stamp = 0.0
        self._count = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None

    def open(self, index: int) -> "ThreadedCamera":
        s = self.spec
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            raise RuntimeError(f"{s.label}: cannot open camera index {index} "
                               "(is camera access allowed for this terminal app?)")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.height)
        deadline = time.monotonic() + self.open_timeout_s
        ok, frame = False, None
        while time.monotonic() < deadline and not ok:
            ok, frame = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"{s.label}: no frame within {self.open_timeout_s:.0f}s")
        if frame.shape[:2] != (s.height, s.width):
            cap.release()
            raise RuntimeError(f"{s.label}: got {frame.shape[1]}x{frame.shape[0]}, expected "
                               f"{s.width}x{s.height} -- wrong camera or wrong mode")
        self._cap = cap
        self._publish(frame)
        self._thread = threading.Thread(target=self._run, name=f"cam-{s.label}", daemon=True)
        self._thread.start()
        return self

    def _publish(self, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.spec.rotate_deg:
            rgb = cv2.rotate(rgb, _ROTATE[self.spec.rotate_deg])
        with self._cond:
            self._frame, self._stamp = rgb, time.monotonic()
            self._count += 1
            self._cond.notify_all()

    def _run(self) -> None:
        misses = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok:
                misses = 0
                self._publish(frame)
            else:
                misses += 1
                if misses > 50:
                    with self._cond:
                        self.error = f"{self.spec.label}: camera stopped delivering frames"
                        self._cond.notify_all()
                    return
                time.sleep(0.01)

    def frame_after(self, t: float, timeout_s: float = 2.0) -> np.ndarray:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while self._stamp <= t:
                if self.error:
                    raise RuntimeError(self.error)
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RuntimeError(f"{self.spec.label}: no fresh frame within {timeout_s:.1f}s")
                self._cond.wait(left)
            return self._frame.copy()

    def latest(self) -> np.ndarray:
        with self._cond:
            return self._frame.copy()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()


@dataclass
class ReBotCameraConfig:
    # AVFoundation IDs and native modes from the bench (dual-camera viewer, 2026-11-25).
    wrist: CameraSpec = None
    agentview: CameraSpec = None
    # Extra wait after the arm settles before a frame counts as fresh (UVC delay).
    capture_delay_s: float = 0.15

    def __post_init__(self) -> None:
        if self.wrist is None:
            self.wrist = CameraSpec("0x1400004c4a4a55", 1920, 1080, "wrist")
        if self.agentview is None:
            self.agentview = CameraSpec("0x1310002bc50501", 1280, 720, "agentview")
        for name in ("wrist", "agentview"):
            spec = getattr(self, name)
            if isinstance(spec, dict):
                setattr(self, name, CameraSpec(label=name, **spec))


def _frame_shape(spec: CameraSpec) -> tuple[int, int, int]:
    rotated = spec.rotate_deg in (90, 270)
    return (spec.width, spec.height, 3) if rotated else (spec.height, spec.width, 3)


def _camera_worker(specs: dict, shm_names: dict, stamps, lock, ready, stop) -> None:
    """Child process: open the cameras, copy every new frame into shared memory."""
    cams: dict[str, ThreadedCamera] = {}
    shms = {}
    try:
        present = list_avfoundation_cameras()
        for k, name in enumerate(specs):
            spec = CameraSpec(**specs[name])
            cams[name] = ThreadedCamera(spec).open(opencv_index(spec.unique_id, present))
            shms[name] = shared_memory.SharedMemory(name=shm_names[name])
        views = {n: np.ndarray(_frame_shape(cams[n].spec), np.uint8, buffer=shms[n].buf) for n in cams}
        ready.send(None)
        seen = {n: 0.0 for n in cams}
        while not stop.is_set():
            for k, name in enumerate(cams):
                cam = cams[name]
                if cam.error:
                    raise RuntimeError(cam.error)
                with cam._cond:
                    stamp, frame = cam._stamp, cam._frame
                if stamp > seen[name]:
                    with lock:
                        views[name][...] = frame
                        stamps[k] = stamp
                    seen[name] = stamp
            time.sleep(0.003)
    except Exception as exc:  # noqa: BLE001 -- reported to the parent
        try:
            ready.send(f"{type(exc).__name__}: {exc}")
        except Exception:  # noqa: BLE001
            pass
        with lock:
            stamps[len(specs)] = 1.0          # error flag
    finally:
        for cam in cams.values():
            cam.close()
        for shm in shms.values():
            shm.close()


class ReBotCameras:
    """Both cameras, grabbed in a child process; opened together, closed together."""

    def __init__(self, config: Optional[ReBotCameraConfig] = None) -> None:
        self.cfg = config or ReBotCameraConfig()
        self.specs: dict[str, CameraSpec] = {"agentview": self.cfg.agentview, "wrist": self.cfg.wrist}
        self._proc = None
        self._shms: dict[str, shared_memory.SharedMemory] = {}
        self._views: dict[str, np.ndarray] = {}

    def open(self, timeout_s: float = 20.0) -> "ReBotCameras":
        ctx = mp.get_context("spawn")
        try:
            for name, spec in self.specs.items():
                shape = _frame_shape(spec)
                shm = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)))
                self._shms[name] = shm
                self._views[name] = np.ndarray(shape, np.uint8, buffer=shm.buf)
            self._stamps = ctx.Array("d", len(self.specs) + 1, lock=False)
            self._lock = ctx.Lock()
            self._stop = ctx.Event()
            parent, child = ctx.Pipe(duplex=False)
            self._error = parent
            self._proc = ctx.Process(
                target=_camera_worker, name="rebot-cameras", daemon=True,
                args=({n: asdict(s) for n, s in self.specs.items()},
                      {n: m.name for n, m in self._shms.items()},
                      self._stamps, self._lock, child, self._stop))
            self._proc.start()
            deadline = time.monotonic() + timeout_s
            while not parent.poll(0.1):
                if not self._proc.is_alive():
                    raise RuntimeError(f"cameras: camera process exited (code {self._proc.exitcode})")
                if time.monotonic() > deadline:
                    raise RuntimeError(f"cameras: not open within {timeout_s:.0f}s")
            msg = parent.recv()
            if msg is not None:
                raise RuntimeError(msg)
        except Exception:
            self.close()
            raise
        return self

    def _check(self) -> None:
        if self._stamps[len(self.specs)] or (self._proc is not None and not self._proc.is_alive()):
            msg = self._error.recv() if self._error.poll() else "camera process exited"
            raise RuntimeError(f"cameras: {msg}")

    def _copy(self, k: int, name: str, after: float = -1.0) -> Optional[np.ndarray]:
        with self._lock:
            if self._stamps[k] <= after:
                return None
            return self._views[name].copy()

    def _frame_after(self, k: int, name: str, t: float, timeout_s: float = 2.0) -> np.ndarray:
        deadline = time.monotonic() + timeout_s
        while True:
            frame = self._copy(k, name, t)
            if frame is not None:
                return frame
            self._check()
            if time.monotonic() > deadline:
                raise RuntimeError(f"{name}: no fresh frame within {timeout_s:.1f}s")
            time.sleep(0.005)

    def observe(self) -> dict[str, np.ndarray]:
        t = time.monotonic() + self.cfg.capture_delay_s
        return {name: self._frame_after(k, name, t) for k, name in enumerate(self.specs)}

    def latest(self) -> dict[str, np.ndarray]:
        self._check()
        return {name: self._copy(k, name) for k, name in enumerate(self.specs)}

    def close(self) -> None:
        if self._proc is not None:
            self._stop.set()
            self._proc.join(timeout=5.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
            self._proc = None
        for shm in self._shms.values():
            shm.close()
            shm.unlink()
        self._shms, self._views = {}, {}


__all__ = ["CameraSpec", "ReBotCameraConfig", "ReBotCameras", "ThreadedCamera",
           "list_avfoundation_cameras", "opencv_index"]
