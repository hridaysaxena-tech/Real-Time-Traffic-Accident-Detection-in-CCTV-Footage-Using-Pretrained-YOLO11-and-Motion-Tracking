"""Alert logging, snapshot capture, and pre/post-accident video clip recording."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import ALERTS_LOG_PATH, CLIPS_DIR, SNAPSHOTS_DIR


class _ActiveClipWriter:
    """Writes remaining post-accident frames to disk before closing the clip."""

    def __init__(self, path: Path, fps: float, frame_size: tuple[int, int], remaining_frames: int):
        self.path = path
        self.remaining_frames = remaining_frames
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, max(fps, 5.0), frame_size)

    def write(self, frame: np.ndarray) -> bool:
        """Write one frame and return True once the clip is finished."""
        if self.writer.isOpened():
            self.writer.write(frame)
        self.remaining_frames -= 1
        if self.remaining_frames <= 0:
            self.close()
            return True
        return False

    def close(self) -> None:
        if self.writer is not None and self.writer.isOpened():
            self.writer.release()


class AlertManager:
    """Thread-safe manager for accident alerts, snapshots, and evidence clips."""

    def __init__(
        self,
        log_path: Path = ALERTS_LOG_PATH,
        snapshots_dir: Path = SNAPSHOTS_DIR,
        clips_dir: Path = CLIPS_DIR,
        pre_seconds: float = 2.5,
        post_seconds: float = 2.5,
        fps: float = 20.0,
        max_alerts: int = 200,
    ) -> None:
        self.log_path = log_path
        self.snapshots_dir = snapshots_dir
        self.clips_dir = clips_dir
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds
        self.fps = max(fps, 5.0)
        self.max_alerts = max_alerts

        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=max(10, int(self.pre_seconds * self.fps)))
        self._active_writers: list[_ActiveClipWriter] = []
        self._last_alert_time: float = 0.0
        self._alerts: list[dict] = self._load_alerts()

    def _load_alerts(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        try:
            data = json.loads(self.log_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _save_alerts(self) -> None:
        self.log_path.write_text(json.dumps(self._alerts[: self.max_alerts], indent=2), encoding="utf-8")

    def configure_fps(self, fps: float) -> None:
        """Adjust ring-buffer capacity when switching to a source with a new FPS."""
        safe_fps = max(float(fps or 20.0), 5.0)
        with self._lock:
            self.fps = safe_fps
            new_maxlen = max(10, int(self.pre_seconds * safe_fps))
            if new_maxlen != self._frame_buffer.maxlen:
                self._frame_buffer = deque(self._frame_buffer, maxlen=new_maxlen)

    def push_frame(self, annotated_frame: np.ndarray) -> None:
        """Buffer recent frames and feed any in-progress post-accident clip writers."""
        with self._lock:
            frame_copy = annotated_frame.copy()
            self._frame_buffer.append(frame_copy)

            still_active: list[_ActiveClipWriter] = []
            for writer in self._active_writers:
                done = writer.write(frame_copy)
                if not done:
                    still_active.append(writer)
            self._active_writers = still_active

    def can_trigger(self, cooldown_sec: float) -> bool:
        """Return True if enough time has passed since the last recorded alert."""
        with self._lock:
            return (time.time() - self._last_alert_time) >= cooldown_sec

    def record_alert(
        self,
        annotated_frame: np.ndarray,
        source_name: str,
        confidence: float,
        reason: str,
        vehicle_count: int,
        mode: str,
    ) -> dict:
        """Save snapshot, start pre/post clip recording, and append alert record."""
        alert_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        snapshot_name = f"alert_{alert_id}.jpg"
        clip_name = f"alert_{alert_id}.mp4"
        snapshot_path = self.snapshots_dir / snapshot_name
        clip_path = self.clips_dir / clip_name

        cv2.imwrite(str(snapshot_path), annotated_frame)

        h, w = annotated_frame.shape[:2]
        with self._lock:
            self._last_alert_time = time.time()
            post_frames = max(10, int(self.post_seconds * self.fps))
            writer = _ActiveClipWriter(clip_path, self.fps, (w, h), post_frames)
            for buffered in self._frame_buffer:
                if buffered.shape[:2] == (h, w):
                    writer.writer.write(buffered)
            self._active_writers.append(writer)

            record = {
                "id": alert_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source": source_name,
                "confidence": round(float(confidence), 3),
                "reason": reason,
                "vehicle_count": int(vehicle_count),
                "mode": mode,
                "snapshot_file": snapshot_name,
                "clip_file": clip_name,
            }
            self._alerts.insert(0, record)
            self._alerts = self._alerts[: self.max_alerts]
            self._save_alerts()
            return record

    def get_alerts(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self._alerts[:limit])

    def clear_alerts(self) -> None:
        with self._lock:
            for writer in self._active_writers:
                writer.close()
            self._active_writers.clear()
            self._alerts.clear()
            self._save_alerts()

    def finalize(self) -> None:
        """Flush and close any active video writers."""
        with self._lock:
            for writer in self._active_writers:
                writer.close()
            self._active_writers.clear()
