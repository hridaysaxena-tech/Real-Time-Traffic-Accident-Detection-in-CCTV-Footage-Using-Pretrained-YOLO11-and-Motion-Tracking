"""Flask web server and real-time CCTV stream processor for traffic accident detection."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from config import CLIPS_DIR, SNAPSHOTS_DIR, UPLOADS_DIR, WEIGHTS_DIR, DetectorConfig
from detector import AlertManager, HybridAccidentDetector

ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB max video upload


class _LatestFrameGrabber:
    """Continuously drains live camera/RTSP buffers so inference always gets the newest frame."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._ok: bool = True
        self._seq: int = 0
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                with self._lock:
                    self._ok = False
                break
            with self._lock:
                self._latest_frame = frame
                self._seq += 1

    def read_latest(self, last_seq: int, timeout: float = 0.5) -> tuple[bool, np.ndarray | None, int]:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with self._lock:
                if not self._ok:
                    return False, None, last_seq
                if self._seq != last_seq and self._latest_frame is not None:
                    return True, self._latest_frame, self._seq
            time.sleep(0.005)
        with self._lock:
            return self._ok, self._latest_frame, self._seq

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class CCTVStreamProcessor:
    """Runs continuous YOLO + ByteTrack inference in a background thread without blocking HTTP readers."""

    def __init__(self) -> None:
        self.cfg = DetectorConfig()
        self.detector = HybridAccidentDetector(self.cfg)
        self.alerts = AlertManager(
            pre_seconds=self.cfg.clip_pre_seconds,
            post_seconds=self.cfg.clip_post_seconds,
            fps=self.cfg.default_fps,
        )

        self._detector_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._source_value: str | int | None = None
        self._source_name: str = "Idle"
        self._loop_file: bool = True
        self._preset: str = "balanced"
        self._speed_mode: str = "realtime"

        self._frame_seq: int = 0
        self._latest_jpeg: bytes = self._encode_placeholder("Select a CCTV video, webcam, or RTSP stream to begin")
        self._telemetry: dict = {
            "running": False,
            "source_name": "Idle",
            "mode": self.detector.mode_label,
            "has_custom_weights": self.detector.accident_model is not None,
            "fps": 0.0,
            "vehicle_count": 0,
            "risk_score": 0.0,
            "accident_detected": False,
            "reason": "Waiting for stream",
            "frames_processed": 0,
            "preset": self._preset,
            "speed_mode": self._speed_mode,
        }

    @staticmethod
    def _encode_placeholder(message: str) -> bytes:
        canvas = np.zeros((432, 768, 3), dtype=np.uint8)
        canvas[:] = (22, 27, 36)
        cv2.putText(
            canvas,
            "CCTV TRAFFIC ACCIDENT MONITOR",
            (150, 195),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.88,
            (96, 165, 250),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            message,
            (110, 242),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", canvas)
        return buf.tobytes() if ok else b""

    def _publish_frame(self, jpeg_bytes: bytes | None = None, **telemetry_updates) -> None:
        with self._frame_cond:
            if jpeg_bytes is not None:
                self._latest_jpeg = jpeg_bytes
                self._frame_seq += 1
            if telemetry_updates:
                self._telemetry.update(telemetry_updates)
            self._frame_cond.notify_all()

    def start(self, source: str | int, source_name: str, loop_file: bool = True) -> None:
        self.stop()
        with self._detector_lock:
            self._source_value = source
            self._source_name = source_name
            self._loop_file = loop_file
            self._stop_event.clear()
            self.detector.reset_tracking()

        self._publish_frame(
            running=True,
            source_name=source_name,
            fps=0.0,
            vehicle_count=0,
            frames_processed=0,
            reason="Connecting to stream...",
            accident_detected=False,
            risk_score=0.0,
        )
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._thread = None
        self.alerts.finalize()
        self._publish_frame(
            jpeg_bytes=self._encode_placeholder("Stream stopped. Choose a CCTV source to restart."),
            running=False,
            fps=0.0,
            reason="Stream stopped",
        )

    def set_preset(self, preset_name: str) -> bool:
        with self._detector_lock:
            ok = self.cfg.apply_preset(preset_name)
            if ok:
                self._preset = preset_name.lower()
        if ok:
            self._publish_frame(preset=self._preset)
        return ok

    def set_speed_mode(self, mode_name: str) -> bool:
        with self._detector_lock:
            ok = self.cfg.apply_speed_mode(mode_name)
            if ok:
                self._speed_mode = mode_name.lower()
        if ok:
            self._publish_frame(speed_mode=self._speed_mode)
        return ok

    def reload_weights(self) -> bool:
        with self._detector_lock:
            loaded = self.detector.reload_accident_model()
            mode_label = self.detector.mode_label
        self._publish_frame(has_custom_weights=loaded, mode=mode_label)
        return loaded

    def _run_loop(self) -> None:
        source = self._source_value
        is_file = isinstance(source, str) and Path(source).is_file()
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            self._publish_frame(
                jpeg_bytes=self._encode_placeholder(f"Unable to open: {self._source_name}"),
                running=False,
                reason=f"Failed to open source: {self._source_name}",
            )
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1 or src_fps > 120:
            src_fps = self.cfg.default_fps
        self.alerts.configure_fps(src_fps)
        frame_interval = 1.0 / max(src_fps, 1.0)

        grabber = None if is_file else _LatestFrameGrabber(cap)
        grab_seq = 0
        frames_processed = 0
        smoothed_fps = 0.0

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                if is_file:
                    ok, frame = cap.read()
                    if not ok:
                        if self._loop_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            with self._detector_lock:
                                self.detector.reset_tracking()
                            continue
                        break
                else:
                    assert grabber is not None
                    ok, frame, grab_seq = grabber.read_latest(grab_seq, timeout=0.5)
                    if not ok:
                        break
                    if frame is None:
                        continue

                with self._detector_lock:
                    max_w = int(self.cfg.stream_max_width)
                    jpeg_q = int(self.cfg.jpeg_quality)
                    cooldown = float(self.cfg.alert_cooldown_sec)

                    h, w = frame.shape[:2]
                    if w > max_w:
                        scale = max_w / float(w)
                        frame = cv2.resize(frame, (max_w, int(h * scale)), interpolation=cv2.INTER_LINEAR)

                    analysis = self.detector.process_frame(frame)

                self.alerts.push_frame(analysis.annotated_frame)
                if analysis.accident_detected and self.alerts.can_trigger(cooldown):
                    self.alerts.record_alert(
                        annotated_frame=analysis.annotated_frame,
                        source_name=self._source_name,
                        confidence=analysis.risk_score,
                        reason=analysis.reason,
                        vehicle_count=analysis.vehicle_count,
                        mode=analysis.mode,
                    )

                frames_processed += 1
                elapsed = max(time.perf_counter() - t0, 1e-4)
                if is_file and elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)

                total_dt = max(time.perf_counter() - t0, 1e-4)
                inst_fps = 1.0 / total_dt
                smoothed_fps = inst_fps if smoothed_fps == 0.0 else (0.25 * inst_fps + 0.75 * smoothed_fps)

                encode_ok, buf = cv2.imencode(
                    ".jpg",
                    analysis.annotated_frame,
                    [cv2.IMWRITE_JPEG_QUALITY, jpeg_q],
                )
                if encode_ok:
                    self._publish_frame(
                        jpeg_bytes=buf.tobytes(),
                        running=True,
                        source_name=self._source_name,
                        mode=analysis.mode,
                        has_custom_weights=self.detector.accident_model is not None,
                        fps=round(smoothed_fps, 1),
                        vehicle_count=analysis.vehicle_count,
                        risk_score=analysis.risk_score,
                        accident_detected=analysis.accident_detected,
                        reason=analysis.reason,
                        frames_processed=frames_processed,
                        preset=self._preset,
                        speed_mode=self._speed_mode,
                    )
        finally:
            if grabber is not None:
                grabber.stop()
            cap.release()
            self.alerts.finalize()
            self._publish_frame(running=False)

    def wait_for_frame(self, last_seq: int, timeout: float = 0.5) -> tuple[bytes, int]:
        """Block briefly until a newer encoded JPEG is available, avoiding wasted polling."""
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._frame_seq

    def get_status(self) -> dict:
        with self._frame_cond:
            status = dict(self._telemetry)
        videos = sorted(
            [p.name for p in UPLOADS_DIR.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTS]
        )
        status["available_videos"] = videos
        status["weights_path"] = str(WEIGHTS_DIR / "accident_best.pt")
        return status


processor = CCTVStreamProcessor()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    def generate():
        last_seq = -1
        while True:
            frame_bytes, last_seq = processor.wait_for_frame(last_seq, timeout=0.5)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

    return app.response_class(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    resp = jsonify(processor.get_status())
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/alerts")
def api_alerts():
    resp = jsonify({"alerts": processor.alerts.get_alerts(limit=50)})
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/alerts/clear", methods=["POST"])
def api_alerts_clear():
    processor.alerts.clear_alerts()
    return jsonify({"ok": True})


@app.route("/api/source/upload", methods=["POST"])
def api_source_upload():
    file = request.files.get("video")
    if not file or not file.filename:
        return jsonify({"error": "No video file provided"}), 400
    filename = secure_filename(file.filename)
    if Path(filename).suffix.lower() not in ALLOWED_VIDEO_EXTS:
        return jsonify({"error": f"Unsupported video format. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}"}), 400

    save_path = UPLOADS_DIR / filename
    file.save(save_path)
    processor.start(str(save_path), filename, loop_file=True)
    return jsonify({"ok": True, "source_name": filename})


@app.route("/api/source/start", methods=["POST"])
def api_source_start():
    data = request.get_json(silent=True) or {}
    kind = data.get("kind", "url")
    value = str(data.get("value", "")).strip()

    if kind == "webcam":
        cam_idx = int(value) if value.isdigit() else 0
        processor.start(cam_idx, f"Webcam #{cam_idx}", loop_file=False)
        return jsonify({"ok": True, "source_name": f"Webcam #{cam_idx}"})

    if kind == "uploaded":
        target = UPLOADS_DIR / Path(value).name
        if not target.exists():
            return jsonify({"error": "Uploaded video not found"}), 404
        processor.start(str(target), target.name, loop_file=True)
        return jsonify({"ok": True, "source_name": target.name})

    if not value:
        return jsonify({"error": "Stream URL or file path is required"}), 400

    is_local_file = Path(value).is_file()
    processor.start(value, value, loop_file=is_local_file)
    return jsonify({"ok": True, "source_name": value})


@app.route("/api/source/stop", methods=["POST"])
def api_source_stop():
    processor.stop()
    return jsonify({"ok": True})


@app.route("/api/preset", methods=["POST"])
def api_preset():
    data = request.get_json(silent=True) or {}
    preset = str(data.get("preset", "")).strip()
    if not processor.set_preset(preset):
        return jsonify({"error": "Invalid preset. Use sensitive, balanced, or strict."}), 400
    return jsonify({"ok": True, "preset": preset.lower()})


@app.route("/api/speed", methods=["POST"])
def api_speed():
    data = request.get_json(silent=True) or {}
    mode = str(data.get("speed_mode", "")).strip()
    if not processor.set_speed_mode(mode):
        return jsonify({"error": "Invalid speed mode. Use ultra, realtime, or quality."}), 400
    return jsonify({"ok": True, "speed_mode": mode.lower()})


@app.route("/api/reload-weights", methods=["POST"])
def api_reload_weights():
    loaded = processor.reload_weights()
    return jsonify({"ok": True, "has_custom_weights": loaded, "mode": processor.detector.mode_label})


@app.route("/alerts/snapshots/<path:filename>")
def serve_snapshot(filename: str):
    return send_from_directory(SNAPSHOTS_DIR, filename)


@app.route("/alerts/clips/<path:filename>")
def serve_clip(filename: str):
    return send_from_directory(CLIPS_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
