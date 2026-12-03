"""Hybrid traffic accident detector combining pretrained YOLO, ByteTrack, and optional fine-tuned weights."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from config import DetectorConfig


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute Intersection over Union between two (x1, y1, x2, y2) boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _box_diagonal(box: tuple[float, float, float, float]) -> float:
    return math.hypot(max(0.0, box[2] - box_a_x1(box)), max(0.0, box[3] - box[1]))


def box_a_x1(box: tuple[float, float, float, float]) -> float:
    return box[0]


def is_positive_accident_label(label: str, cfg: DetectorConfig) -> bool:
    """Match positive accident class names while rejecting negated labels like 'non_accident'."""
    norm = label.strip().lower().replace("_", " ").replace("-", " ")
    for neg in cfg.negative_accident_labels:
        if neg in norm:
            return False
    return any(pos in norm for pos in cfg.positive_accident_labels)


@dataclass
class TrackState:
    """Per-vehicle trajectory and speed history across consecutive frames."""

    centers: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=15))
    speeds: deque[float] = field(default_factory=lambda: deque(maxlen=15))
    aspects: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    last_seen: int = 0
    sudden_stop_score: float = 0.0


@dataclass
class FrameAnalysis:
    """Structured result for a single processed CCTV frame."""

    annotated_frame: np.ndarray
    vehicle_count: int
    accident_detected: bool
    raw_trigger: bool
    risk_score: float
    reason: str
    mode: str
    involved_boxes: list[tuple[int, int, int, int]]
    custom_detections: list[dict]


class HybridAccidentDetector:
    """Two-stream CCTV accident detector:

    1. Pretrained YOLO + ByteTrack tracks vehicles and spots collisions / sudden deceleration.
    2. Optional fine-tuned YOLO weights (detection or classification) directly score crash visuals.
    Temporal confirmation prevents single-frame noise from triggering false alarms.
    """

    def __init__(self, cfg: DetectorConfig | None = None) -> None:
        self.cfg = cfg or DetectorConfig()
        self.vehicle_model = YOLO(self.cfg.vehicle_model_path)
        self.accident_model: YOLO | None = None
        self.accident_task: str | None = None
        self.reload_accident_model()

        self._frame_idx = 0
        self._tracks: dict[int, TrackState] = {}
        self._pair_overlap_streaks: dict[tuple[int, int], int] = {}
        self._ema_model_score: float = 0.0
        self._last_model_score: float = 0.0
        self._last_custom_detections: list[dict] = []
        self._last_model_reason: str = ""
        self._trigger_history: deque[int] = deque(maxlen=self.cfg.confirm_window)

    @property
    def mode_label(self) -> str:
        if self.accident_model is not None:
            return f"Hybrid ({self.accident_task} + Tracking)"
        return "Pretrained YOLO + ByteTrack"

    def reload_accident_model(self) -> bool:
        """Load optional fine-tuned weights if available on disk."""
        acc_path = Path(self.cfg.accident_model_path)
        if acc_path.exists():
            self.accident_model = YOLO(str(acc_path))
            self.accident_task = getattr(self.accident_model, "task", "detect")
            return True
        self.accident_model = None
        self.accident_task = None
        return False

    def reset_tracking(self) -> None:
        """Clear track history when switching video files or camera streams."""
        self._frame_idx = 0
        self._tracks.clear()
        self._pair_overlap_streaks.clear()
        self._ema_model_score = 0.0
        self._last_model_score = 0.0
        self._last_custom_detections = []
        self._last_model_reason = ""
        self._trigger_history = deque(maxlen=self.cfg.confirm_window)
        if hasattr(self.vehicle_model, "predictor") and self.vehicle_model.predictor is not None:
            self.vehicle_model.predictor.trackers = []

    def _update_track(
        self,
        track_id: int,
        box: tuple[float, float, float, float],
        frame_diag: float,
    ) -> tuple[bool, float]:
        """Update vehicle trajectory and compute whether it suffered a sudden deceleration."""
        state = self._tracks.get(track_id)
        if state is None:
            state = TrackState(
                centers=deque(maxlen=self.cfg.speed_history_len),
                speeds=deque(maxlen=self.cfg.speed_history_len),
            )
            self._tracks[track_id] = state

        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        bw = max(1.0, box[2] - box[0])
        bh = max(1.0, box[3] - box[1])
        aspect = bw / bh

        if state.centers:
            prev_x, prev_y = state.centers[-1]
            dt = max(1, self._frame_idx - state.last_seen)
            dist = math.hypot(cx - prev_x, cy - prev_y) / (max(frame_diag, 1.0) * dt)
            state.speeds.append(dist)

        state.centers.append((cx, cy))
        state.aspects.append(aspect)
        state.last_seen = self._frame_idx

        if len(state.speeds) < 4:
            state.sudden_stop_score = 0.0
            return False, 0.0

        recent = list(state.speeds)
        prior_window = recent[:-2]
        current_speed = sum(recent[-2:]) / 2.0
        peak_prior = max(prior_window) if prior_window else 0.0

        sudden_stop = False
        stop_score = 0.0
        if peak_prior >= self.cfg.min_moving_speed:
            drop_ratio = (peak_prior - current_speed) / max(peak_prior, 1e-6)
            if drop_ratio >= self.cfg.sudden_stop_drop_ratio:
                sudden_stop = True
                stop_score = min(1.0, drop_ratio)

        # Mild boost if aspect ratio shifts abruptly alongside sudden stop (rollover / sideways skid)
        if sudden_stop and len(state.aspects) >= 4:
            baseline_aspect = sum(list(state.aspects)[:-2]) / max(1, len(state.aspects) - 2)
            aspect_shift = abs(aspect - baseline_aspect) / max(baseline_aspect, 1e-3)
            if aspect_shift >= 0.35:
                stop_score = min(1.0, stop_score + 0.15)

        state.sudden_stop_score = stop_score
        return sudden_stop, stop_score

    def _prune_stale_tracks(self) -> None:
        stale_ids = [tid for tid, st in self._tracks.items() if self._frame_idx - st.last_seen > 60]
        for tid in stale_ids:
            del self._tracks[tid]

    def _are_opposite_passing(self, id_a: int, id_b: int) -> bool:
        """Return True if two tracked vehicles are moving steadily in opposite directions (perspective crossing)."""
        sa = self._tracks.get(id_a)
        sb = self._tracks.get(id_b)
        if not sa or not sb or len(sa.centers) < 4 or len(sb.centers) < 4:
            return False
        vax = sa.centers[-1][0] - sa.centers[-4][0]
        vay = sa.centers[-1][1] - sa.centers[-4][1]
        vbx = sb.centers[-1][0] - sb.centers[-4][0]
        vby = sb.centers[-1][1] - sb.centers[-4][1]
        mag_a = math.hypot(vax, vay)
        mag_b = math.hypot(vbx, vby)
        if mag_a < 4.0 or mag_b < 4.0:
            return False
        cos_sim = (vax * vbx + vay * vby) / (mag_a * mag_b)
        return cos_sim < -0.45

    def _evaluate_tracking_collisions(
        self,
        vehicles: list[dict],
        frame_diag: float,
    ) -> tuple[float, str, list[tuple[int, int, int, int]]]:
        """Inspect tracked vehicles for pairwise collisions and abrupt motion anomalies."""
        best_score = 0.0
        best_reason = "Normal traffic flow"
        flagged_boxes: list[tuple[int, int, int, int]] = []
        active_pairs: set[tuple[int, int]] = set()

        for idx_a in range(len(vehicles)):
            va = vehicles[idx_a]
            for idx_b in range(idx_a + 1, len(vehicles)):
                vb = vehicles[idx_b]
                iou = compute_iou(va["box"], vb["box"])
                ca = ((va["box"][0] + va["box"][2]) * 0.5, (va["box"][1] + va["box"][3]) * 0.5)
                cb = ((vb["box"][0] + vb["box"][2]) * 0.5, (vb["box"][1] + vb["box"][3]) * 0.5)
                diag_a = math.hypot(va["box"][2] - va["box"][0], va["box"][3] - va["box"][1])
                diag_b = math.hypot(vb["box"][2] - vb["box"][0], vb["box"][3] - vb["box"][1])
                avg_diag = max(1.0, 0.5 * (diag_a + diag_b))
                proximity = math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / avg_diag

                overlap_hit = iou >= self.cfg.iou_collision_threshold
                close_hit = proximity <= self.cfg.proximity_ratio_threshold
                if not (overlap_hit or close_hit):
                    continue

                pair_key = (min(va["id"], vb["id"]), max(va["id"], vb["id"]))
                active_pairs.add(pair_key)
                streak = self._pair_overlap_streaks.get(pair_key, 0) + 1
                self._pair_overlap_streaks[pair_key] = streak

                stop_a = va["stop_score"]
                stop_b = vb["stop_score"]
                max_stop = max(stop_a, stop_b)

                # Weight overlap + sudden deceleration + persistent overlap duration
                geom_score = min(1.0, (iou / max(self.cfg.iou_collision_threshold, 1e-3)) * 0.40)
                if close_hit and not overlap_hit:
                    geom_score = max(geom_score, 0.25 * (1.0 - min(1.0, proximity)))

                dwell_bonus = min(0.18, streak * 0.03) if overlap_hit else 0.0
                pair_score = 0.42 * min(1.0, geom_score + (0.20 if overlap_hit else 0.0)) + 0.50 * max_stop + dwell_bonus

                # Penalize vehicles simply passing each other in opposite lanes without real deceleration
                if self._are_opposite_passing(va["id"], vb["id"]) and max_stop < 0.65:
                    pair_score *= 0.45

                if overlap_hit and max_stop >= 0.58 and streak >= 3:
                    pair_score = max(pair_score, 0.78)

                if pair_score > best_score:
                    best_score = pair_score
                    flagged_boxes = [tuple(map(int, va["box"])), tuple(map(int, vb["box"]))]
                    if max_stop >= 0.50:
                        best_reason = f"Vehicle collision + sudden deceleration (IoU {iou:.2f})"
                    else:
                        best_reason = f"Close vehicle overlap / potential impact (IoU {iou:.2f})"

        for stale_pair in list(self._pair_overlap_streaks):
            if stale_pair not in active_pairs:
                del self._pair_overlap_streaks[stale_pair]

        # Single-vehicle severe sudden stop (supports hybrid fusion without firing standalone)
        if best_score < 0.40:
            for v in vehicles:
                if v["sudden_stop"] and v["stop_score"] >= 0.75:
                    candidate = 0.42
                    if candidate > best_score:
                        best_score = candidate
                        flagged_boxes = [tuple(map(int, v["box"]))]
                        best_reason = f"Sudden deceleration on {v['label']} #{v['id']}"

        return min(1.0, best_score), best_reason, flagged_boxes

    def _run_accident_model(
        self,
        frame: np.ndarray,
    ) -> tuple[float, list[dict], str]:
        """Run optional fine-tuned YOLO weights (detection or classification)."""
        if self.accident_model is None:
            return 0.0, [], ""

        if self.accident_task == "classify":
            results = self.accident_model.predict(frame, imgsz=224, verbose=False)
            if not results or results[0].probs is None:
                return 0.0, [], ""
            probs = results[0].probs
            names = results[0].names
            best_pos_prob = 0.0
            best_label = ""
            for cls_idx, cls_name in names.items():
                if is_positive_accident_label(str(cls_name), self.cfg):
                    p = float(probs.data[int(cls_idx)].item())
                    if p > best_pos_prob:
                        best_pos_prob = p
                        best_label = str(cls_name)
            reason = f"Fine-tuned classifier: {best_label} ({best_pos_prob:.2f})" if best_label else ""
            return best_pos_prob, [], reason

        # Object detection model
        results = self.accident_model.predict(
            frame,
            imgsz=self.cfg.imgsz,
            conf=max(0.20, self.cfg.accident_conf * 0.70),
            device=self.cfg.device or None,
            verbose=False,
        )
        detections: list[dict] = []
        max_conf = 0.0
        best_label = ""
        if results and results[0].boxes is not None:
            names = results[0].names
            for box in results[0].boxes:
                cls_id = int(box.cls[0].item())
                label = str(names.get(cls_id, cls_id))
                if not is_positive_accident_label(label, self.cfg):
                    continue
                conf = float(box.conf[0].item())
                xyxy = tuple(map(int, box.xyxy[0].tolist()))
                detections.append({"box": xyxy, "label": label, "conf": conf})
                if conf > max_conf:
                    max_conf = conf
                    best_label = label

        reason = f"Fine-tuned YOLO: {best_label} ({max_conf:.2f})" if best_label else ""
        return max_conf, detections, reason

    def process_frame(self, frame: np.ndarray) -> FrameAnalysis:
        """Run one CCTV frame through the hybrid pipeline and draw annotations."""
        self._frame_idx += 1
        h, w = frame.shape[:2]
        frame_diag = math.hypot(w, h)

        # 1. Vehicle Detection + ByteTrack Tracking
        track_results = self.vehicle_model.track(
            frame,
            persist=True,
            tracker=self.cfg.tracker_config,
            classes=list(self.cfg.vehicle_classes),
            conf=self.cfg.vehicle_conf,
            imgsz=self.cfg.imgsz,
            device=self.cfg.device or None,
            verbose=False,
        )

        vehicles: list[dict] = []
        if track_results and track_results[0].boxes is not None:
            boxes = track_results[0].boxes
            names = track_results[0].names
            ids = boxes.id.int().tolist() if boxes.id is not None else list(range(len(boxes)))
            for idx, box in enumerate(boxes):
                xyxy = tuple(map(float, box.xyxy[0].tolist()))
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                tid = int(ids[idx]) if idx < len(ids) else idx
                sudden_stop, stop_score = self._update_track(tid, xyxy, frame_diag)
                vehicles.append(
                    {
                        "id": tid,
                        "box": xyxy,
                        "label": str(names.get(cls_id, "vehicle")),
                        "conf": conf,
                        "sudden_stop": sudden_stop,
                        "stop_score": stop_score,
                    }
                )

        self._prune_stale_tracks()
        track_score, track_reason, flagged_boxes = self._evaluate_tracking_collisions(vehicles, frame_diag)

        # 2. Optional Fine-Tuned Accident Stream (strided + EMA smoothed for real-time speed)
        stride = max(1, int(self.cfg.accident_infer_interval))
        if (self._frame_idx - 1) % stride == 0:
            model_score, custom_detections, model_reason = self._run_accident_model(frame)
            self._last_model_score = model_score
            self._last_custom_detections = custom_detections
            self._last_model_reason = model_reason
        else:
            model_score = self._last_model_score
            custom_detections = self._last_custom_detections
            model_reason = self._last_model_reason

        self._ema_model_score = 0.45 * model_score + 0.55 * self._ema_model_score
        smooth_model = self._ema_model_score

        # 3. Hybrid Score & Raw Trigger Decision
        if self.accident_model is not None:
            if self.accident_task == "classify":
                if track_score >= 0.28:
                    # Motion anomaly present: require reasonable classifier agreement or strong physical collision
                    risk_score = 0.65 * smooth_model + 0.35 * track_score
                    raw_trigger = (
                        (risk_score >= self.cfg.accident_conf)
                        or (smooth_model >= self.cfg.accident_conf and track_score >= 0.35)
                        or (track_score >= 0.85)
                    )
                else:
                    # Smooth traffic with no collision/braking: require >= 1 vehicle in frame and high sustained score
                    risk_score = smooth_model if vehicles else 0.0
                    raw_trigger = bool(vehicles) and (smooth_model >= self.cfg.cls_standalone_conf)
            else:
                risk_score = min(1.0, max(smooth_model, 0.55 * track_score + 0.60 * smooth_model))
                raw_trigger = (
                    (smooth_model >= self.cfg.accident_conf)
                    or (track_score >= 0.50 and smooth_model >= self.cfg.accident_conf * 0.65)
                    or (track_score >= 0.82)
                )

            if model_reason and smooth_model >= 0.35 and track_score >= 0.35:
                reason = f"{model_reason} + {track_reason}"
            elif model_reason and smooth_model >= self.cfg.accident_conf * 0.85:
                reason = model_reason
            elif track_score >= 0.35:
                reason = track_reason
            else:
                reason = "Normal traffic flow"
        else:
            risk_score = track_score
            raw_trigger = track_score >= 0.70
            reason = track_reason

        # 4. Temporal Confirmation Window (never fire on a calm frame whose risk has already dropped)
        if len(self._trigger_history) != self.cfg.confirm_window:
            self._trigger_history = deque(self._trigger_history, maxlen=self.cfg.confirm_window)
        self._trigger_history.append(1 if raw_trigger else 0)
        sustained_hits = sum(self._trigger_history) >= self.cfg.confirm_min_hits
        accident_detected = bool(raw_trigger and sustained_hits)

        # 5. Annotate CCTV Frame
        annotated = self._draw_overlay(
            frame=frame,
            vehicles=vehicles,
            flagged_boxes=flagged_boxes,
            custom_detections=custom_detections,
            accident_detected=accident_detected,
            risk_score=risk_score,
            reason=reason,
        )

        return FrameAnalysis(
            annotated_frame=annotated,
            vehicle_count=len(vehicles),
            accident_detected=accident_detected,
            raw_trigger=raw_trigger,
            risk_score=round(float(risk_score), 3),
            reason=reason,
            mode=self.mode_label,
            involved_boxes=flagged_boxes,
            custom_detections=custom_detections,
        )

    def _draw_overlay(
        self,
        frame: np.ndarray,
        vehicles: list[dict],
        flagged_boxes: list[tuple[int, int, int, int]],
        custom_detections: list[dict],
        accident_detected: bool,
        risk_score: float,
        reason: str,
    ) -> np.ndarray:
        canvas = frame.copy()
        flagged_set = set(flagged_boxes)

        for v in vehicles:
            x1, y1, x2, y2 = map(int, v["box"])
            is_flagged = (x1, y1, x2, y2) in flagged_set
            if is_flagged and accident_detected:
                color = (0, 0, 255)
            elif v["sudden_stop"] or is_flagged:
                color = (0, 165, 255)
            else:
                color = (40, 220, 130)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            tag = f"#{v['id']} {v['label']} {v['conf']:.2f}"
            if v["sudden_stop"]:
                tag += " [BRAKE]"
            cv2.putText(
                canvas,
                tag,
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
                cv2.LINE_AA,
            )

        for det in custom_detections:
            x1, y1, x2, y2 = det["box"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                canvas,
                f"ACCIDENT {det['conf']:.2f}",
                (x1, max(24, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        # Top HUD banner
        h, w = canvas.shape[:2]
        banner_color = (20, 20, 190) if accident_detected else (24, 30, 42)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 42), banner_color, -1)
        canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0)

        status_text = (
            f"ALERT: ACCIDENT DETECTED | Risk {risk_score * 100:.0f}% | {reason}"
            if accident_detected
            else f"MONITORING ({self.mode_label}) | Vehicles: {len(vehicles)} | Risk {risk_score * 100:.0f}%"
        )
        cv2.putText(
            canvas,
            status_text[:110],
            (12, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return canvas
