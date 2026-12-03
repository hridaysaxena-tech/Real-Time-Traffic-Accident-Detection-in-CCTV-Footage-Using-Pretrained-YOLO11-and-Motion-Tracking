"""Central configuration for the Hybrid YOLO CCTV Accident Detection system."""

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
ALERTS_DIR = BASE_DIR / "alerts"
SNAPSHOTS_DIR = ALERTS_DIR / "snapshots"
CLIPS_DIR = ALERTS_DIR / "clips"
UPLOADS_DIR = BASE_DIR / "uploads"
DATASETS_DIR = BASE_DIR / "datasets"
ALERTS_LOG_PATH = ALERTS_DIR / "alerts_log.json"

# Ensure core runtime directories exist
for _d in (WEIGHTS_DIR, SNAPSHOTS_DIR, CLIPS_DIR, UPLOADS_DIR, DATASETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class DetectorConfig:
    """Tuneable parameters for YOLO inference, vehicle tracking, and hybrid fusion."""

    # Pretrained COCO vehicle detector (auto-downloaded by ultralytics on first run)
    vehicle_model_path: str = "yolo11n.pt"
    # Optional fine-tuned accident model (detect OR classify) trained on your Kaggle dataset
    accident_model_path: str = str(WEIGHTS_DIR / "accident_best.pt")

    # Inference & real-time speed settings
    imgsz: int = 416
    device: str = ""  # "" = auto (CUDA if available else CPU)
    vehicle_conf: float = 0.30
    accident_conf: float = 0.58
    cls_standalone_conf: float = 0.88  # Classifier threshold when tracking sees no motion anomaly
    accident_infer_interval: int = 2   # Run fine-tuned accident model every N frames
    stream_max_width: int = 768        # Resize larger frames before inference/streaming
    jpeg_quality: int = 75
    tracker_config: str = "bytetrack.yaml"

    # COCO class IDs for road participants: bicycle=1, car=2, motorcycle=3, bus=5, truck=7
    vehicle_classes: tuple[int, ...] = (1, 2, 3, 5, 7)

    # Keywords treated as positive accident labels in custom fine-tuned models
    positive_accident_labels: tuple[str, ...] = (
        "accident",
        "crash",
        "collision",
        "severe",
        "moderate",
        "damaged",
        "wreck",
    )
    negative_accident_labels: tuple[str, ...] = (
        "non accident",
        "non_accident",
        "non-accident",
        "no accident",
        "normal",
        "safe",
        "traffic",
    )

    # Motion & collision heuristics (normalized by frame diagonal so resolution-independent)
    iou_collision_threshold: float = 0.16
    proximity_ratio_threshold: float = 0.48  # center dist / avg box diag
    min_moving_speed: float = 0.0045         # fraction of frame diag per frame
    sudden_stop_drop_ratio: float = 0.55     # e.g. speed drops by >= 55%
    speed_history_len: int = 15

    # Temporal confirmation & anti-spam cooldown
    confirm_window: int = 12
    confirm_min_hits: int = 7
    alert_cooldown_sec: float = 12.0

    # Evidence recording
    clip_pre_seconds: float = 2.5
    clip_post_seconds: float = 2.5
    default_fps: float = 20.0

    # Sensitivity presets applied from the dashboard
    presets: dict = field(
        default_factory=lambda: {
            "sensitive": {
                "accident_conf": 0.45,
                "cls_standalone_conf": 0.80,
                "iou_collision_threshold": 0.12,
                "sudden_stop_drop_ratio": 0.45,
                "confirm_min_hits": 5,
            },
            "balanced": {
                "accident_conf": 0.58,
                "cls_standalone_conf": 0.88,
                "iou_collision_threshold": 0.16,
                "sudden_stop_drop_ratio": 0.55,
                "confirm_min_hits": 7,
            },
            "strict": {
                "accident_conf": 0.72,
                "cls_standalone_conf": 0.94,
                "iou_collision_threshold": 0.22,
                "sudden_stop_drop_ratio": 0.65,
                "confirm_min_hits": 9,
            },
        }
    )

    speed_modes: dict = field(
        default_factory=lambda: {
            "ultra": {
                "imgsz": 320,
                "accident_infer_interval": 3,
                "stream_max_width": 640,
                "jpeg_quality": 70,
            },
            "realtime": {
                "imgsz": 416,
                "accident_infer_interval": 2,
                "stream_max_width": 768,
                "jpeg_quality": 75,
            },
            "quality": {
                "imgsz": 640,
                "accident_infer_interval": 1,
                "stream_max_width": 960,
                "jpeg_quality": 82,
            },
        }
    )

    def apply_preset(self, preset_name: str) -> bool:
        """Apply a named sensitivity preset in place."""
        preset = self.presets.get(preset_name.lower())
        if not preset:
            return False
        for key, value in preset.items():
            setattr(self, key, value)
        return True

    def apply_speed_mode(self, mode_name: str) -> bool:
        """Apply a named speed/resolution profile in place."""
        profile = self.speed_modes.get(mode_name.lower())
        if not profile:
            return False
        for key, value in profile.items():
            setattr(self, key, value)
        return True
