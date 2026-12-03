"""Headless CLI runner for processing a CCTV video file or RTSP stream with YOLO."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from config import DetectorConfig
from detector import AlertManager, HybridAccidentDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Process CCTV footage for traffic accidents")
    parser.add_argument("--source", required=True, help="Video path, RTSP URL, or webcam index (e.g. 0)")
    parser.add_argument("--output", default="", help="Optional path to save annotated output .mp4")
    parser.add_argument("--preset", default="balanced", choices=["sensitive", "balanced", "strict"])
    parser.add_argument("--show", action="store_true", help="Display live OpenCV preview window")
    args = parser.parse_args()

    cfg = DetectorConfig()
    cfg.apply_preset(args.preset)

    detector = HybridAccidentDetector(cfg)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.default_fps
    alerts = AlertManager(pre_seconds=cfg.clip_pre_seconds, post_seconds=cfg.clip_post_seconds, fps=fps)

    writer = None
    out_path = Path(args.output) if args.output else None
    frame_num = 0
    alert_count = 0

    print(f"Running in mode: {detector.mode_label} | Preset: {args.preset}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            if w > 960:
                frame = cv2.resize(frame, (960, int(h * (960.0 / w))))

            analysis = detector.process_frame(frame)
            alerts.push_frame(analysis.annotated_frame)

            if out_path and writer is None:
                oh, ow = analysis.annotated_frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
            if writer is not None:
                writer.write(analysis.annotated_frame)

            if analysis.accident_detected and alerts.can_trigger(cfg.alert_cooldown_sec):
                rec = alerts.record_alert(
                    annotated_frame=analysis.annotated_frame,
                    source_name=str(args.source),
                    confidence=analysis.risk_score,
                    reason=analysis.reason,
                    vehicle_count=analysis.vehicle_count,
                    mode=analysis.mode,
                )
                alert_count += 1
                print(f"[ALERT #{alert_count}] frame={frame_num} conf={rec['confidence']} reason={rec['reason']}")

            if args.show:
                cv2.imshow("CCTV Accident Monitor", analysis.annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_num += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        alerts.finalize()
        if args.show:
            cv2.destroyAllWindows()

    print(f"Finished {frame_num} frames. Total alerts recorded: {alert_count}")


if __name__ == "__main__":
    main()
