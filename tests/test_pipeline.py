"""Automated verification tests for the hybrid YOLO accident detection pipeline."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from config import DetectorConfig
from detector.accident_detector import compute_iou, is_positive_accident_label
from detector.alert_manager import AlertManager
from train_accident_model import detect_dataset_format, prepare_classification_dataset


class TestCoreLogic(unittest.TestCase):
    def test_compute_iou(self) -> None:
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1.0 / 3.0, places=4)

    def test_label_matching_avoids_negation_false_positives(self) -> None:
        cfg = DetectorConfig()
        self.assertTrue(is_positive_accident_label("Accident", cfg))
        self.assertTrue(is_positive_accident_label("severe_crash", cfg))
        self.assertFalse(is_positive_accident_label("Non Accident", cfg))
        self.assertFalse(is_positive_accident_label("non_accident", cfg))
        self.assertFalse(is_positive_accident_label("no-accident", cfg))
        self.assertFalse(is_positive_accident_label("normal_traffic", cfg))

    def test_presets(self) -> None:
        cfg = DetectorConfig()
        self.assertTrue(cfg.apply_preset("sensitive"))
        self.assertEqual(cfg.confirm_min_hits, 5)
        self.assertTrue(cfg.apply_preset("strict"))
        self.assertEqual(cfg.confirm_min_hits, 9)
        self.assertFalse(cfg.apply_preset("unknown"))


class TestAlertManager(unittest.TestCase):
    def test_snapshot_clip_and_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = AlertManager(
                log_path=root / "alerts.json",
                snapshots_dir=root / "snaps",
                clips_dir=root / "clips",
                pre_seconds=0.5,
                post_seconds=0.5,
                fps=10.0,
            )
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            for _ in range(12):
                mgr.push_frame(frame)

            self.assertTrue(mgr.can_trigger(5.0))
            rec = mgr.record_alert(
                annotated_frame=frame,
                source_name="unit_test.mp4",
                confidence=0.84,
                reason="Unit test collision",
                vehicle_count=2,
                mode="Test",
            )
            for _ in range(12):
                mgr.push_frame(frame)
            mgr.finalize()

            self.assertFalse(mgr.can_trigger(60.0))
            self.assertTrue((root / "snaps" / rec["snapshot_file"]).exists())
            self.assertTrue((root / "clips" / rec["clip_file"]).exists())
            self.assertEqual(len(mgr.get_alerts()), 1)


class TestDatasetPreparation(unittest.TestCase):
    def test_detect_and_augment_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "kaggle_cls"
            for split in ("train", "val", "test"):
                for cls_name in ("Accident", "Non Accident"):
                    d = src / split / cls_name
                    d.mkdir(parents=True, exist_ok=True)
                    img = np.full((64, 64, 3), 120, dtype=np.uint8)
                    cv2.imwrite(str(d / "sample.jpg"), img)

            fmt, summary = detect_dataset_format(src)
            self.assertEqual(fmt, "classify")
            self.assertEqual(summary["splits"]["train"]["Accident"], 1)

            dst = root / "prepared"
            prepare_classification_dataset(src, dst, augment_copies=2)
            # 1 original + 2 augmented in train; val/test untouched (1 each)
            self.assertEqual(len(list((dst / "train" / "Accident").glob("*.jpg"))), 3)
            self.assertEqual(len(list((dst / "val" / "Accident").glob("*.jpg"))), 1)
            self.assertEqual(len(list((dst / "test" / "Accident").glob("*.jpg"))), 1)

    def test_detect_yolo_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "kaggle_det"
            (src / "train" / "images").mkdir(parents=True)
            (src / "train" / "labels").mkdir(parents=True)
            (src / "val" / "images").mkdir(parents=True)
            (src / "val" / "labels").mkdir(parents=True)
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(src / "train" / "images" / "a.jpg"), img)
            (src / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")

            fmt, summary = detect_dataset_format(src)
            self.assertEqual(fmt, "detect")
            self.assertEqual(summary["splits"]["train"]["images"], 1)


class TestFlaskAppRoutes(unittest.TestCase):
    def test_detector_inference_and_reset(self) -> None:
        from detector import HybridAccidentDetector

        det = HybridAccidentDetector()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        res1 = det.process_frame(frame)
        self.assertEqual(res1.annotated_frame.shape, (360, 640, 3))
        self.assertFalse(res1.accident_detected)
        det.reset_tracking()
        res2 = det.process_frame(frame)
        self.assertEqual(res2.annotated_frame.shape, (360, 640, 3))

    def test_dashboard_and_api_routes(self) -> None:
        import app as flask_app_mod

        client = flask_app_mod.app.test_client()
        self.assertEqual(client.get("/").status_code, 200)
        status_resp = client.get("/api/status")
        self.assertEqual(status_resp.status_code, 200)
        self.assertIn("mode", status_resp.get_json())

        alerts_resp = client.get("/api/alerts")
        self.assertEqual(alerts_resp.status_code, 200)
        self.assertIn("alerts", alerts_resp.get_json())

        preset_resp = client.post("/api/preset", json={"preset": "strict"})
        self.assertEqual(preset_resp.status_code, 200)
        self.assertEqual(preset_resp.get_json()["preset"], "strict")

        speed_resp = client.post("/api/speed", json={"speed_mode": "ultra"})
        self.assertEqual(speed_resp.status_code, 200)
        self.assertEqual(speed_resp.get_json()["speed_mode"], "ultra")

        reload_resp = client.post("/api/reload-weights")
        self.assertEqual(reload_resp.status_code, 200)
        self.assertIn("has_custom_weights", reload_resp.get_json())


if __name__ == "__main__":
    unittest.main()
