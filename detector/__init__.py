"""Accident detection package built on pretrained YOLO + ByteTrack."""

from detector.accident_detector import FrameAnalysis, HybridAccidentDetector
from detector.alert_manager import AlertManager

__all__ = ["AlertManager", "FrameAnalysis", "HybridAccidentDetector"]
