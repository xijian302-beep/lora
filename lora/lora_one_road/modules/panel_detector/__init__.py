from lora_one_road.modules.panel_detector.base import PanelBox, PanelDetectionResult, PanelDetector
from lora_one_road.modules.panel_detector.magi_adapter import MagiAdapter
from lora_one_road.modules.panel_detector.opencv_fallback import OpenCVFallbackPanelDetector

__all__ = ["PanelBox", "PanelDetectionResult", "PanelDetector", "MagiAdapter", "OpenCVFallbackPanelDetector"]
