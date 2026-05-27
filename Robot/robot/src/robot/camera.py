"""
camera.py — Camera interface for the EPF Robot.

Uses OpenCV (cv2) for capture and image processing.

Install:
    pip install opencv-python

Future extensions
-----------------
- Object detection with YOLOv8 (ultralytics)
- Face recognition with face_recognition / DeepFace
- QR/barcode scanning with pyzbar
- Streaming to a web interface (Flask + MJPEG)
- Raspberry Pi CSI camera support via Picamera2
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False


class RobotCamera:
    """
    Manages a connected camera (USB webcam or Raspberry Pi CSI).

    Can be used as a context manager:
        with RobotCamera() as cam:
            frame = cam.capture_frame()

    Or manually:
        cam = RobotCamera()
        cam.open()
        frame = cam.capture_frame()
        cam.close()
    """

    def __init__(self, camera_index: int = 0) -> None:
        if not OPENCV_AVAILABLE:
            raise ImportError(
                "OpenCV is not installed.\n"
                "Install it with:  pip install opencv-python"
            )
        self.camera_index = camera_index
        self._cap: Optional["cv2.VideoCapture"] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def open(self) -> None:
        """Open the camera stream."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"❌  Cannot open camera at index {self.camera_index}.\n"
                "    Check that a camera is connected and not used by another app."
            )
        # Allow the sensor to warm up
        time.sleep(0.5)

    def close(self) -> None:
        """Release the camera."""
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()
        self._cap = None

    # ── Capture ───────────────────────────────────────────────────────────────

    def capture_frame(self) -> np.ndarray:
        """
        Capture a single frame and return it as an HxWx3 BGR numpy array.
        Opens the camera automatically if not already open.
        """
        if self._cap is None or not self._cap.isOpened():
            self.open()

        ret, frame = self._cap.read()
        if not ret or frame is None:
            raise RuntimeError("❌  Failed to capture frame from camera.")

        return frame

    def save_frame(self, output_path: str = "capture.jpg") -> str:
        """
        Capture a frame and save it to *output_path*.
        Returns the resolved path as a string.
        """
        frame = self.capture_frame()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, frame)
        print(f"📷  Frame saved to: {output_path}")
        return output_path

    def show_preview(self, window_name: str = "EPF Robot Camera") -> None:
        """
        Open an interactive preview window.
        Press 'q' to close.
        """
        if self._cap is None:
            self.open()

        print("📷  Press 'q' in the preview window to close.")
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cv2.destroyAllWindows()

    # ── Context manager ───────────────────────────────────────────────────────

    def __enter__(self) -> "RobotCamera":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ── Future: object detection placeholder ─────────────────────────────────

    def detect_objects(self, frame: np.ndarray) -> list:
        """
        TODO — implement with YOLOv8:

            from ultralytics import YOLO
            model = YOLO("yolov8n.pt")
            results = model(frame)
            return results[0].boxes.data.tolist()
        """
        raise NotImplementedError(
            "Object detection not yet implemented.\n"
            "See the TODO in RobotCamera.detect_objects()."
        )
