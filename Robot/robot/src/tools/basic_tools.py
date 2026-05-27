"""
basic_tools.py — Simple tool registry for EPF Robot Assistant.

Tools are plain Python functions.  The ToolRegistry tries to dispatch
a user utterance to a tool based on keyword matching *before* sending
it to the LLM.  This keeps fast, factual responses (like the current
time) snappy and deterministic.

Adding a new tool
-----------------
1. Write the function.
2. Call  registry.register("name", my_func, keywords=["keyword1", ...])

Extending to hardware
---------------------
When running on a Raspberry Pi or with an Arduino:
- Replace the *_placeholder functions with real implementations.
- Import RPi.GPIO, gpiozero, pyserial, or OpenCV as needed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Tool functions
# ─────────────────────────────────────────────────────────────────────────────

def get_time() -> str:
    """Return the current local time as a human-readable string."""
    return f"It is currently {datetime.now().strftime('%H:%M')}."


def get_date() -> str:
    """Return today's date as a human-readable string."""
    return f"Today is {datetime.now().strftime('%A, %d %B %Y')}."


def camera_capture_placeholder() -> str:
    """
    Capture a photo from the robot's camera.

    TODO — implement with OpenCV:

        import cv2, time
        cap = cv2.VideoCapture(0)
        time.sleep(0.5)              # warm-up
        ret, frame = cap.read()
        cap.release()
        if ret:
            path = f"captures/{int(time.time())}.jpg"
            cv2.imwrite(path, frame)
            return f"📷 Photo saved to {path}"
        return "📷 Could not capture photo."

    Raspberry Pi CSI camera variant:
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.start()
        cam.capture_file("capture.jpg")
        cam.stop()
    """
    return "📷 Camera capture is not yet implemented (placeholder)."


def robot_wave_placeholder() -> str:
    """
    Make the robot wave its arm.

    TODO — implement with RPi.GPIO (servo motor on pin 18):

        import RPi.GPIO as GPIO, time
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(18, GPIO.OUT)
        pwm = GPIO.PWM(18, 50)       # 50 Hz servo
        pwm.start(7.5)               # neutral position
        for angle in [12.5, 2.5, 7.5]:   # wave
            pwm.ChangeDutyCycle(angle)
            time.sleep(0.4)
        pwm.stop()
        GPIO.cleanup()

    Arduino variant (via pyserial):
        import serial
        with serial.Serial('/dev/ttyUSB0', 9600) as ser:
            ser.write(b'WAVE\\n')
    """
    return "🤖 Robot wave is not yet implemented (placeholder)."


def robot_move_forward_placeholder() -> str:
    """
    Drive the robot forward briefly.

    TODO — see src/robot/motor_controller.py for pin wiring.
    """
    return "🤖 Robot movement is not yet implemented (placeholder)."


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────

class ToolRegistry:
    """
    Keyword-based tool dispatcher.

    For each incoming user message, try_dispatch() checks whether any
    registered keyword appears in the text.  If a match is found, the
    corresponding tool runs immediately (before the LLM call).
    """

    def __init__(self) -> None:
        self._tools:    Dict[str, Callable[[], str]] = {}
        self._keywords: Dict[str, str] = {}          # keyword → tool name

        # ── Register built-in tools ──────────────────────────────────────────
        self.register(
            "get_time",
            get_time,
            keywords=["what time", "quelle heure", "heure est-il", "current time"],
        )
        self.register(
            "get_date",
            get_date,
            keywords=[
                "what date", "what day", "today's date",
                "quelle date", "quel jour", "aujourd'hui",
            ],
        )
        self.register(
            "camera_capture",
            camera_capture_placeholder,
            keywords=[
                "take a photo", "take a picture", "capture photo",
                "prends une photo", "fais une photo", "camera",
            ],
        )
        self.register(
            "robot_wave",
            robot_wave_placeholder,
            keywords=["wave", "salue", "dis bonjour", "wave your arm"],
        )
        self.register(
            "robot_move",
            robot_move_forward_placeholder,
            keywords=["move forward", "go forward", "avance"],
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def register(
        self,
        name:     str,
        func:     Callable[[], str],
        keywords: Optional[List[str]] = None,
    ) -> None:
        """Register a tool and optionally bind keywords to it."""
        self._tools[name] = func
        for kw in (keywords or []):
            self._keywords[kw.lower()] = name

    def call(self, tool_name: str) -> Optional[str]:
        """Directly call a tool by name."""
        func = self._tools.get(tool_name)
        return func() if func else None

    def try_dispatch(self, user_input: str) -> Optional[str]:
        """
        Check user_input for known keywords.
        If a match is found, run the corresponding tool and return its output.
        Returns None if no tool matches (so the LLM handles the question).
        """
        lower = user_input.lower()
        for keyword, tool_name in self._keywords.items():
            if keyword in lower:
                return self._tools[tool_name]()
        return None

    @property
    def available_tools(self) -> List[str]:
        """List of registered tool names."""
        return list(self._tools.keys())
