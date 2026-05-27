"""
sensors.py — Sensor interface for the EPF Robot.

Designed for Raspberry Pi GPIO and I²C sensors.
Falls back to mock values when RPi.GPIO is not available (e.g. during
development on a laptop).

Hardware supported (with TODOs for full implementation):
    • HC-SR04   — ultrasonic distance sensor (GPIO trigger/echo)
    • DHT22     — temperature & humidity      (single GPIO pin)
    • IR sensor — obstacle detection          (GPIO input)
    • MPU-6050  — accelerometer / gyroscope   (I²C)

Install (on Raspberry Pi):
    pip install RPi.GPIO Adafruit_DHT smbus2
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

# ── Optional hardware dependency ─────────────────────────────────────────────
try:
    import RPi.GPIO as GPIO  # type: ignore
    RPI_AVAILABLE = True
except ImportError:
    RPI_AVAILABLE = False


class SensorManager:
    """
    Reads data from physical sensors attached to the robot.

    When *use_gpio=True* (default on Raspberry Pi), real GPIO reads are
    attempted.  When not on a Pi (or when *use_gpio=False*), all methods
    return placeholder values and print a warning.
    """

    # Default GPIO pin numbers (BCM numbering)
    PIN_ULTRASONIC_TRIG: int = 23
    PIN_ULTRASONIC_ECHO: int = 24
    PIN_DHT22:           int = 4
    PIN_IR_OBSTACLE:     int = 17

    def __init__(self, use_gpio: bool = RPI_AVAILABLE) -> None:
        self.use_gpio = use_gpio

        if self.use_gpio:
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.PIN_ULTRASONIC_TRIG, GPIO.OUT)
            GPIO.setup(self.PIN_ULTRASONIC_ECHO, GPIO.IN)
            GPIO.setup(self.PIN_IR_OBSTACLE,     GPIO.IN)
            print("✅  GPIO sensors initialised (Raspberry Pi mode).")
        else:
            print("⚠️   Running in mock sensor mode (RPi.GPIO not available).")

    # ── Distance (HC-SR04) ────────────────────────────────────────────────────

    def read_distance_cm(self) -> float:
        """
        Return distance in centimetres measured by the HC-SR04 sensor.
        Returns -1.0 in mock mode.
        """
        if not self.use_gpio:
            return -1.0

        # Send 10 µs trigger pulse
        GPIO.output(self.PIN_ULTRASONIC_TRIG, True)
        time.sleep(0.00001)
        GPIO.output(self.PIN_ULTRASONIC_TRIG, False)

        # Wait for echo start
        pulse_start = time.time()
        timeout     = pulse_start + 0.1
        while GPIO.input(self.PIN_ULTRASONIC_ECHO) == 0:
            pulse_start = time.time()
            if pulse_start > timeout:
                return -1.0

        # Wait for echo end
        pulse_end = time.time()
        timeout   = pulse_end + 0.1
        while GPIO.input(self.PIN_ULTRASONIC_ECHO) == 1:
            pulse_end = time.time()
            if pulse_end > timeout:
                return -1.0

        duration   = pulse_end - pulse_start
        distance_cm = (duration * 34300) / 2   # speed of sound: 343 m/s
        return round(distance_cm, 1)

    # ── Temperature & humidity (DHT22) ────────────────────────────────────────

    def read_temperature(self) -> Dict[str, float]:
        """
        Return {"temperature_c": float, "humidity_percent": float}.
        Returns -1.0 for both values in mock mode.

        TODO — implement with Adafruit_DHT:
            import Adafruit_DHT
            humidity, temp = Adafruit_DHT.read_retry(
                Adafruit_DHT.DHT22, self.PIN_DHT22
            )
        """
        if not self.use_gpio:
            return {"temperature_c": -1.0, "humidity_percent": -1.0}

        # Placeholder — replace with Adafruit_DHT call
        return {"temperature_c": -1.0, "humidity_percent": -1.0}

    # ── IR obstacle sensor ────────────────────────────────────────────────────

    def read_obstacle(self) -> bool:
        """
        Return True if an obstacle is detected in front of the IR sensor.
        Returns False in mock mode.
        """
        if not self.use_gpio:
            return False
        return GPIO.input(self.PIN_IR_OBSTACLE) == GPIO.LOW

    # ── Aggregated snapshot ───────────────────────────────────────────────────

    def all_readings(self) -> Dict[str, Any]:
        """Return a dict with all sensor readings."""
        return {
            "distance_cm":      self.read_distance_cm(),
            "obstacle_detected": self.read_obstacle(),
            **self.read_temperature(),
        }

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        """Release GPIO resources. Call when shutting down."""
        if self.use_gpio and RPI_AVAILABLE:
            GPIO.cleanup()
