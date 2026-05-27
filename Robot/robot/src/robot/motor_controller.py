"""
motor_controller.py — Drive motors for the EPF Robot.

Supports two backends:
    1. GPIO (Raspberry Pi → L298N motor driver)
    2. Serial (Arduino via USB/UART — send text commands)

Falls back to printing mock commands when neither is available.

Wiring (L298N — GPIO mode)
--------------------------
    Motor A:  IN1=GPIO17  IN2=GPIO18  ENA=GPIO12 (PWM)
    Motor B:  IN3=GPIO22  IN4=GPIO23  ENB=GPIO13 (PWM)

Arduino serial protocol (serial mode)
--------------------------------------
    Send ASCII lines:  "FORWARD\n", "BACKWARD\n", "LEFT\n", "RIGHT\n", "STOP\n"
    Arduino reads with Serial.readStringUntil('\\n') and acts accordingly.

Install (on Raspberry Pi):
    pip install RPi.GPIO
    pip install pyserial   # for Arduino mode
"""

from __future__ import annotations

import time
from typing import Optional

# ── Optional hardware dependencies ───────────────────────────────────────────
try:
    import RPi.GPIO as GPIO  # type: ignore
    RPI_AVAILABLE = True
except ImportError:
    RPI_AVAILABLE = False

try:
    import serial as pyserial  # type: ignore
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


class MotorController:
    """
    Controls two DC motors for differential-drive robots.

    Usage (mock / development):
        motors = MotorController()
        motors.forward(duration=1.0)

    Usage (Raspberry Pi + L298N):
        motors = MotorController(use_gpio=True)
        motors.set_speed(70)
        motors.forward(duration=2.0)
        motors.stop()

    Usage (Arduino via serial):
        motors = MotorController(serial_port="/dev/ttyUSB0")
        motors.forward(duration=1.5)
    """

    # BCM pin numbers for L298N
    IN1 = 17;  IN2 = 18;  ENA = 12   # Motor A (left)
    IN3 = 22;  IN4 = 23;  ENB = 13   # Motor B (right)

    DEFAULT_SPEED = 60    # PWM duty cycle percent (0–100)
    PWM_FREQ      = 100   # Hz

    def __init__(
        self,
        use_gpio:    bool          = False,
        serial_port: Optional[str] = None,
        baud_rate:   int           = 9600,
    ) -> None:
        self._speed     = self.DEFAULT_SPEED
        self._gpio_ok   = False
        self._serial    = None

        if use_gpio:
            self._init_gpio()
        elif serial_port:
            self._init_serial(serial_port, baud_rate)
        else:
            print("⚠️   MotorController running in mock mode (no hardware configured).")

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_gpio(self) -> None:
        if not RPI_AVAILABLE:
            print("⚠️   RPi.GPIO not found — motors in mock mode.")
            return
        GPIO.setmode(GPIO.BCM)
        for pin in (self.IN1, self.IN2, self.IN3, self.IN4):
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.LOW)
        GPIO.setup(self.ENA, GPIO.OUT)
        GPIO.setup(self.ENB, GPIO.OUT)
        self._pwm_a = GPIO.PWM(self.ENA, self.PWM_FREQ)
        self._pwm_b = GPIO.PWM(self.ENB, self.PWM_FREQ)
        self._pwm_a.start(self._speed)
        self._pwm_b.start(self._speed)
        self._gpio_ok = True
        print("✅  GPIO motor controller initialised (L298N mode).")

    def _init_serial(self, port: str, baud: int) -> None:
        if not SERIAL_AVAILABLE:
            print("⚠️   pyserial not found.  Run: pip install pyserial")
            return
        try:
            self._serial = pyserial.Serial(port, baud, timeout=1)
            time.sleep(2)  # Arduino reboot after serial open
            print(f"✅  Serial motor controller initialised ({port} @ {baud}).")
        except Exception as exc:
            print(f"❌  Could not open serial port {port}: {exc}")

    # ── Speed control ─────────────────────────────────────────────────────────

    def set_speed(self, speed: int) -> None:
        """Set motor speed as PWM duty cycle (0–100)."""
        self._speed = max(0, min(100, speed))
        if self._gpio_ok:
            self._pwm_a.ChangeDutyCycle(self._speed)
            self._pwm_b.ChangeDutyCycle(self._speed)

    # ── Movement commands ─────────────────────────────────────────────────────

    def forward(self, duration: float = 0.0) -> None:
        """Drive forward. If *duration* > 0, stop automatically after that many seconds."""
        self._move("FORWARD")
        if self._gpio_ok:
            GPIO.output(self.IN1, GPIO.HIGH); GPIO.output(self.IN2, GPIO.LOW)
            GPIO.output(self.IN3, GPIO.HIGH); GPIO.output(self.IN4, GPIO.LOW)
        self._maybe_stop_after(duration)

    def backward(self, duration: float = 0.0) -> None:
        """Drive backward."""
        self._move("BACKWARD")
        if self._gpio_ok:
            GPIO.output(self.IN1, GPIO.LOW);  GPIO.output(self.IN2, GPIO.HIGH)
            GPIO.output(self.IN3, GPIO.LOW);  GPIO.output(self.IN4, GPIO.HIGH)
        self._maybe_stop_after(duration)

    def turn_left(self, duration: float = 0.0) -> None:
        """Turn left (right motor forward, left motor backward)."""
        self._move("LEFT")
        if self._gpio_ok:
            GPIO.output(self.IN1, GPIO.LOW);  GPIO.output(self.IN2, GPIO.HIGH)
            GPIO.output(self.IN3, GPIO.HIGH); GPIO.output(self.IN4, GPIO.LOW)
        self._maybe_stop_after(duration)

    def turn_right(self, duration: float = 0.0) -> None:
        """Turn right (left motor forward, right motor backward)."""
        self._move("RIGHT")
        if self._gpio_ok:
            GPIO.output(self.IN1, GPIO.HIGH); GPIO.output(self.IN2, GPIO.LOW)
            GPIO.output(self.IN3, GPIO.LOW);  GPIO.output(self.IN4, GPIO.HIGH)
        self._maybe_stop_after(duration)

    def stop(self) -> None:
        """Stop all motors immediately."""
        self._move("STOP")
        if self._gpio_ok:
            for pin in (self.IN1, self.IN2, self.IN3, self.IN4):
                GPIO.output(pin, GPIO.LOW)

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        """Release GPIO / serial resources."""
        self.stop()
        if self._gpio_ok and RPI_AVAILABLE:
            self._pwm_a.stop(); self._pwm_b.stop()
            GPIO.cleanup()
        if self._serial and self._serial.is_open:
            self._serial.close()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _move(self, command: str) -> None:
        print(f"🤖  Motor: {command}  (speed={self._speed})")
        if self._serial and self._serial.is_open:
            self._serial.write(f"{command}\n".encode())

    def _maybe_stop_after(self, duration: float) -> None:
        if duration > 0:
            time.sleep(duration)
            self.stop()
