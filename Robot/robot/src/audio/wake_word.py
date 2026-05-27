"""
wake_word.py — Wake word detection using openWakeWord.

openWakeWord listens continuously on the microphone in a background thread
and calls a callback function when a wake word is detected.

Install
-------
    pip install openwakeword

Supported built-in models
--------------------------
openWakeWord ships with several pre-trained English models:
    "alexa", "hey_jarvis", "hey_mycroft", "timer", "weather"

Custom wake words
-----------------
You can train a custom model (e.g. "hey EPF", "hey robot") using:
    https://github.com/dscripka/openWakeWord#training-new-models

Set WAKE_WORD_MODEL_PATH=/path/to/custom_model.onnx in your .env.
If not set, the first available built-in model is used.

Usage
-----
    def on_wake():
        print("Wake word heard!")

    detector = WakeWordDetector(on_wake=on_wake)
    detector.start()      # background thread
    # ... do other things ...
    detector.stop()
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

import numpy as np

from src.config import (
    AUDIO_SAMPLE_RATE,
    WAKE_WORD_MODEL_PATH,
    WAKE_WORD_THRESHOLD,
)

try:
    from openwakeword.model import Model as OWWModel
    OWW_AVAILABLE = True
except ImportError:
    OWW_AVAILABLE = False

try:
    import sounddevice as sd
    SD_AVAILABLE = True
except ImportError:
    SD_AVAILABLE = False


# openWakeWord requires exactly this frame size (80 ms at 16 kHz)
_FRAME_SIZE = 1280


class WakeWordDetector:
    """
    Continuously listens for a wake word in a background thread.

    Parameters
    ----------
    model_path : str | None
        Path to a custom .onnx model file.
        If None, the built-in pre-trained models are loaded.
    threshold : float
        Confidence score (0–1) required to trigger detection.
    on_wake : callable | None
        Function called (no arguments) when the wake word is detected.
    """

    def __init__(
        self,
        model_path: Optional[str]      = WAKE_WORD_MODEL_PATH or None,
        threshold:  float               = WAKE_WORD_THRESHOLD,
        on_wake:    Optional[Callable]  = None,
    ) -> None:
        if not OWW_AVAILABLE:
            raise ImportError(
                "openwakeword is not installed.\n"
                "Install it with:  pip install openwakeword"
            )
        if not SD_AVAILABLE:
            raise ImportError(
                "sounddevice is not installed.\n"
                "Install it with:  pip install sounddevice"
            )

        self.threshold = threshold
        self.on_wake   = on_wake

        self._running  = False
        self._thread:  Optional[threading.Thread] = None

        # Shared buffer written by the audio callback
        self._audio_frame = np.zeros(_FRAME_SIZE, dtype=np.int16)
        self._frame_lock  = threading.Lock()

        # Load wake word model
        if model_path and model_path.endswith(".onnx"):
            print(f"🎙️  Loading custom wake word model: {model_path}")
            self._model = OWWModel(wakeword_models=[model_path])
        else:
            print("🎙️  Loading built-in openWakeWord models …")
            self._model = OWWModel(inference_framework="onnx")

        names = list(self._model.models.keys())
        print(f"    Wake word models loaded: {names}")
        print(f"    Detection threshold: {self.threshold}")

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self, blocking: bool = False) -> None:
        """
        Start listening in a background thread.

        Args:
            blocking: If True, block the caller until stop() is called.
        """
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(
            target=self._listen_loop,
            daemon=True,
            name="WakeWordDetector",
        )
        self._thread.start()
        print("💤  Wake word detector is running …")

        if blocking:
            self._thread.join()

    def stop(self) -> None:
        """Stop the background thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        print("🛑  Wake word detector stopped.")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _audio_callback(
        self,
        indata:    np.ndarray,
        frames:    int,
        time_info,
        status,
    ) -> None:
        """sounddevice callback — converts float32 → int16 and stores the frame."""
        with self._frame_lock:
            self._audio_frame = (indata[:, 0] * 32767).astype(np.int16)

    def _listen_loop(self) -> None:
        """Main loop: read frames and run the wake word model."""
        with sd.InputStream(
            samplerate=AUDIO_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=_FRAME_SIZE,
            callback=self._audio_callback,
        ):
            while self._running:
                with self._frame_lock:
                    frame = self._audio_frame.copy()

                predictions = self._model.predict(frame)

                for model_name, score in predictions.items():
                    if score >= self.threshold:
                        print(
                            f"\n🔔  Wake word detected!  "
                            f"(model={model_name}  score={score:.2f})"
                        )
                        if self.on_wake:
                            self.on_wake()
                        # Brief pause to avoid double-firing on the same utterance
                        time.sleep(1.5)
                        break

                # Sleep one frame duration (~80 ms) to avoid busy-waiting
                sd.sleep(80)
