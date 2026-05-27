"""
recorder.py — Microphone recording with automatic silence detection.

Records audio from the default microphone until:
  • Silence lasting AUDIO_SILENCE_DURATION seconds is detected, OR
  • AUDIO_MAX_DURATION seconds have elapsed.

The result is a numpy float32 array at AUDIO_SAMPLE_RATE Hz (mono).
This array can be passed directly to SpeechToText.transcribe().
"""

from __future__ import annotations

import io
import wave
from typing import Optional

import numpy as np

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except ImportError:
    SOUNDDEVICE_AVAILABLE = False

from src.config import (
    AUDIO_SAMPLE_RATE,
    AUDIO_SILENCE_THRESHOLD,
    AUDIO_SILENCE_DURATION,
    AUDIO_MAX_DURATION,
)


def record_until_silence(
    sample_rate:        int   = AUDIO_SAMPLE_RATE,
    silence_threshold:  float = AUDIO_SILENCE_THRESHOLD,
    silence_duration:   float = AUDIO_SILENCE_DURATION,
    max_duration:       float = AUDIO_MAX_DURATION,
) -> np.ndarray:
    """
    Record from the microphone and stop when silence is detected.

    Args:
        sample_rate:       Samples per second (must match STT model — 16 000).
        silence_threshold: RMS amplitude below which audio counts as silence.
        silence_duration:  Seconds of consecutive silence before stopping.
        max_duration:      Hard cap on recording length in seconds.

    Returns:
        Mono float32 numpy array of the recorded audio.

    Raises:
        ImportError: if sounddevice is not installed.
        RuntimeError: if no audio was captured.
    """
    if not SOUNDDEVICE_AVAILABLE:
        raise ImportError(
            "sounddevice is not installed.\n"
            "Install it with:  pip install sounddevice"
        )

    print("🎤  Listening … speak now  (silence stops recording)")

    recorded_chunks: list[np.ndarray] = []
    silent_samples   = 0
    total_samples    = 0
    silence_limit    = int(silence_duration * sample_rate)
    max_samples      = int(max_duration     * sample_rate)
    block_size       = 1024  # frames per callback

    def _callback(
        indata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        nonlocal silent_samples, total_samples
        mono = indata[:, 0].copy()   # keep only channel 0
        recorded_chunks.append(mono)
        total_samples += len(mono)

        rms = float(np.sqrt(np.mean(mono ** 2)))
        if rms < silence_threshold:
            silent_samples += len(mono)
        else:
            silent_samples = 0         # reset on any sound

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=block_size,
        callback=_callback,
    ):
        # Poll every 100 ms until stop condition is met
        while True:
            sd.sleep(100)
            enough_recorded  = total_samples > sample_rate     # > 1 s
            silence_detected = silent_samples >= silence_limit
            max_reached      = total_samples >= max_samples

            if (enough_recorded and silence_detected) or max_reached:
                break

    if max_reached:
        print("⚠️   Max recording duration reached.")

    print("⏹️   Recording stopped.")

    if not recorded_chunks:
        raise RuntimeError("No audio was captured. Check your microphone.")

    audio = np.concatenate(recorded_chunks, axis=0)
    return audio


def audio_to_wav_bytes(
    audio:       np.ndarray,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> bytes:
    """
    Convert a float32 mono numpy array to raw WAV bytes (PCM 16-bit).
    Useful for saving to file or piping to an external process.
    """
    buf = io.BytesIO()
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)        # 16-bit = 2 bytes
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
