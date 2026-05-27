"""
stt.py — Speech-to-text avec faster-whisper, forcé en français.

Compatible avec :
- un chemin vers un fichier audio ;
- un tableau numpy audio renvoyé par record_until_silence().
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from faster_whisper import WhisperModel

from src.config import WHISPER_MODEL_SIZE


class SpeechToText:
    """
    Transcrit l'audio en texte avec faster-whisper.
    La langue est forcée en français pour éviter les erreurs de détection.
    """

    def __init__(
        self,
        model_size: str = WHISPER_MODEL_SIZE,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "fr",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language

        print(f"🧠  Loading Whisper model  ({model_size} / {device} / {compute_type}) …")
        print("    Langue forcée : français uniquement.\n")

        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )

    def transcribe(self, audio_input: str | Path | np.ndarray) -> str:
        """
        Transcrit un fichier audio ou un tableau numpy en français uniquement.
        """

        if isinstance(audio_input, np.ndarray):
            whisper_input: Any = audio_input.astype(np.float32)

            if whisper_input.ndim > 1:
                whisper_input = whisper_input.squeeze()

        else:
            whisper_input = str(Path(audio_input))

        segments, info = self.model.transcribe(
            whisper_input,
            language="fr",
            task="transcribe",
            beam_size=1,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 700,
                "speech_pad_ms": 300,
            },
            condition_on_previous_text=False,
            initial_prompt=(
                "Conversation en français avec EPF-Bot, "
                "le robot assistant de l'EPF École d'ingénieurs. "
                "Mots importants : EPF, E P F, école d'ingénieurs, campus, "
                "formation, admissions, alternance, international, vie étudiante."
            ),
        )

        text_parts = [
            segment.text.strip()
            for segment in segments
            if segment.text and segment.text.strip()
        ]

        text = " ".join(text_parts).strip()

        if not text:
            print("🗣️   No speech detected.")
            return ""

        print(f"🗣️   [FR forcé] Transcribed: {text}")
        return text
