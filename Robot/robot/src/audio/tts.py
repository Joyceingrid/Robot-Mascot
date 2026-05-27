"""
tts.py — Text-to-speech local simple avec pyttsx3.

Version Windows simple pour tester le mode vocal sans Piper.
"""

from __future__ import annotations

import re

import pyttsx3


class TextToSpeech:
    """
    Lit une réponse à voix haute avec le moteur vocal installé sur l'ordinateur.

    NOTE Windows / SAPI5 :
    pyttsx3 a un bug connu sur Windows : après le premier runAndWait(),
    le moteur SAPI5 entre dans un état bloqué et les appels suivants sont
    silencieux. Le contournement fiable est de recréer le moteur à chaque
    appel speak(). On garde donc rate, volume et voice_id comme attributs
    simples et on reconstruit l'engine à la volée.
    """

    def __init__(self, rate: int = 165, volume: float = 1.0) -> None:
        self._rate   = rate
        self._volume = volume
        self._voice_id: str | None = None

        # On crée l'engine une seule fois ici pour détecter la voix française,
        # puis on le détruit — il sera recréé dans chaque speak().
        _init_engine = pyttsx3.init()
        self._voice_id = self._detect_french_voice(_init_engine)
        _init_engine.stop()

    # ── Voix ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _detect_french_voice(engine: pyttsx3.Engine) -> str | None:
        """Cherche une voix française parmi celles installées sur le système."""
        voices = engine.getProperty("voices")

        french_keywords = [
            "french", "français", "france", "fr-fr",
            "hortense", "paul", "julie", "denise", "henri",
        ]

        for voice in voices:
            voice_info = " ".join([
                str(getattr(voice, "name",      "")),
                str(getattr(voice, "id",        "")),
                str(getattr(voice, "languages", "")),
            ]).lower()

            if any(kw in voice_info for kw in french_keywords):
                print(f"🔊 Voix française trouvée : {voice.name}")
                return voice.id

        print("⚠️  Aucune voix française détectée. Voix système par défaut utilisée.")
        return None

    # ── Nettoyage du texte ────────────────────────────────────────────────────

    @staticmethod
    def _clean_text_for_speech(text: str) -> str:
        """Supprime le Markdown et normalise les espaces."""
        cleaned = text.strip()
        cleaned = cleaned.replace("**", "")
        cleaned = cleaned.replace("*",  "")
        cleaned = cleaned.replace("#",  "")
        cleaned = cleaned.replace("•",  "")
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned

    # ── Lecture ───────────────────────────────────────────────────────────────

    def speak(self, text: str) -> None:
        """
        Synthétise et lit *text* à voix haute.

        Un nouvel engine pyttsx3 est créé à chaque appel pour contourner
        le bug SAPI5/Windows où runAndWait() bloque les appels suivants.
        """
        if not text or not text.strip():
            return

        cleaned = self._clean_text_for_speech(text)

        # Recréer l'engine à chaque fois — c'est le seul contournement fiable
        # sur Windows avec SAPI5.
        engine = pyttsx3.init()
        engine.setProperty("rate",   self._rate)
        engine.setProperty("volume", self._volume)
        if self._voice_id:
            engine.setProperty("voice", self._voice_id)

        print("\n🔈 Lecture vocale...")
        engine.say(cleaned)
        engine.runAndWait()
        engine.stop()   # libère explicitement les ressources COM