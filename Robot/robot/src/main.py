"""
main.py — CLI entry point for EPF Robot Assistant.

Commands:
    python -m src.main ingest              Ingest documents into the vector DB
    python -m src.main chat                Interactive text chat
    python -m src.main voice               Voice mode: STT → RAG → TTS
    python -m src.main voice --wake-word   Voice mode with wake word detection
    python -m src.main check               System health check
"""

from __future__ import annotations

import argparse
import sys
import json  # Essentiel pour décoder la réponse du LLM !
from pathlib import Path
import time  # Pour gérer les pauses (time.sleep)

try:
    import serial
except ImportError:
    serial = None

PORT_SERIE = 'COM3' 
BAUD_RATE = 9600 
esp_connection = None

def envoyer_emotion_esp(emotion_texte: str) -> None:
    """Traduit l'émotion en lettre brute et l'envoie à l'ESP"""
    global esp_connection
    
    dictionnaire_emotions = {
        "veille": "V",
        "reflexion": "R",
        "cool": "S",
        "mechant": "M",
        "incomprehension": "I"
    }
    
    emotion_cle = emotion_texte.lower().strip()
    code_lettre = dictionnaire_emotions.get(emotion_cle, "V")
    
    if esp_connection and esp_connection.is_open:
        try:
            esp_connection.write(code_lettre.encode())
            print(f"[LIAISON ESP] Code '{code_lettre}' envoyé pour '{emotion_texte.upper()}'")
        except Exception as e:
            print(f"[LIAISON ESP] Erreur d'envoi : {e}")
    else:
        print(f"[SIMULATION ESP] Code virtuel '{code_lettre}' pour '{emotion_texte.upper()}'")

# ─────────────────────────────────────────────────────────────────────────────
# Voice text normalization
# ─────────────────────────────────────────────────────────────────────────────

def normalize_voice_text(text: str) -> str:
    """
    Corrige les erreurs fréquentes de transcription vocale en français.
    Évite de transformer l'EPF en l'EEPF.
    """
    if not text:
        return ""

    normalized = text.strip()

    replacements = {
        "l'UPF": "l'EPF", "l’UPF": "l’EPF", "L'UPF": "L'EPF", "L’UPF": "L’EPF",
        "l'IPF": "l'EPF", "l’IPF": "l’EPF", "L'IPF": "L'EPF", "L’IPF": "L’EPF",
        "l'E P F": "l'EPF", "l’E P F": "l’EPF", "L'E P F": "L'EPF", "L’E P F": "L’EPF",
        "l'EEPF": "l'EPF", "l’EEPF": "l’EPF", "L'EEPF": "L'EPF", "L’EEPF": "L’EPF",
        "le PF": "l'EPF", "la PF": "l'EPF", "Le PF": "L'EPF", "La PF": "L'EPF",
        "le BF": "l'EPF", "la BF": "l'EPF", "Le BF": "L'EPF", "La BF": "L'EPF",
        "à le EPF": "à l'EPF", "de le EPF": "de l'EPF", "sur le EPF": "sur l'EPF",
        "à l EPF": "à l'EPF", "de l EPF": "de l'EPF", "sur l EPF": "sur l'EPF",
        "UPF": "EPF", "U P F": "EPF", "IPF": "EPF", "E P F": "EPF", "EEPF": "EPF",
    }

    for wrong in sorted(replacements.keys(), key=len, reverse=True):
        normalized = normalized.replace(wrong, replacements[wrong])

    return normalized


def _clean_intent_text(text: str) -> str:
    cleaned = text.lower().strip()
    for char in [".", "!", "?", ",", ";", ":"]:
        cleaned = cleaned.replace(char, "")
    cleaned = cleaned.replace("’", "'")
    return " ".join(cleaned.split())


def is_goodbye(text: str) -> bool:
    cleaned = _clean_intent_text(text)
    goodbye_phrases = {
        "au revoir", "aurevoir", "à bientôt", "a bientôt", "bonne journée", 
        "bonne journee", "bonne soirée", "bonne soiree", "bye", "goodbye", 
        "ciao", "à plus", "a plus", "on arrête", "on arrete", "stop", "quitter", "fin"
    }
    return cleaned in goodbye_phrases


def is_thanks(text: str) -> bool:
    cleaned = _clean_intent_text(text)
    thanks_phrases = {
        "merci", "merci beaucoup", "super merci", "ok merci", 
        "d'accord merci", "c'est bon merci", "parfait merci"
    }
    return cleaned in thanks_phrases

# ─────────────────────────────────────────────────────────────────────────────
# Command handlers
# ─────────────────────────────────────────────────────────────────────────────

def cmd_ingest(args: argparse.Namespace) -> None:
    from src.rag.ingest import ingest_documents
    from src.config import DOCUMENTS_DIR

    docs_dir = Path(args.docs_dir) if args.docs_dir else DOCUMENTS_DIR
    docs_dir.mkdir(parents=True, exist_ok=True)

    _banner("Document Ingestion")
    count = ingest_documents(documents_dir=docs_dir)

    if count > 0:
        print(f"✅ {count} chunks are now ready for retrieval.\n")
    else:
        print("❌ Ingestion produced no chunks — check your documents.\n")
        sys.exit(1)


def cmd_chat(args: argparse.Namespace) -> None:
    from src.assistant_core import EPFRobotAssistant
    from src.config import LLM_STREAM

    _banner("Chat Mode — text only")
    print("  Commandes : 'exit' pour quitter | 'reset' pour effacer l'historique\n")

    assistant = EPFRobotAssistant()

    while True:
        try:
            user_input = input("🧑 Vous : ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Au revoir !\n")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit", "bye", "au revoir", "q"}:
            print("👋 Au revoir !\n")
            break

        if user_input.lower() in {"reset", "clear"}:
            assistant.reset_history()
            print("🔄 Historique effacé.\n")
            continue

        print("\n🤖 EPF-Bot : ", end="", flush=True)
        reply = assistant.answer(user_input)

        if not LLM_STREAM:
            print(reply)
        print()


def cmd_voice(args: argparse.Namespace) -> None:
    global esp_connection 
    
    from src.assistant_core import EPFRobotAssistant
    from src.audio.recorder import record_until_silence
    from src.audio.stt import SpeechToText
    from src.audio.tts import TextToSpeech
    from src.config import LLM_STREAM

    _banner("Mode vocal")

    # Initialisation matérielle
    if serial is not None:
        try:
            print(f"🔌 Connexion en cours à l'ESP sur {PORT_SERIE}...")
            esp_connection = serial.Serial(PORT_SERIE, BAUD_RATE, timeout=1)
            time.sleep(2)
            print(f"✅ Connecté avec succès à l'ESP sur {PORT_SERIE}")
        except Exception as e:
            print(f"⚠️ Mode simulation (pas d'ESP) : {e}")
            esp_connection = None
    else:
        print("⚠️ Le module 'pyserial' n'est pas installé. Mode simulation activé.\n")

    assistant = EPFRobotAssistant()
    stt = SpeechToText()
    tts = TextToSpeech(rate=135, volume=1.0)

    print("🎙️ Appuie sur Entrée pour parler (q pour quitter).")

    while True:
        envoyer_emotion_esp("veille")
        command = input("🎙️ Entrée = parler | q = quitter : ").strip().lower()

        if command in {"q", "quit", "exit"}:
            break

        print("\n🎙️ Parlez maintenant...")
        audio = record_until_silence()
        
        envoyer_emotion_esp("reflexion")
        text = stt.transcribe(audio)
        text = normalize_voice_text(text)

        if not text or not text.strip():
            continue

        print(f"\n🧑 Question reconnue : {text}")

        # Intention simple
        if is_goodbye(text) or is_thanks(text):
            reply = "Au revoir et bonne journée !" if is_goodbye(text) else "Avec plaisir !"
            envoyer_emotion_esp("cool")
            print(f"🤖 EPF-Bot dit : {reply}")
            tts.speak(reply)
            continue

        # Réponse LLM
        print("🧠 EPF-Bot prépare sa réponse...")
        reply = assistant.answer(text)

        # --- NETTOYAGE ULTRA-ROBUSTE ---
        emotion_finale = "cool"
        texte_propre = reply

        try:
            # On cherche le bloc entre les premières et dernières accolades
            start_idx = reply.find("{")
            end_idx = reply.rfind("}")

            if start_idx != -1 and end_idx != -1:
                json_str = reply[start_idx:end_idx+1]
                data = json.loads(json_str)
                
                emotion_finale = data.get("emotion", "cool")
                texte_propre = data.get("text", reply)
                print(f"✨ Nettoyage réussi : Emotion='{emotion_finale}'")
            else:
                print("⚠️ Aucun JSON trouvé dans la réponse du LLM.")
        except Exception as e:
            print(f"❌ Erreur lors du nettoyage JSON : {e}")

        # --- ACTION DU ROBOT ---
        envoyer_emotion_esp(emotion_finale)
        print(f"🤖 EPF-Bot dit : {texte_propre}")
        tts.speak(texte_propre)
        print("✅ Réponse terminée.\n")

    if esp_connection and esp_connection.is_open:
        esp_connection.close()
        print("[LIAISON ESP] Connexion série fermée proprement.")


def cmd_check(args: argparse.Namespace) -> None:
    from src.llm.lmstudio_client import LMStudioClient
    from src.rag.retriever import EPFRetriever
    from src.config import (
        LM_STUDIO_BASE_URL, DOCUMENTS_DIR, VECTOR_DB_DIR, 
        EMBEDDING_MODEL, WHISPER_MODEL_SIZE
    )

    _banner("System Check")
    _check_item("LM Studio", f"at {LM_STUDIO_BASE_URL}", LMStudioClient().is_available())
    
    n_docs = len(list(DOCUMENTS_DIR.glob("*"))) if DOCUMENTS_DIR.exists() else 0
    _check_item("Documents directory", f"{DOCUMENTS_DIR} ({n_docs} file(s))", DOCUMENTS_DIR.exists() and n_docs > 0)
    _check_item("Vector DB / ChromaDB", str(VECTOR_DB_DIR), EPFRetriever().is_ready())

    try:
        import faster_whisper
        whisper_ok = True
    except ImportError:
        whisper_ok = False
    _check_item("faster-whisper / STT", f"model size: {WHISPER_MODEL_SIZE}", whisper_ok, optional=True)

    try:
        import pyttsx3
        tts_ok = True
    except ImportError:
        tts_ok = False
    _check_item("pyttsx3 / TTS", "local Windows text-to-speech", tts_ok, optional=True)

    print()

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _banner(title: str) -> None:
    line = "═" * 58
    print(f"\n{line}")
    print(f"  EPF Robot Assistant — {title}")
    print(f"{line}\n")


def _check_item(name: str, detail: str, ok: bool, fail_hint: str = "", optional: bool = False) -> None:
    icon = "✅" if ok else ("⚠️" if optional else "❌")
    print(f"  {icon} {name}")
    print(f"      {detail}")
    if not ok and fail_hint:
        print(f"      → {fail_hint}")
    print()

# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="epf-robot",
        description="EPF Robot Assistant — local AI assistant for EPF École d'ingénieurs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index documents into the vector DB")
    p_ingest.add_argument("--docs-dir", metavar="PATH", help="Custom documents directory")
    p_ingest.set_defaults(func=cmd_ingest)

    p_chat = sub.add_parser("chat", help="Interactive text chat mode")
    p_chat.set_defaults(func=cmd_chat)

    p_voice = sub.add_parser("voice", help="Voice mode: STT → RAG → TTS")
    p_voice.add_argument("--wake-word", action="store_true", help="Enable wake word detection")
    p_voice.set_defaults(func=cmd_voice)

    p_check = sub.add_parser("check", help="Print a system health report")
    p_check.set_defaults(func=cmd_check)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()