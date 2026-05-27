import sounddevice as sd
import numpy as np
import whisper

DUREE = 5
SAMPLE_RATE = 16000

def enregistrer_audio(duree=DUREE):
    print(f" Enregistrement ({duree}s)... Parle !")
    try:
        audio = sd.rec(int(duree * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                       channels=1, dtype="float32")
        sd.wait()
        print("Enregistrement terminé.")
        return audio.flatten()
    except KeyboardInterrupt:
        sd.stop()
        print("\n Annulé.")
        return None

def transcrire_avec_whisper(audio, model):
    result = model.transcribe(audio, language="fr", fp16=False)
    return result["text"]

def main():
    print("Chargement de Whisper...")
    model = whisper.load_model("base")

    while True:
        try:
            input("\n Appuie sur Entrée pour enregistrer (Ctrl+C pour quitter)...")
        except KeyboardInterrupt:
            print("\n Au revoir !")
            break

        audio = enregistrer_audio()
        if audio is None:
            continue

        texte = transcrire_avec_whisper(audio, model)
        print(f"\n Transcription : {texte}")

if __name__ == "__main__":
    main()