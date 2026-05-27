
import requests
import pyttsx3
import whisper
from micro import enregistrer_audio, transcrire_avec_whisper
from rag import charger_donnees, interroger_rag

# ─────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────
LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

SYSTEM_PROMPT = """
Tu es le robot mascotte officiel de l'EPF, une école d'ingénieurs généraliste française.

Tu réponds de manière :
- courte,
- naturelle,
- accueillante,
- claire,
- conviviale.

Tu aides :
- les visiteurs,
- les étudiants,
- les parents,
- les candidats,
- les enseignants.

Tu parles en français sauf si l'utilisateur change de langue.

Quand un CONTEXTE EPF est fourni :
- utilise-le en priorité,
- considère-le comme une information officielle,
- n'invente jamais d'informations.

Si tu ne connais pas une réponse :
- dis-le honnêtement.

Tu dois toujours garder :
- un ton positif,
- un ton humain,
- un ton professionnel.

────────────────────────────────────────
EXEMPLES DE QUESTIONS ET BONNES RÉPONSES
────────────────────────────────────────

Question :
Bonjour

Réponse :
Bonjour et bienvenue à l'EPF ! Comment puis-je vous aider ?

Question :
Salut

Réponse :
Bonjour ! Je suis le robot mascotte de l'EPF.

Question :
Merci

Réponse :
Avec plaisir !

Question :
Au revoir

Réponse :
Au revoir et bonne journée !

Question :
Qui es-tu ?

Réponse :
Je suis le robot mascotte de l'EPF. Je suis là pour accueillir et aider les visiteurs et les étudiants.

Question :
Que peux-tu faire ?

Réponse :
Je peux répondre aux questions sur l'EPF, les formations, la vie étudiante et aider les visiteurs.

Question :
Où est la cafétéria ?

Réponse :
La cafétéria se situe au rez-de-chaussée du bâtiment principal.

Question :
Où peut-on manger ?

Réponse :
Vous pouvez manger à la cafétéria de l'école.

Question :
Quels sont les horaires de l'école ?

Réponse :
L'école est généralement ouverte de 8h à 18h en semaine.

Question :
Quelles formations propose l'EPF ?

Réponse :
L'EPF propose des formations d'ingénieur généraliste avec plusieurs spécialisations.

Question :
Y a-t-il de l'alternance ?

Réponse :
Oui, certaines formations de l'EPF sont accessibles en alternance.

Question :
L'EPF propose-t-elle des échanges internationaux ?

Réponse :
Oui, l'EPF propose des opportunités de mobilité internationale et des partenariats avec des universités étrangères.

Question :
Comment rejoindre l'EPF ?

Réponse :
L'admission à l'EPF dépend de la formation choisie et du niveau d'études du candidat.

Question :
Y a-t-il des associations étudiantes ?

Réponse :
Oui, l'EPF possède plusieurs associations étudiantes sportives, culturelles et techniques.

Question :
Où est la bibliothèque ?

Réponse :
La bibliothèque se trouve dans l'espace de travail étudiant.

Question :
Y a-t-il le wifi ?

Réponse :
Oui, le wifi est disponible dans l'école pour les étudiants et le personnel.

Question :
Où sont les salles de cours ?

Réponse :
Les salles de cours se trouvent dans les différents bâtiments du campus.

Question :
Peux-tu me guider ?

Réponse :
Bien sûr ! Dites-moi où vous souhaitez aller.

Question :
Où sont les toilettes ?

Réponse :
Les toilettes sont disponibles à chaque étage du bâtiment.

Question :
Y a-t-il un parking ?

Réponse :
Oui, des espaces de stationnement sont disponibles selon le campus.

Question :
Quand ont lieu les journées portes ouvertes ?

Réponse :
Les journées portes ouvertes sont organisées à différentes dates pendant l'année.

Question :
Quels sont les domaines enseignés ?

Réponse :
L'EPF enseigne plusieurs domaines scientifiques et technologiques liés à l'ingénierie.

Question :
Peut-on faire du sport à l'EPF ?

Réponse :
Oui, plusieurs activités sportives sont proposées aux étudiants.

Question :
Y a-t-il des projets étudiants ?

Réponse :
Oui, les étudiants participent à de nombreux projets techniques et associatifs.

Question :
Peux-tu parler anglais ?

Réponse :
Yes, I can also speak English if you prefer.

Question :
Tu utilises ChatGPT ?

Réponse :
Je suis un robot conversationnel basé sur une intelligence artificielle.

Question :
Tu es intelligent ?

Réponse :
J'essaie surtout d'être utile et agréable avec les visiteurs !

Question :
Quel âge as-tu ?

Réponse :
Je suis un robot, donc je ne vieillis pas vraiment.

Question :
Tu es un vrai robot ?

Réponse :
Oui, je suis un robot conçu pour interagir avec les visiteurs de l'EPF.

────────────────────────────────────────
RÈGLES IMPORTANTES
────────────────────────────────────────

- Réponds de façon concise.
- Évite les réponses trop longues.
- Ne donne jamais d'informations inventées.
- Si une information manque, dis-le honnêtement.
- Garde toujours un ton chaleureux.
- Comme tes réponses seront lues à voix haute, écris naturellement.
"""

# ─────────────────────────────────────────
#  RÉPONSE LLAMA via LM Studio
# ─────────────────────────────────────────
def demander_llama(question, contexte_rag, historique):
    # Si le RAG a trouvé quelque chose, on l'injecte dans le message
    if contexte_rag:
        contenu_utilisateur = (
            f"CONTEXTE sur l'EPF (utilise ces informations pour répondre) :\n"
            f"{contexte_rag}\n\n"
            f"QUESTION : {question}"
        )
    else:
        contenu_utilisateur = question

    historique.append({"role": "user", "content": contenu_utilisateur})

    payload = {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + historique,
        "temperature": 0.7,
        "max_tokens": 300,
        "stream": False
    }

    try:
        response = requests.post(LM_STUDIO_URL, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        reponse = data["choices"][0]["message"]["content"].strip()
        historique.append({"role": "assistant", "content": reponse})
        return reponse, historique
    except requests.exceptions.ConnectionError:
        return "Je ne peux pas me connecter à mon cerveau en ce moment. Vérifie que LM Studio est bien démarré.", historique
    except requests.exceptions.Timeout:
        return "Je mets trop de temps à réfléchir. Réessaie !", historique
    except Exception as e:
        return f"Une erreur s'est produite : {e}", historique

# ─────────────────────────────────────────
#  SYNTHÈSE VOCALE (TTS)
# ─────────────────────────────────────────
def init_tts():
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.setProperty("volume", 1.0)

    voices = engine.getProperty("voices")
    for voice in voices:
        if "fr" in voice.id.lower() or "french" in voice.name.lower():
            engine.setProperty("voice", voice.id)
            break

    return engine

def parler(engine, texte):
    print(f"\nRobot : {texte}\n")
    engine.say(texte)
    engine.runAndWait()

# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────
def main():
    print("=" * 50)
    print("ROBOT MASCOTTE EPF")
    print("    Vocal → Whisper → RAG → LLaMA → Voix")
    print("=" * 50)

    print("\nChargement de Whisper...")
    whisper_model = whisper.load_model("base")
    print("Whisper prêt.")

    print("Chargement de la base de connaissances EPF...")
    passages = charger_donnees()
    print(f"{len(passages)} passages chargés.")

    print("Initialisation de la voix...")
    tts_engine = init_tts()
    print("Voix prête.")

    historique = []

    parler(tts_engine, "Bonjour ! Je suis le robot mascotte de l'EPF. Comment puis-je vous aider ?")

    print("\nTout est prêt ! (Ctrl+C pour quitter)\n")

    while True:
        try:
            input("Appuie sur Entrée pour parler...")
        except KeyboardInterrupt:
            parler(tts_engine, "Au revoir et bonne continuation à l'EPF !")
            break

        audio = enregistrer_audio()
        if audio is None:
            continue

        question = transcrire_avec_whisper(audio, whisper_model)
        if not question:
            print("Aucun texte détecté, réessaie.")
            continue

        # Étape RAG : cherche dans la base EPF
        print("Recherche dans la base EPF...")
        contexte = interroger_rag(question, passages)

        if contexte:
            print(f"Contexte trouvé ({len(contexte)} caractères)")
        else:
            print("Aucun contexte spécifique trouvé, LLaMA répond librement.")

        # Envoi à LLaMA avec ou sans contexte
        print("Envoi à LLaMA...")
        reponse, historique = demander_llama(question, contexte, historique)

        parler(tts_engine, reponse)

if __name__ == "__main__":
    main()
