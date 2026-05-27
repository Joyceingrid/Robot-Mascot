import os
import re

# ─────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────
CHEMIN_DONNEES = "epf_data.txt"
SEUIL_PERTINENCE = 1        # nombre minimum de mots-clés en commun pour retenir un passage
NB_PASSAGES_MAX = 3         # nombre max de passages retournés au robot

# ─────────────────────────────────────────
#  CHARGEMENT ET DÉCOUPAGE DES DONNÉES
# ─────────────────────────────────────────
def charger_donnees(chemin=CHEMIN_DONNEES):
    """Charge le fichier texte de l'école et le découpe en passages."""
    if not os.path.exists(chemin):
        raise FileNotFoundError(f"Fichier introuvable : {chemin}")

    with open(chemin, "r", encoding="utf-8") as f:
        contenu = f.read()

    # Découpe par sections (## titres) et sous-sections
    passages = []
    bloc_courant = ""
    titre_courant = ""

    for ligne in contenu.splitlines():
        if ligne.startswith("## "):
            if bloc_courant.strip():
                passages.append({
                    "titre": titre_courant,
                    "contenu": bloc_courant.strip()
                })
            titre_courant = ligne.strip("# ").strip()
            bloc_courant = ""
        elif ligne.startswith("### "):
            if bloc_courant.strip():
                passages.append({
                    "titre": titre_courant,
                    "contenu": bloc_courant.strip()
                })
            titre_courant = ligne.strip("# ").strip()
            bloc_courant = ""
        else:
            bloc_courant += ligne + "\n"

    if bloc_courant.strip():
        passages.append({
            "titre": titre_courant,
            "contenu": bloc_courant.strip()
        })

    return passages

# ─────────────────────────────────────────
#  RECHERCHE PAR MOTS-CLÉS (sans IA)
# ─────────────────────────────────────────
MOTS_VIDES = {
    "le", "la", "les", "de", "du", "des", "un", "une", "en", "et", "est",
    "à", "au", "aux", "je", "tu", "il", "elle", "on", "nous", "vous", "ils",
    "me", "te", "se", "que", "qui", "quoi", "où", "quand", "comment", "quel",
    "quelle", "quels", "quelles", "pour", "par", "sur", "sous", "avec", "sans",
    "dans", "ce", "cet", "cette", "ces", "mon", "ton", "son", "ma", "ta", "sa",
    "mes", "tes", "ses", "nos", "vos", "leur", "leurs", "plus", "moins", "très",
    "mais", "ou", "car", "donc", "ni", "or", "si", "ne", "pas", "non", "oui",
    "y", "en", "lui", "eux", "elles", "l", "d", "j", "n", "qu", "c", "m", "s"
}

def extraire_mots_cles(texte):
    """Extrait les mots significatifs d'une question."""
    mots = re.findall(r'\b\w+\b', texte.lower())
    return {m for m in mots if m not in MOTS_VIDES and len(m) > 2}

def rechercher_passages(question, passages, seuil=SEUIL_PERTINENCE, max_resultats=NB_PASSAGES_MAX):
    """Recherche les passages les plus pertinents pour une question donnée."""
    mots_cles = extraire_mots_cles(question)
    if not mots_cles:
        return []

    scores = []
    for passage in passages:
        texte_complet = (passage["titre"] + " " + passage["contenu"]).lower()
        mots_passage = set(re.findall(r'\b\w+\b', texte_complet))

        # Score = nombre de mots-clés trouvés dans le passage
        score = len(mots_cles & mots_passage)

        # Bonus si les mots-clés sont dans le titre
        mots_titre = set(re.findall(r'\b\w+\b', passage["titre"].lower()))
        bonus = len(mots_cles & mots_titre) * 2
        score += bonus

        if score >= seuil:
            scores.append((score, passage))

    # Tri par score décroissant
    scores.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scores[:max_resultats]]

# ─────────────────────────────────────────
#  INTERFACE PRINCIPALE DU RAG
# ─────────────────────────────────────────
def interroger_rag(question, passages):
    """
    Retourne le contexte pertinent trouvé dans la base EPF.
    Retourne None si rien de pertinent n'est trouvé.
    """
    resultats = rechercher_passages(question, passages)

    if not resultats:
        return None

    contexte = ""
    for r in resultats:
        contexte += f"[{r['titre']}]\n{r['contenu']}\n\n"

    return contexte.strip()

# ─────────────────────────────────────────
#  TEST EN MODE AUTONOME
# ─────────────────────────────────────────
def main():
    print("=" * 50)
    print("🔍  RAG EPF — Test de recherche")
    print("=" * 50)

    print("\n⏳ Chargement des données EPF...")
    passages = charger_donnees()
    print(f"✅ {len(passages)} passages chargés.\n")

    while True:
        try:
            question = input("❓ Pose une question sur l'EPF (Ctrl+C pour quitter) : ").strip()
        except KeyboardInterrupt:
            print("\n👋 Au revoir !")
            break

        if not question:
            continue

        contexte = interroger_rag(question, passages)

        if contexte:
            print(f"\n📚 Contexte trouvé :\n{contexte}\n")
        else:
            print("\n⚠️  Aucune information trouvée pour cette question.\n")

if __name__ == "__main__":
    main()