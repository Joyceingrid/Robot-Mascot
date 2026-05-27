"""
prompt_builder.py — Assembles the messages list that is sent to the LLM.

The messages follow the OpenAI chat format:
    [
        {"role": "system",    "content": "..."},
        {"role": "user",      "content": "..."},
        {"role": "assistant", "content": "..."},
        ...
        {"role": "user",      "content": "<contexte_epf>...</contexte_epf><question>...</question>"},
    ]
"""

from __future__ import annotations

from typing import Dict, List, Optional

from src.config import SYSTEM_PROMPT


def _is_greeting_or_politeness(user_question: str) -> bool:
    """
    Detects simple greetings / thanks / goodbye messages.
    Used only to reinforce non-repetitive greeting behavior.
    """
    question = user_question.lower().strip()

    greeting_words = {
        "bonjour",
        "salut",
        "coucou",
        "bonsoir",
        "hello",
        "hi",
        "merci",
        "merci beaucoup",
        "au revoir",
        "bye",
        "à bientôt",
        "a bientôt",
    }

    return question in greeting_words


def build_rag_messages(
    user_question: str,
    context_chunks: List[str],
    system_prompt: str = SYSTEM_PROMPT,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """
    Build the full messages list for a RAG-augmented LLM call.

    Args:
        user_question: The raw question from the user.
        context_chunks: Relevant passages retrieved from the vector DB.
        system_prompt: The system instruction, defaults to EPF-Bot persona.
        chat_history: Previous turns as a list of {role, content} dicts.

    Returns:
        A list of message dicts ready to pass to LMStudioClient.chat().
    """

    # ── 1. Build the EPF context block ───────────────────────────────────────
    if context_chunks:
        joined_context = "\n\n---\n\n".join(
            chunk.strip()
            for chunk in context_chunks
            if chunk and chunk.strip()
        )

        context_block = f"""
<contexte_epf>
Les passages suivants proviennent de la base documentaire EPF disponible.
Ils sont la source principale pour répondre à la question de l'utilisateur.

Attention importante :
- Ici, EPF désigne toujours EPF École d'ingénieurs.
- EPF ne désigne jamais l'École des Ponts et Chaussées.
- Ne confonds jamais EPF avec l'École des Ponts.

{joined_context}
</contexte_epf>
""".strip()

    else:
        context_block = """
<contexte_epf>
Aucun passage pertinent n'a été trouvé dans la base documentaire EPF pour cette question.

Attention importante :
- Ici, EPF désigne toujours EPF École d'ingénieurs.
- EPF ne désigne jamais l'École des Ponts et Chaussées.
- Ne confonds jamais EPF avec l'École des Ponts.
</contexte_epf>
""".strip()

    is_greeting = _is_greeting_or_politeness(user_question)

    if is_greeting:
        greeting_rule = """
La question de l'utilisateur est une salutation, un remerciement ou un au revoir.
Réponds simplement, chaleureusement et brièvement.
""".strip()
    else:
        greeting_rule = """
La question de l'utilisateur est une demande d'information.
Ne commence pas par "Bonjour".
Ne commence pas par une salutation.
Réponds directement à la question.
""".strip()

    # ── 2. Build the final user turn ─────────────────────────────────────────
    user_turn = f"""
{context_block}

<question>
{user_question}
</question>

<consignes_obligatoires>
LANGUE :
- Réponds toujours en français.
- Même si la question contient de l'anglais ou une erreur de transcription, réponds en français.

IDENTITÉ DE L'EPF :
- EPF désigne toujours EPF École d'ingénieurs.
- Ne dis jamais que l'EPF est l'École des Ponts et Chaussées.
- Ne dis jamais "École des Ponts".
- Si tu présentes l'EPF, dis que c'est une école d'ingénieurs généraliste.

SALUTATION :
- {greeting_rule}
- Ne répète jamais "Bonjour" à chaque réponse.
- Ne commence jamais une réponse informative par "Bonjour".
- Ne commence jamais par "Selon le contexte".

UTILISATION DES INFORMATIONS :
- Utilise uniquement le contexte EPF pour les faits concernant l'EPF.
- Si l'information demandée n'est pas présente dans le contexte EPF, dis clairement : "Je n'ai pas cette information dans mes documents actuels."
- Si l'information est partielle, dis que tu peux donner seulement les éléments disponibles.
- Ne crée jamais de dates, horaires, frais, lieux, règles, noms, chiffres, classements, contacts ou procédures.
- Ne prétends jamais avoir consulté Internet.
- Ne dis jamais que tu as trouvé une information en ligne.
- Si l'utilisateur demande une information récente ou officielle, conseille de vérifier sur le site officiel de l'EPF ou auprès de l'administration.

STYLE :
- Réponds avec une réponse complète, claire et utile.
- Pour une question simple, réponds brièvement.
- Pour une question générale sur l'EPF, donne une réponse structurée en 1 à 4 phrases si le contexte contient assez d'informations.
- Pour une question sur les formations, campus, admissions, alternance, international ou vie étudiante, présente les points importants de façon organisée.
- Réponds de façon naturelle, claire et adaptée à une lecture vocale.
- Évite les très longs paragraphes : préfère plusieurs phrases courtes.
- Ne parle pas du contexte, des documents, du RAG, des chunks, des embeddings ou de la base vectorielle, sauf si l'utilisateur demande comment tu fonctionnes.
</consignes_obligatoires>
""".strip()

    # ── 3. Assemble messages ─────────────────────────────────────────────────
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt.strip()}
    ]

    if chat_history:
        messages.extend(chat_history)

    messages.append(
        {"role": "user", "content": user_turn}
    )

    return messages