"""
assistant_core.py — The brain of EPF Robot Assistant.

EPFRobotAssistant.answer(question) runs the full pipeline:
    1. Check tool registry  →  return immediately for simple queries (time, etc.)
    2. Retrieve context     →  ChromaDB cosine-similarity search
    3. Build prompt         →  system prompt + context + history + question
    4. Call LLM             →  LM Studio / Llama 3
    5. Update history       →  keep a sliding window of past turns
"""

from __future__ import annotations

from typing import List, Dict, Optional

from src.llm.lmstudio_client import LMStudioClient
from src.llm.prompt_builder   import build_rag_messages
from src.rag.retriever        import EPFRetriever
from src.tools.basic_tools    import ToolRegistry


# Maximum number of past turns stored in the sliding history window.
# Each "turn" = 1 user message + 1 assistant message = 2 entries.
MAX_HISTORY_TURNS = 10


class EPFRobotAssistant:
    """
    High-level assistant interface.

    Usage (text mode):
        assistant = EPFRobotAssistant()
        reply = assistant.answer("What campus does EPF have?")
        print(reply)

    Usage (voice mode):
        # Same API — the caller handles STT/TTS around it.
        reply = assistant.answer(transcribed_text)
    """

    def __init__(self) -> None:
        self.llm       = LMStudioClient()
        self.retriever = EPFRetriever()
        self.tools     = ToolRegistry()

        # Conversation history — list of {role, content} dicts.
        # Only the user's raw question (no context) and the assistant's answer
        # are stored here, keeping the history compact.
        self._history: List[Dict[str, str]] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def answer(self, question: str, use_history: bool = True) -> str:
        """
        Process *question* through the full RAG + LLM pipeline.

        Args:
            question:    The user's input (text).
            use_history: If True, inject the recent conversation into the prompt.

        Returns:
            The assistant's reply as a plain string.
        """

        # ── Step 1: Tool dispatch (fast path) ─────────────────────────────
        tool_reply = self.tools.try_dispatch(question)
        if tool_reply is not None:
            # Tool replies are not added to history (they are stateless).
            return tool_reply

        # ── Step 2: Retrieve context ──────────────────────────────────────
        try:
            context_chunks = self.retriever.retrieve(question)
        except RuntimeError as exc:
            return str(exc)

        # ── Step 3: Build prompt ──────────────────────────────────────────
        history = self._history if use_history else None
        messages = build_rag_messages(
            user_question=question,
            context_chunks=context_chunks,
            chat_history=history,
        )

        # ── Step 4: Call LLM ──────────────────────────────────────────────
        try:
            reply = self.llm.chat(messages)
        except ConnectionError as exc:
            return str(exc)

        # ── Step 5: Update history ────────────────────────────────────────
        if use_history:
            self._history.append({"role": "user",      "content": question})
            self._history.append({"role": "assistant", "content": reply})
            # Trim to the last MAX_HISTORY_TURNS turns (× 2 messages each)
            max_entries = MAX_HISTORY_TURNS * 2
            if len(self._history) > max_entries:
                self._history = self._history[-max_entries:]

        return reply

    def reset_history(self) -> None:
        """Clear the conversation history."""
        self._history.clear()

    @property
    def history(self) -> List[Dict[str, str]]:
        """Read-only view of the current conversation history."""
        return list(self._history)

    def health_check(self) -> Dict[str, bool]:
        """Return a dict of component availability flags."""
        return {
            "lm_studio":  self.llm.is_available(),
            "vector_db":  self.retriever.is_ready(),
        }
