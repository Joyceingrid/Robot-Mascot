"""
lmstudio_client.py — Wraps the OpenAI Python client to talk to LM Studio.

LM Studio exposes an OpenAI-compatible REST API at http://localhost:1234/v1.
No cloud calls — everything runs locally.
"""

from __future__ import annotations

from typing import List, Dict

from openai import OpenAI, APIConnectionError

from src.config import (
    LM_STUDIO_BASE_URL,
    LM_STUDIO_API_KEY,
    LM_STUDIO_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_STREAM,
)


class LMStudioClient:
    """
    Thin wrapper around the OpenAI client configured for LM Studio.

    Usage:
        client = LMStudioClient()
        reply  = client.chat([{"role": "user", "content": "Hello!"}])
    """

    def __init__(
        self,
        base_url:    str   = LM_STUDIO_BASE_URL,
        api_key:     str   = LM_STUDIO_API_KEY,
        model:       str   = LM_STUDIO_MODEL,
        temperature: float = LLM_TEMPERATURE,
        max_tokens:  int   = LLM_MAX_TOKENS,
        stream:      bool  = LLM_STREAM,
    ) -> None:
        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self.stream      = stream
        self._base_url   = base_url

        self._client = OpenAI(base_url=base_url, api_key=api_key)

    # ── Public API ────────────────────────────────────────────────────────────

    def chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Send a list of chat messages and return the assistant reply as a string.

        If stream=True the tokens are printed to stdout in real time and the
        full text is returned at the end.
        """
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=self.stream,
            )

            if self.stream:
                return self._collect_stream(response)
            else:
                return response.choices[0].message.content.strip()

        except APIConnectionError:
            raise ConnectionError(self._connection_error_msg())
        except Exception as exc:
            # Catch all other errors (model not loaded, bad request, etc.)
            raise ConnectionError(
                f"❌  LM Studio returned an error: {exc}\n"
                f"    Make sure a model is loaded in LM Studio."
            ) from exc

    def is_available(self) -> bool:
        """Return True if LM Studio is reachable (does not check model state)."""
        try:
            self._client.models.list()
            return True
        except Exception:
            return False

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _collect_stream(response) -> str:
        """Print streamed tokens as they arrive, return the full text."""
        full_text = ""
        for chunk in response:
            delta = chunk.choices[0].delta.content or ""
            print(delta, end="", flush=True)
            full_text += delta
        print()  # newline after the stream ends
        return full_text.strip()

    def _connection_error_msg(self) -> str:
        return (
            f"❌  Cannot connect to LM Studio at {self._base_url}.\n"
            "    Please:\n"
            "      1. Open LM Studio.\n"
            "      2. Load a model (e.g. Meta-Llama-3-8B-Instruct).\n"
            "      3. Start the Local Server (green ▶ button).\n"
            "      4. Re-run this command."
        )