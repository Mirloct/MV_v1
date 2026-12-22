"""Optional wording by a small language model served on this machine. It never sees identities nor sets priority.

Inputs: the deterministic justification of one case; an OpenAI-compatible server on loopback (llama.cpp, Ollama).
Created: 2026-12-22

Any failure, unsupported number, verdict word or oversized text keeps the deterministic justification.
"""
from __future__ import annotations

import json
import re
import urllib.request
from urllib.parse import urlsplit

from src.triage_agent.local_guard import is_loopback

MAX_CHARS = 900
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_VERDICT = re.compile(r"fraud|culpab|delito|delict|crimin|il[ií]cit|lavado|corrup|robo|estaf", re.IGNORECASE)
_SYSTEM = ("Reescribe en español claro, en un máximo de tres frases, la justificación de por qué un analista debería "
           "revisar un caso. Usa solo los hechos y números del texto, sin añadir ninguno. No emitas veredictos.")


class NarrationRejected(ValueError):
    """The model's text did not pass a guardrail."""


def check_text(text: str, source: str) -> str:
    """The text itself when every guardrail passes."""
    clean = " ".join(str(text).split())
    if not clean or len(clean) > MAX_CHARS:
        raise NarrationRejected("empty_or_too_long")
    if _VERDICT.search(clean):
        raise NarrationRejected("verdict_word")
    if set(_NUMBER.findall(clean)) - set(_NUMBER.findall(source)):
        raise NarrationRejected("number_not_in_evidence")
    return clean


class LocalNarrator:
    def __init__(self, url: str, model: str, timeout: float = 120.0):
        parts = urlsplit(url)
        if parts.scheme != "http" or not is_loopback(parts.hostname or ""):
            raise ValueError("the narrator must be an http:// address on this machine (127.0.0.1, ::1 or localhost)")
        if "cloud" in model.lower():
            raise ValueError(f"model {model!r} runs in the provider's cloud; choose a downloaded model")
        self.url, self.model, self.timeout = url.rstrip("/") + "/v1/chat/completions", model, timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy

    def _ask(self, source: str) -> str:
        body = {"model": self.model, "temperature": 0, "seed": 0, "max_tokens": 400,
                "messages": [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": source}]}
        request = urllib.request.Request(self.url, json.dumps(body).encode("utf-8"),
                                         {"Content-Type": "application/json"})
        with self._opener.open(request, timeout=self.timeout) as reply:
            return json.load(reply)["choices"][0]["message"]["content"]

    def rewrite(self, source: str) -> tuple[str, str]:
        """``(text, status)``: the model's wording, or ``source`` with the reason it was kept."""
        try:
            return check_text(self._ask(source), source), "model"
        except NarrationRejected as error:
            return source, f"rejected:{error}"
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            return source, f"unavailable:{type(error).__name__}"
