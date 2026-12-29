"""Chat with any OpenAI-compatible API (OpenAI, Gemini, Groq, OpenRouter, Ollama...)."""
from __future__ import annotations

import json
import re
from typing import Any

from runtime import AutomationError, need, request, secret


def chat(cfg: dict[str, Any], system: str, user: str, *, temperature: float = 0.3) -> str:
    base = str(need(cfg, "ai_base_url")).rstrip("/")
    res = request("POST", f"{base}/chat/completions", what="The AI provider", timeout=180,
                  headers={"Authorization": f"Bearer {secret('ai_api_key')}"},
                  json={"model": need(cfg, "ai_model"), "temperature": temperature,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    try:
        text = res.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise AutomationError("The AI provider sent an answer in an unexpected format") from exc
    if not text or not text.strip():
        raise AutomationError("The AI provider sent an empty answer")
    return text.strip()


def chat_json(cfg: dict[str, Any], system: str, user: str) -> Any:
    raw = chat(cfg, system + "\nAnswer with valid JSON only.", user, temperature=0)
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AutomationError("The AI provider did not return valid JSON. Try another model.") from exc


def chunks(text: str, size: int = 12000) -> list[str]:
    """Split on paragraph ends where possible, so long documents fit the model."""
    parts: list[str] = []
    while len(text) > size:
        cut = max(text.rfind("\n\n", 0, size), text.rfind(". ", 0, size))
        cut = cut + 1 if cut > size // 2 else size
        parts.append(text[:cut])
        text = text[cut:]
    return [p for p in [*parts, text] if p.strip()]
