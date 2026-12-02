"""Small client for a free hosted LLM (Groq or Google Gemini), keys read from .env.

Used for: labelling suggestions, narrative titles/summaries, and the RAG chatbot.
"""

import json
import os
import re
import time

import requests
from dotenv import load_dotenv

from src.utils.helpers import ROOT

load_dotenv(ROOT / ".env")


def available() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY"))


def model_name() -> str:
    if os.getenv("GROQ_API_KEY"):
        return "groq/" + os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    if os.getenv("GEMINI_API_KEY"):
        return "gemini/" + os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return "none"


def _groq(system: str, user: str, temperature: float) -> str:
    body = {"model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", json=body, timeout=120,
                      headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def _gemini(system: str, user: str, temperature: float) -> str:
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature}}
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                      json=body, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=120)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


def chat(system: str, user: str, temperature: float = 0.1, retries: int = 4) -> str:
    if not available():
        raise RuntimeError("No LLM key. Add GROQ_API_KEY or GEMINI_API_KEY to .env")
    call = _groq if os.getenv("GROQ_API_KEY") else _gemini
    for attempt in range(retries):
        try:
            return call(system, user, temperature).strip()
        except requests.HTTPError as ex:
            code = ex.response.status_code
            if code in (429, 500, 502, 503) and attempt < retries - 1:
                wait = float(ex.response.headers.get("retry-after", 0) or 0) or 15 * (attempt + 1)
                time.sleep(min(wait, 90))
                continue
            raise RuntimeError(f"LLM HTTP {code}: {ex.response.text[:300]}") from ex
    raise RuntimeError("LLM request failed")


def parse_json(text: str):
    """Pull the first JSON object/array out of a model reply (handles ```json fences)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    return json.loads(m.group(1) if m else text)


def normalise_citations(text: str) -> str:
    """Models write [1], 【1】 or [1†L1-L2]; turn them all into [1]."""
    text = text.replace("【", "[").replace("】", "]")
    return re.sub(r"\[(\d+)†[^\]]*\]", r"[\1]", text)
