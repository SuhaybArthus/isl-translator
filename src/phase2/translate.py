"""Translates reconstructed English sentences into Tamil, Hindi, Telugu, and Bengali."""
import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

LANGUAGES = {
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
    "bn": "Bengali",
}

SYSTEM = """You are a precise translator for an Indian Sign Language assistive app.
Translate the given short English sentence into natural, polite, everyday spoken forms of:
- Tamil (key: "ta", Tamil script)
- Hindi (key: "hi", Devanagari script)
- Telugu (key: "te", Telugu script)
- Bengali (key: "bn", Bengali script)

Rules:
1. Preserve the exact meaning—do not add extra facts, verbs, or explanations.
2. Return ONLY a valid JSON object with keys "ta", "hi", "te", "bn"."""

_client = None


def translate_all(english_text: str) -> dict[str, str]:
    """Returns {'ta': ..., 'hi': ..., 'te': ..., 'bn': ...} for a single English sentence."""
    if not english_text or not english_text.strip():
        return {code: "" for code in LANGUAGES}

    global _client
    _client = _client or genai.Client()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=0.1,
        response_mime_type="application/json",
    )

    for attempt in range(3):
        try:
            r = _client.models.generate_content(
                model=MODEL,
                contents=f"English: {english_text.strip()}",
                config=config,
            )
            data = json.loads(r.text or "{}")
            return {code: str(data.get(code, "")).strip() for code in LANGUAGES}
        except Exception:
            if attempt == 2:
                raise
            time.sleep(25 * (attempt + 1))


def translate_text(english_text: str, lang_code: str) -> str:
    """Translates into one target language code ('ta', 'hi', 'te', or 'bn')."""
    if lang_code not in LANGUAGES:
        raise ValueError(f"Unsupported language code: {lang_code}")
    return translate_all(english_text)[lang_code]