"""End-to-end Phase 2 pipeline: single-call ISL gloss -> English + ta/hi/te/bn translations."""
from functools import lru_cache
import json
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.phase2.checks import bad_scripts, extra_words
from src.phase2.sentence import CLEAN
from src.phase2.translate import LANGUAGES

load_dotenv()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM = """You convert recognized Indian Sign Language (ISL) words into ONE short, natural English sentence, and translate that sentence into Tamil, Hindi, Telugu, and Bengali.

English sentence rules:
1. Use every given word. ISL word order can differ from English, so you may reorder the words.
2. Never add a noun, verb, adjective, adverb or number that is not in the list.
3. You may add only small function words: a, an, the, am, is, are, was, will be, at, in, on, to, of, and punctuation.
   Add my, your, his, her, our or their only when the matching pronoun (I, you, he, she, we, they) was given.
4. A pronoun followed by an adjective describes that person (for example "he | Nice" becomes "He is nice.", never "Nice to meet you.").
5. A greeting stays a greeting ("Hello How are you" becomes "Hello, how are you?").
6. A single word becomes that word as a short phrase.
7. If the words cannot form a sensible sentence without adding content words, join them as a simple phrase or list.

Translation rules:
8. Translate the English sentence independently into natural, polite, everyday spoken forms of each target language:
   - "ta": Tamil in Tamil Unicode script ONLY (தமிழ்)
   - "hi": Hindi in Devanagari Unicode script ONLY (हिन्दी)
   - "te": Telugu in Telugu Unicode script ONLY (తెలుగు)
   - "bn": Bengali in Bengali Unicode script ONLY (বাংলা)
9. Never copy text or scripts from one language key into another (never put Devanagari in "ta" or Bengali in "te"), and never leave English words in Latin letters.
10. Return ONLY a valid JSON object with keys "en", "ta", "hi", "te", "bn"."""

# kept separate from eval/sentences_en.csv
MULTILINGUAL_EXAMPLES = [
    (
        ["Good afternoon", "Student"],
        {
            "en": "Good afternoon, student.",
            "ta": "மதிய வணக்கம், மாணவரே.",
            "hi": "शुभ दोपहर, छात्र।",
            "te": "శుభ మధ్యాహ్నం, విద్యార్థి.",
            "bn": "শুভ অপরাহ্ন, ছাত্র।",
        },
    ),
    (
        ["he", "Nice"],
        {
            "en": "He is nice.",
            "ta": "அவர் நல்லவர்.",
            "hi": "वह अच्छा है।",
            "te": "అతను మంచివాడు.",
            "bn": "সে ভালো।",
        },
    ),
    (
        ["I", "Brother", "tall"],
        {
            "en": "My brother is tall.",
            "ta": "என் சகோதரர் உயரமானவர்.",
            "hi": "मेरा भाई लंबा है।",
            "te": "మా అన్నయ్య పొడవుగా ఉన్నాడు.",
            "bn": "আমার ভাই লম্বা।",
        },
    ),
    (
        ["Cow", "Fish", "Bird"],
        {
            "en": "Cow, fish, bird.",
            "ta": "மாடு, மீன், பறவை.",
            "hi": "गाय, मछली, पक्षी।",
            "te": "ఆవు, చేప, పక్షి.",
            "bn": "গরু, মাছ, পাখি।",
        },
    ),
]

_client = None


def _prompt(words: list[str], strict_retry: bool = False) -> str:
    shots = "\n".join(
        f"Words: {' | '.join(w)}\nJSON: {json.dumps(out, ensure_ascii=False)}"
        for w, out in MULTILINGUAL_EXAMPLES
    )
    cleaned = [CLEAN.get(w, w) for w in words]
    reminder = "\nIMPORTANT: Verify each field uses ONLY its own native script (Tamil, Devanagari, Telugu, Bengali)." if strict_retry else ""
    return f"{shots}\nWords: {' | '.join(cleaned)}{reminder}\nJSON:"


@lru_cache(maxsize=256)
def _cached_pipeline(words_tuple: tuple[str, ...]) -> dict:
    global _client
    _client = _client or genai.Client()
    t0 = time.perf_counter()
    words = list(words_tuple)

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        temperature=0.1,
        response_mime_type="application/json",
    )

    data = {}
    for attempt in range(3):
        try:
            r = _client.models.generate_content(
                model=MODEL,
                contents=_prompt(words, strict_retry=(attempt > 0)),
                config=config,
            )
            data = json.loads(r.text or "{}")
            translations = {code: str(data.get(code, "")).strip() for code in LANGUAGES}
            if bad_scripts(translations) and attempt < 2:
                time.sleep(1.0)
                continue
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(25 * (attempt + 1))

    english = str(data.get("en", "")).strip()
    translations = {code: str(data.get(code, "")).strip() for code in LANGUAGES}
    flagged = extra_words(words, english)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "words": words,
        "english": english,
        "translations": translations,
        "languages": LANGUAGES,
        "flagged_words": flagged,
        "latency_ms": latency_ms,
    }


def run_phase2(words: list[str]) -> dict:
    """Converts a list of recognized ISL words into English + Tamil, Hindi, Telugu, and Bengali."""
    cleaned = [w.strip() for w in words if w and w.strip()]
    if not cleaned:
        return {
            "words": [],
            "english": "",
            "translations": {code: "" for code in LANGUAGES},
            "languages": LANGUAGES,
            "flagged_words": [],
            "latency_ms": 0.0,
        }
    return _cached_pipeline(tuple(cleaned))