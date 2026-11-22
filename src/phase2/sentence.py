"""Turns recognized ISL words into one short English sentence with Gemini.

Needs GEMINI_API_KEY in the environment or in a .env file. Install: google-genai python-dotenv
"""
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM = """You turn a sequence of recognized Indian Sign Language (ISL) words into ONE short, natural English sentence.
Rules:
1. Use every given word. ISL word order can differ from English, so you may reorder the words.
2. Never add a noun, verb, adjective, adverb or number that is not in the list.
3. You may add only small function words: a, an, the, am, is, are, was, will be, at, in, on, to, of, and punctuation.
   Add my, your, his, her, our or their only when the matching pronoun (I, you, he, she, we, they) was given.
4. A pronoun followed by an adjective describes that person (for example "he | Nice" becomes "He is nice.", never "Nice to meet you.").
5. A greeting stays a greeting ("Hello How are you" becomes "Hello, how are you?").
6. A single word becomes that word as a short phrase.
7. If the words cannot form a sensible sentence without adding content words, join them as a simple phrase or list.
8. Output only the sentence. No quotes, no explanation."""

# examples are kept out of eval/sentences_en.csv on purpose
EXAMPLES = [
    (["Good afternoon", "Student"], "Good afternoon, student."),
    (["he", "Police"], "He is a police officer."),
    (["he", "Nice"], "He is nice."),
    (["I", "Brother", "tall"], "My brother is tall."),
    (["Restaurant", "cheap"], "The restaurant is cheap."),
    (["Yesterday", "Monday"], "Yesterday was Monday."),
    (["Cow", "Fish", "Bird"], "Cow, fish, bird."),
]

CLEAN = {
    "Ex. Monsoon": "Monsoon",
    "big large": "big",
    "small little": "small",
    "Store or Shop": "Shop",
    "Street or Road": "Road",
    "Race (ethnicity)": "Race",
    "you (plural)": "you",
}
_client = None


def _prompt(words):
    shots = "\n".join(f"Words: {' | '.join(w)}\nSentence: {s}" for w, s in EXAMPLES)
    return f"{shots}\nWords: {' | '.join(CLEAN.get(w, w) for w in words)}\nSentence:"


def build_sentence(words):
    """words: list of recognized labels, in the order they were signed."""
    global _client
    _client = _client or genai.Client()               # reads GEMINI_API_KEY
    config = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.1)
    for attempt in range(3):
        try:
            r = _client.models.generate_content(model=MODEL, contents=_prompt(words), config=config)
            return ((r.text or "").strip().split("\n")[0]).strip().strip('"')
        except Exception:
            if attempt == 2:
                raise
            time.sleep(25 * (attempt + 1))            # free tier asks for ~23s cooldown on 429