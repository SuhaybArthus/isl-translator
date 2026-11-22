"""Light, dependency-free checks for generated sentences and translations (safe to run in CI)."""
import re
import unicodedata

# small words the sentence builder may add; anything else that is not a given word is suspicious
FUNCTION_WORDS = set("a an the am is are was were will be at in on to of and my your his her our their its".split())

# Unicode blocks of the four target scripts: Tamil, Devanagari (Hindi), Telugu, Bengali
SCRIPT_RANGES = {"ta": (0x0B80, 0x0BFF), "hi": (0x0900, 0x097F), "te": (0x0C00, 0x0C7F), "bn": (0x0980, 0x09FF)}


def extra_words(words, sentence):
    """Words in `sentence` that are neither signed words, small function words, nor a simple form of a signed word."""
    given = set(re.findall(r"[a-z]+", " ".join(words).lower()))
    extra = []
    for tok in re.findall(r"[a-z]+", sentence.lower()):
        if tok in FUNCTION_WORDS or tok in given:
            continue
        if any(tok.startswith(g) or g.startswith(tok) for g in given if len(g) > 2):
            continue                                   # plural or other ending change
        extra.append(tok)
    return extra


def normalize(text):
    """Lowercase, no punctuation, single spaces: for an exact-match comparison."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def script_ratio(lang, text):
    """Share of the words in `text` that contain letters of the language's own script (0 to 1).
    Words without any letter (a lone '?') are ignored, so a Latin loanword costs little but English or the
    wrong Indian script scores 0."""
    lo, hi = SCRIPT_RANGES[lang]
    words = [t for t in (text or "").split() if any(unicodedata.category(c)[0] == "L" for c in t)]
    if not words:
        return 0.0
    own = sum(any(lo <= ord(c) <= hi and unicodedata.category(c)[0] in "LM" for c in w) for w in words)
    return own / len(words)


def check_translations(translations, min_ratio=0.6):
    """{'ta': True, 'hi': False, ...}: each translation is non-empty and mostly in its own script."""
    return {lang: script_ratio(lang, translations.get(lang, "")) >= min_ratio for lang in SCRIPT_RANGES}


def bad_scripts(translations, min_ratio=0.6):
    """Language codes whose translation failed the script check."""
    return [lang for lang, ok in check_translations(translations, min_ratio).items() if not ok] 