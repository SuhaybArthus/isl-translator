"""Offline tests for the single-call pipeline: Gemini is replaced by a fake, so no key or network is needed.

They assume src/phase2/pipeline.py reads the reply from client.models.generate_content(...).text and returns a dict
with 'english', 'translations' and 'flagged_words'. If a test fails on a name, compare it with pipeline.py.
"""
import json

import pytest

pytest.importorskip("google.genai")          # skipped where the Gemini package is not installed (for example CI)
from src.phase2 import pipeline

GOOD = {"en": "I am happy.", "ta": "நான் மகிழ்ச்சியாக இருக்கிறேன்.", "hi": "मैं खुश हूँ।",
        "te": "నేను సంతోషంగా ఉన్నాను.", "bn": "আমি খুশি।"}


class _Resp:
    def __init__(self, text):
        self.text = text


class _Models:
    def __init__(self, replies):
        self.replies, self.calls, self.prompts = list(replies), 0, []

    def generate_content(self, model=None, contents=None, config=None, **kw):
        self.calls += 1
        self.prompts.append(str(contents))
        r = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        if isinstance(r, Exception):
            raise r
        return _Resp(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False))


class _Client:
    def __init__(self, models):
        self.models = models


@pytest.fixture
def fake(monkeypatch):
    def install(*replies):
        models = _Models(replies)
        monkeypatch.setattr("google.genai.Client", lambda *a, **k: _Client(models))
        if hasattr(pipeline, "_client"):
            monkeypatch.setattr(pipeline, "_client", None)
        for obj in vars(pipeline).values():            # forget anything cached by an earlier test
            if hasattr(obj, "cache_clear"):
                obj.cache_clear()
        return models
    return install


def test_empty_input_makes_no_api_call(fake):
    models = fake(GOOD)
    try:
        pipeline.run_phase2([])
    except Exception:
        pass                                           # raising is fine; calling the API is not
    assert models.calls == 0


def test_one_call_returns_english_and_four_translations(fake):
    models = fake(GOOD)
    res = pipeline.run_phase2(["I", "happy"])
    assert res["english"] == "I am happy."
    assert {"ta", "hi", "te", "bn"} <= set(res["translations"])
    assert models.calls == 1


def test_invented_words_are_flagged(fake):
    fake(dict(GOOD, en="I am going to the hospital."))
    res = pipeline.run_phase2(["Hospital", "I"])
    assert "going" in res["flagged_words"]


def test_clean_labels_reach_the_prompt(fake):
    models = fake(GOOD)
    pipeline.run_phase2(["Ex. Monsoon", "Season"])
    assert "Monsoon" in models.prompts[-1] and "Ex. Monsoon" not in models.prompts[-1]


def test_repeated_input_is_served_from_the_cache(fake):
    models = fake(GOOD)
    pipeline.run_phase2(["I", "happy"])
    pipeline.run_phase2(["I", "happy"])
    assert models.calls == 1


def test_different_input_makes_a_new_call(fake):
    models = fake(GOOD)
    pipeline.run_phase2(["I", "happy"])
    pipeline.run_phase2(["she", "sick"])
    assert models.calls == 2