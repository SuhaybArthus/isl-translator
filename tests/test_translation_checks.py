from src.phase2.checks import bad_scripts, script_ratio

GOOD = {"ta": "நான் மகிழ்ச்சியாக இருக்கிறேன்.", "hi": "मैं खुश हूँ।", "te": "నేను సంతోషంగా ఉన్నాను.", "bn": "আমি খুশি।"}


def test_correct_scripts_pass():
    assert bad_scripts(GOOD) == []


def test_english_in_a_language_field_fails():
    assert bad_scripts(dict(GOOD, hi="I am happy.")) == ["hi"]


def test_another_indian_script_in_the_wrong_field_fails():
    assert bad_scripts(dict(GOOD, ta=GOOD["hi"])) == ["ta"]


def test_missing_and_empty_translations_fail():
    t = dict(GOOD, te="")
    del t["bn"]
    assert sorted(bad_scripts(t)) == ["bn", "te"]


def test_a_latin_loanword_is_tolerated():
    assert script_ratio("hi", "मैं एक Doctor हूँ।") >= 0.6


def test_punctuation_only_words_are_ignored():
    assert script_ratio("hi", "नमस्ते ?") == 1.0