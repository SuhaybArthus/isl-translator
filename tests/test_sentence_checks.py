from src.phase2.checks import extra_words, normalize


def test_allowed_function_words_are_not_flagged():
    assert extra_words(["I", "happy"], "I am happy.") == []


def test_plural_of_a_signed_word_is_not_flagged():
    assert extra_words(["we", "Friend"], "We are friends.") == []


def test_an_invented_word_is_flagged():
    assert extra_words(["Hospital", "I"], "I am going to the hospital.") == ["going"]


def test_a_possessive_needs_no_flag_but_a_new_noun_does():
    assert extra_words(["I", "Father", "Doctor"], "My father is a doctor.") == []
    assert extra_words(["Market", "expensive"], "The market price is expensive.") == ["price"]


def test_normalize_ignores_case_and_punctuation():
    assert normalize("Hello, how are you?") == normalize("hello how are you")