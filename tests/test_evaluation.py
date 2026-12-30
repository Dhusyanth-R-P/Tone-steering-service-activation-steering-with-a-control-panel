"""Unit tests for the lexical/stylistic tone evaluation module."""

from app.core.evaluator import compare_outputs, evaluate_tone


def test_evaluate_friendly_vs_formal_text():
    friendly_text = "Hey! Awesome question, I'm super happy to help you out!"
    formal_text = "Greetings. I acknowledge your request and shall assist you accordingly."

    friendly_score = evaluate_tone(friendly_text, "Friendly")
    formal_score_as_friendly = evaluate_tone(formal_text, "Friendly")
    assert friendly_score.score > formal_score_as_friendly.score

    formal_score = evaluate_tone(formal_text, "Formal")
    friendly_score_as_formal = evaluate_tone(friendly_text, "Formal")
    assert formal_score.score > friendly_score_as_formal.score


def test_compare_outputs_delta():
    normal = "Please wait for your package."
    steered = "Hey! No worries, I'm glad to help check on your package!"
    comp = compare_outputs(normal, steered, "Friendly")
    assert comp["steered_score"] > comp["normal_score"]
    assert comp["score_delta"] > 0
    assert comp["improved"] is True


def test_evaluate_empty_text():
    res = evaluate_tone("   ", "Friendly")
    assert res.score == 0.0
    assert res.word_count == 0
