"""Transparent lexical and stylistic tone evaluation module.

Note on limitations:
    This local evaluator uses a transparent, rule-based lexical and stylistic
    heuristic rather than a trained neural classifier. It measures surface tone
    markers (vocabulary, contractions, punctuation, politeness/warmth cues) and
    should be interpreted alongside human inspection of the generated text.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from dataclasses import dataclass
from typing import Any


TONE_LEXICONS: dict[str, dict[str, Any]] = {
    "friendly": {
        "positive_words": [
            "hey", "hi", "hello", "awesome", "great", "glad", "happy", "love",
            "sure", "no worries", "together", "welcome", "helpful", "cheers",
            "wonderful", "excited", "thanks", "thank you", "friend", "haha",
            "totally", "definitely", "feel free", "of course", "gladly",
        ],
        "negative_words": [
            "hereby", "aforementioned", "pursuant", "acknowledge", "commence",
            "regards", "shall", "sir", "madam", "kindly refrain", "formal",
        ],
        "prefer_contractions": True,
        "prefer_exclamations": True,
    },
    "formal": {
        "positive_words": [
            "greetings", "assist", "assistance", "kindly", "please", "acknowledge",
            "regarding", "concerning", "sincerely", "regards", "proceed", "apologize",
            "appreciate", "request", "furthermore", "therefore", "however",
            "consequently", "ensure", "provide", "inform", "respectfully",
        ],
        "negative_words": [
            "hey", "yeah", "yep", "nope", "gonna", "wanna", "gotta", "awesome",
            "cool", "super", "lol", "haha", "bro", "dude", "stuff", "things",
            "no worries", "hang on",
        ],
        "prefer_contractions": False,
        "prefer_exclamations": False,
    },
    "professional": {
        "positive_words": [
            "recommend", "suggest", "schedule", "clarify", "confirm", "deliver",
            "solution", "approach", "summary", "review", "please", "thank you",
            "appreciate", "ensure", "assist", "update", "priority", "timeline",
        ],
        "negative_words": [
            "hey", "lol", "haha", "bro", "dude", "gonna", "wanna", "awesome",
        ],
        "prefer_contractions": False,
        "prefer_exclamations": False,
    },
    "casual": {
        "positive_words": [
            "hey", "yeah", "cool", "pretty", "just", "like", "really", "super",
            "grab", "chill", "easy", "quick", "no problem", "gotcha", "sure",
            "awesome", "stuff", "things", "hang",
        ],
        "negative_words": [
            "hereby", "pursuant", "aforementioned", "greetings", "respectfully",
            "sincerely", "acknowledge",
        ],
        "prefer_contractions": True,
        "prefer_exclamations": True,
    },
    "confident": {
        "positive_words": [
            "definitely", "certainly", "clearly", "proven", "effective", "strong",
            "direct", "best", "ensure", "will", "guarantee", "decisive",
            "essential", "key", "results", "succeed", "capable",
        ],
        "negative_words": [
            "maybe", "perhaps", "might", "unsure", "guess", "sorry", "hopefully",
            "kind of", "sort of", "i think maybe",
        ],
        "prefer_contractions": False,
        "prefer_exclamations": False,
    },
}

CONTRACTION_PATTERN = re.compile(
    r"\b(?:i'm|you're|we're|they're|it's|that's|don't|doesn't|didn't|can't|won't|let's|i'll|you'll|we'll)\b",
    re.IGNORECASE,
)

LIMITATION_NOTE = (
    "Scores use a transparent lexical/stylistic heuristic (keyword markers, "
    "contractions, and punctuation). It is not a trained neural classifier and "
    "does not measure semantic accuracy."
)

TASK_ACCURACY_LIMITATION_NOTE = (
    "This score is a transparent lexical/sequence heuristic comparing generated "
    "output with a reference answer. It does not understand semantics, factual "
    "correctness, or alternative valid answers."
)


@dataclass
class ToneEvaluation:
    """Result of evaluating a single text against a target tone."""

    tone: str
    score: float
    matched_positive: list[str]
    matched_negative: list[str]
    contractions_count: int
    exclamations_count: int
    word_count: int
    method: str = "lexical_heuristic_v1"
    limitations: str = LIMITATION_NOTE


def evaluate_tone(text: str, target_tone: str) -> ToneEvaluation:
    """Score how strongly `text` exhibits `target_tone` on a [0.0, 1.0] scale."""
    normalized_tone = target_tone.strip().lower()
    lexicon = TONE_LEXICONS.get(normalized_tone)

    lowered = text.lower()
    words = re.findall(r"\b\w+\b", lowered)
    word_count = len(words)

    if word_count == 0:
        return ToneEvaluation(
            tone=target_tone,
            score=0.0,
            matched_positive=[],
            matched_negative=[],
            contractions_count=0,
            exclamations_count=0,
            word_count=0,
        )

    contractions = CONTRACTION_PATTERN.findall(text)
    exclamations = text.count("!")

    if lexicon is None:
        # Generic fallback if user defines a custom tone name not in TONE_LEXICONS
        return ToneEvaluation(
            tone=target_tone,
            score=0.5,
            matched_positive=[],
            matched_negative=[],
            contractions_count=len(contractions),
            exclamations_count=exclamations,
            word_count=word_count,
            method="generic_fallback_v1",
        )

    matched_pos = [
        kw for kw in lexicon["positive_words"] if re.search(rf"\b{re.escape(kw)}\b", lowered)
    ]
    matched_neg = [
        kw for kw in lexicon["negative_words"] if re.search(rf"\b{re.escape(kw)}\b", lowered)
    ]

    # Base score starts neutral at 0.40
    score = 0.40
    score += min(0.40, len(matched_pos) * 0.12)
    score -= min(0.35, len(matched_neg) * 0.15)

    if lexicon["prefer_contractions"]:
        score += min(0.10, len(contractions) * 0.05)
    else:
        score -= min(0.15, len(contractions) * 0.06)

    if lexicon["prefer_exclamations"]:
        score += min(0.10, exclamations * 0.05)
    else:
        score -= min(0.10, exclamations * 0.05)

    clamped_score = round(max(0.0, min(1.0, score)), 4)

    return ToneEvaluation(
        tone=target_tone,
        score=clamped_score,
        matched_positive=matched_pos,
        matched_negative=matched_neg,
        contractions_count=len(contractions),
        exclamations_count=exclamations,
        word_count=word_count,
    )


def compare_outputs(normal_text: str, steered_text: str, target_tone: str) -> dict[str, Any]:
    """Compare normal vs. steered outputs for a target tone."""
    normal_eval = evaluate_tone(normal_text, target_tone)
    steered_eval = evaluate_tone(steered_text, target_tone)
    delta = round(steered_eval.score - normal_eval.score, 4)

    return {
        "target_tone": target_tone,
        "normal_score": normal_eval.score,
        "steered_score": steered_eval.score,
        "score_delta": delta,
        "improved": delta > 0,
        "normal_details": {
            "matched_positive": normal_eval.matched_positive,
            "matched_negative": normal_eval.matched_negative,
            "contractions": normal_eval.contractions_count,
            "exclamations": normal_eval.exclamations_count,
            "word_count": normal_eval.word_count,
        },
        "steered_details": {
            "matched_positive": steered_eval.matched_positive,
            "matched_negative": steered_eval.matched_negative,
            "contractions": steered_eval.contractions_count,
            "exclamations": steered_eval.exclamations_count,
            "word_count": steered_eval.word_count,
        },
        "method": steered_eval.method,
        "limitations": steered_eval.limitations,
    }


def evaluate_task_accuracy(
    reference_answer: str,
    generated_output: str,
) -> dict[str, Any]:
    """Compare a generated answer with a reference using sequence and token overlap."""
    reference = reference_answer.strip().lower()
    generated = generated_output.strip().lower()
    sequence_ratio = SequenceMatcher(None, reference, generated).ratio()

    reference_tokens = set(re.findall(r"\b\w+\b", reference))
    generated_tokens = set(re.findall(r"\b\w+\b", generated))
    union = reference_tokens | generated_tokens
    token_jaccard = len(reference_tokens & generated_tokens) / len(union) if union else 0.0

    score = round((0.7 * sequence_ratio) + (0.3 * token_jaccard), 4)
    return {
        "score": score,
        "sequence_ratio": round(sequence_ratio, 4),
        "token_jaccard": round(token_jaccard, 4),
        "method": "sequence_and_token_jaccard_v1",
        "limitations": TASK_ACCURACY_LIMITATION_NOTE,
    }
