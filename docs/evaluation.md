# Tone Evaluation & Limitations

## Evaluation Method (`lexical_heuristic_v1`)
The local evaluator in `app/core/evaluator.py` scores text on a `0.0` to `1.0` scale using:
- **Positive tone markers** (e.g., `"hey"`, `"awesome"`, `"happy"`, `"no worries"` for Friendly; `"greetings"`, `"assist"`, `"kindly"`, `"acknowledge"` for Formal).
- **Negative tone markers** (words that contradict the target tone).
- **Stylistic cues**: contractions (`I'm`, `let's`, `don't`) and exclamation marks (`!`).

## Limitations
1. **Surface-level cues only**: A lexical heuristic cannot understand sarcasm, nuance, or overall semantic coherence.
2. **Not a quality/accuracy check**: High steering strengths (e.g. `> 3.0`) can cause repetitive or off-topic text that still scores high on keywords.
3. **Human review required**: Always read the **Normal Model Output** and **Steered Model Output** side by side before marking a preset as measured.

## Measured Presets Status
- Paired example templates for **Friendly** and **Formal** are provided in `data/presets/paired_examples.json`.
- Actual scores depend on running `Qwen/Qwen2.5-0.5B-Instruct` locally via `scripts/layer_sweep.py` and `scripts/run_evaluation.py` (or the UI). No scores are fabricated in advance.
