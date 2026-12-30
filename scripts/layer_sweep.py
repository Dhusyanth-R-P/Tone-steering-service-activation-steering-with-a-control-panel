"""CLI script to run a layer sweep using paired_examples.json.

Run from the project root:
    python -m scripts.layer_sweep --tone Friendly --layers 4 8 12 16
"""

import argparse
import json
from pathlib import Path

from app.core.layer_sweep import run_layer_sweep
from app.core.model_loader import model_manager


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a decoder layer sweep.")
    parser.add_argument("--tone", type=str, default="Friendly", help="Preset tone name")
    parser.add_argument("--prompt", type=str, default="My order is delayed. Can you help?")
    parser.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16])
    parser.add_argument("--strength", type=float, default=1.5)
    args = parser.parse_args()

    data = json.loads(Path("data/presets/paired_examples.json").read_text(encoding="utf-8"))
    match = next((p for p in data["presets"] if p["name"].lower() == args.tone.lower()), None)
    if match is None:
        raise SystemExit(f"Tone '{args.tone}' not found in paired_examples.json")

    model_manager.load()
    res = run_layer_sweep(
        manager=model_manager,
        prompt=args.prompt,
        target_tone=match["target_tone"],
        contrast_tone=match["contrast_tone"],
        target_examples=match["target_examples"],
        contrast_examples=match["contrast_examples"],
        layers=args.layers,
        strength=args.strength,
    )

    print(f"\nNormal output (score={res['normal_score']}):\n{res['normal_output']}\n")
    print(f"Recommended: {res['recommended_note']}\n")
    for row in res["results"]:
        print(
            f"Layer {row['layer_idx']:>2} | Steered={row['steered_score']:.3f} "
            f"| Delta={row['score_delta']:+.3f} | {row['steered_output'][:100]}"
        )


if __name__ == "__main__":
    main()
