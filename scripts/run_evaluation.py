"""CLI script to evaluate a saved steering vector across multiple strengths.

Run from the project root:
    python -m scripts.run_evaluation --vector-id <VECTOR_ID> --tone Friendly
"""

import argparse

from app.core.evaluator import compare_outputs
from app.core.model_loader import model_manager
from app.core.steering_engine import generate_text
from app.core.vector_builder import load_vector
from app.database.database import init_db
from app.database.models import save_evaluation_result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a steering vector across strengths.")
    parser.add_argument("--vector-id", required=True, help="Saved steering vector ID")
    parser.add_argument("--tone", required=True, help="Target tone name")
    parser.add_argument("--prompt", default="Explain why my package might be late.")
    parser.add_argument("--strengths", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    init_db()
    vector, meta = load_vector(args.vector_id)
    layer_idx = int(meta["layer_idx"])

    model_manager.load()
    normal = generate_text(model_manager, args.prompt, max_new_tokens=args.max_tokens)
    print(f"\n[Normal] {normal.text}\n")

    for strength in args.strengths:
        steered = generate_text(
            model_manager,
            args.prompt,
            max_new_tokens=args.max_tokens,
            steering_vector=vector,
            layer_idx=layer_idx,
            strength=strength,
        )
        comp = compare_outputs(normal.text, steered.text, args.tone)
        save_evaluation_result(
            {
                "prompt": args.prompt,
                "vector_id": args.vector_id,
                "layer_idx": layer_idx,
                "strength": strength,
                "normal_output": normal.text,
                "steered_output": steered.text,
                **comp,
            }
        )
        print(
            f"[Strength {strength}] Normal={comp['normal_score']:.3f} "
            f"Steered={comp['steered_score']:.3f} Delta={comp['score_delta']:+.3f}\n"
            f"  -> {steered.text}\n"
        )


if __name__ == "__main__":
    main()
