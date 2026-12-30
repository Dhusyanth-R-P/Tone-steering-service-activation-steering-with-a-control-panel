"""CLI script to build steering vectors from data/presets/paired_examples.json.

Run from the project root:
    python -m scripts.build_vectors --layer 8
"""

import argparse
import json
from pathlib import Path

from app.core.model_loader import model_manager
from app.core.vector_builder import build_and_save_vector
from app.database.database import init_db
from app.database.models import save_vector_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Friendly and Formal steering vectors.")
    parser.add_argument("--layer", type=int, default=8, help="Decoder layer index (default: 8)")
    parser.add_argument("--no-normalize", action="store_true", help="Disable L2 normalization")
    args = parser.parse_args()

    init_db()
    examples_path = Path("data/presets/paired_examples.json")
    data = json.loads(examples_path.read_text(encoding="utf-8"))

    model_manager.load()

    for item in data["presets"]:
        meta = build_and_save_vector(
            manager=model_manager,
            name=f"{item['name']} L{args.layer}",
            target_tone=item["target_tone"],
            contrast_tone=item["contrast_tone"],
            target_examples=item["target_examples"],
            contrast_examples=item["contrast_examples"],
            layer_idx=args.layer,
            normalize=not args.no_normalize,
        )
        save_vector_record(meta)
        print(f"Saved vector: {meta['vector_id']} (norm={meta['norm']}, layer={meta['layer_idx']})")


if __name__ == "__main__":
    main()
