# Model Card: Qwen/Qwen2.5-0.5B-Instruct

- **Model Name & Source**: `Qwen/Qwen2.5-0.5B-Instruct` (Hugging Face Hub)
- **License**: Apache-2.0 (verify upstream model card before redistribution)
- **Architecture**: 24-layer Qwen2 causal transformer (`hidden_size = 896`)
- **Intended Use**: Local CPU/GPU activation-steering experimentation for tone control (`Formal`, `Casual`, `Friendly`, etc.).
- **Hardware Requirements**: ~1 GB disk for weights, ~2–3 GB RAM for CPU float32 inference. No GPU or paid API required.
- **Supported Steering Method**: Inference-time residual-stream activation addition via PyTorch `register_forward_hook` on `model.model.layers[L]`:
  - `Steering Vector = Mean(Target Tone Activations) - Mean(Contrast Tone Activations)`
  - `Steered Activation = Original Activation + (Strength * Steering Vector)`
- **Measured Results (CPU, `Qwen/Qwen2.5-0.5B-Instruct`, held-out prompt `"How can I reset my account password?"`)**:
  - **Formal (`formal_l12_fb329ccd`, Layer 12, unnormalized norm `2.0578`)**:
    - Baseline: `0.400` | Strength `2.0`: `0.460` (`+0.060`)
  - **Casual (`casual_l12_203605ce`, Layer 12, unnormalized norm `2.0578`)**:
    - Baseline: `0.400` | Strength `0.5`: `0.450` (`+0.050`) | Strength `1.0..2.0`: `0.500` (`+0.100`)
- **Known Limitations**:
  - Small 0.5B parameter model has limited instruction-following depth compared to 7B+ models.
  - Tone evaluation uses a lexical/stylistic heuristic (`lexical_heuristic_v1`), not a neural classifier.
  - High steering strengths (`> 3.0`) can degrade fluency or task accuracy.
