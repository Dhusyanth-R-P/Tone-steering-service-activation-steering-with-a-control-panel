# System Architecture

## Component Overview

1. **Frontend (`frontend/`)**:
   - Single-page HTML/CSS/JS control panel served by FastAPI.
   - Communicates with `/api/*` endpoints using `fetch()` and parses `POST /api/generate/stream` Server-Sent Events (SSE).

2. **FastAPI Backend (`app/main.py`, `app/api/`)**:
   - `routes.py`: `/health`, `/api/model/status`, `/api/model/load`.
   - `steering.py`: `/api/steering/build`, `/api/steering/apply`, `/api/steering/vectors`, `/api/steering/layer-sweep`.
   - `generation.py`: `/api/generate`, `/api/generate/stream`, `/api/history`.
   - `presets.py`: `/api/presets` CRUD.
   - `evaluation.py`: `/api/evaluate`, `/api/evaluate/results`.

3. **Core Activation Steering Engine (`app/core/`)**:
   - `model_loader.py`: Thread-safe singleton `ModelManager` with `threading.Lock()` to serialize model access so forward hooks never collide.
   - `vector_builder.py`: Captures last-token hidden states at a target decoder layer and computes the mean difference vector.
   - `steering_engine.py`: `SteeringHook` context manager using PyTorch `register_forward_hook` and guaranteed cleanup in `__exit__`.
   - `layer_sweep.py`: Evaluates a range of layers against a baseline generation.
   - `evaluator.py`: Lexical/stylistic tone scoring heuristic.

4. **Persistence (`app/database/`, `data/vectors/`)**:
   - SQLite (`storage/tone_steering.db`) stores vector metadata, presets, generation history, evaluation results, and model config.
   - Steering vector tensors (`.pt`) and metadata (`.json`) are stored in `data/vectors/`.
