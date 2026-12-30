# Changelog

## 1.0.0
- Implemented real PyTorch activation steering (`SteeringHook` with guaranteed cleanup) for `Qwen/Qwen2.5-0.5B-Instruct` on CPU.
- Implemented contrastive paired-prompt vector extraction (`app/core/vector_builder.py`) and layer sweep (`app/core/layer_sweep.py`).
- Added FastAPI backend with SSE token streaming, SQLite persistence, preset CRUD, generation history, tone evaluation, and task accuracy evaluation.
- Built responsive HTML/CSS/JS control panel with side-by-side comparison, synced strength slider + numeric input, sampling controls, and Docs tab.
- Verified with `pytest` unit/API tests and real-model `Formal` & `Casual` preset measurements on CPU.
