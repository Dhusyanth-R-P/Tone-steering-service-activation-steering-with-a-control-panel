---
title: Tone Steering Service
emoji: 🎛️
colorFrom: blue
colorTo: emerald
sdk: docker
app_port: 7860
pinned: false
---

# Tone Steering Service — Activation Steering with a Control Panel

A local, CPU-compatible web application for controlling the writing tone of a language model (`Qwen/Qwen2.5-0.5B-Instruct`) using **real PyTorch activation steering** rather than prompt engineering.

---

## 1. Project Overview
The Tone Steering Service extracts directional vectors from paired tone examples (e.g., *Friendly* vs. *Formal*) inside the transformer's hidden layers and injects them during text generation via PyTorch forward hooks. A responsive web control panel lets you compare normal vs. steered outputs side by side, stream tokens in real time, sweep decoder layers, evaluate tone shifts, and manage reusable presets.

## 2. Problem Statement
Standard prompt engineering changes tone by adding instructions to the input text, which consumes context tokens and can be ignored or overridden. Activation steering modifies the model's internal hidden states directly at inference time without altering the prompt or fine-tuning model weights.

## 3. Project Objectives
- Implement genuine activation steering using PyTorch `register_forward_hook`.
- Extract steering vectors from paired target/contrast examples.
- Provide a layer-sweep tool to measure which decoder layer produces the clearest tone shift.
- Expose a clean FastAPI backend with SSE token streaming and SQLite persistence.
- Deliver a beginner-friendly web control panel and automated `pytest` suite.

## 4. Technology Stack
- **Backend**: Python, FastAPI, Uvicorn, Pydantic, SQLite
- **ML / Steering**: PyTorch (CPU), Hugging Face Transformers (`Qwen/Qwen2.5-0.5B-Instruct`)
- **Frontend**: HTML, CSS, Vanilla JavaScript (Fetch + SSE streaming)
- **Testing**: Pytest, FastAPI TestClient
- **Deployment**: Docker, Docker Compose

## 5. System Architecture
See [`docs/architecture.md`](docs/architecture.md) for the full data-flow and component breakdown.

## 6. Activation Steering Explanation
See [`docs/activation_steering.md`](docs/activation_steering.md) for a beginner-friendly walkthrough of:
- `Steering Vector = Average Activation of Target Tone − Average Activation of Contrast Tone`
- `Steered Activation = Original Activation + (Steering Strength × Steering Vector)`

---

## 7. Installation & 8. Windows Setup Instructions
Open **Windows PowerShell** in the `tone-steering-service` folder:

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU PyTorch and dependencies
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. (Optional) Copy environment template
Copy-Item .env.example .env
```

## 9. How to Start the Backend
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Interactive API docs are available at `http://127.0.0.1:8000/docs`.

## 10. How to Open the Frontend
Open your browser and visit:
`http://127.0.0.1:8000`

## 11. How to Download or Load the Model
The model (`Qwen/Qwen2.5-0.5B-Instruct`) downloads automatically from Hugging Face on the first request, or when you click **Load Model** in the top bar (or call `POST /api/model/load`).

## 12. How to Build Steering Vectors
- **Via UI**: Go to the **Vector Builder** tab, enter Target and Contrast examples, select a layer (e.g., `8`), and click **Build & Save Vector**.
- **Via CLI**:
  ```powershell
  .\.venv\Scripts\python.exe -m scripts.build_vectors --layer 8
  ```

## 13. How to Create Presets
Go to the **Presets** tab, enter a name, target tone, vector, layer, and strength, and click **Save Preset**.

## 14–16. Generating & Comparing Normal vs. Steered Outputs
1. In **Playground & Comparison**, enter a prompt.
2. Select a **Steering Vector**, **Layer**, and **Strength** (e.g., `1.5`).
3. Keep **Enable Activation Steering** and **Compare with Normal Output** checked.
4. Click **Generate** to view both outputs side by side (with optional live token streaming).

## 17. How to Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Unit and API tests use mocked model components so they run fast without downloading weights. To test with the real model, run the CLI scripts in `scripts/` (`build_vectors.py`, `layer_sweep.py`, `run_evaluation.py`).

## 18. How to Use Docker
```powershell
docker compose up --build
```
Then open `http://127.0.0.1:8000`. Database files persist in `./storage` and Hugging Face weights persist in the `hf-cache` Docker volume.

## 19. Known Limitations
- **Heuristic Evaluator**: Tone scoring uses a transparent lexical/stylistic heuristic, not a trained neural classifier.
- **CPU Speed**: Running `Qwen2.5-0.5B-Instruct` on CPU takes several seconds per generation; keep `max_new_tokens` moderate (e.g., `64–128`).
- **Pending Local Real-Model Verification**: Real-model preset measurements (Friendly & Formal), Docker execution (Docker Desktop not installed on this machine), screenshots, and demo video must be generated after running the real model locally.

## 20. Future Enhancements
- Add a trained classifier (e.g., DeBERTa/RoBERTa tone classifier) alongside the lexical heuristic.
- Support multi-layer steering vectors simultaneously.
- Export/import preset bundles directly from the UI.
