# 5–8 Minute Demo Recording Plan & Speaking Script

## Recording & Submission Instructions (Windows)
1. **Record Screen**: Press `Win + G` (Xbox Game Bar) or use **OBS Studio** to record your screen + microphone at 1080p.
2. **Save Video**: Save as `.mp4` (e.g., `tone_steering_demo.mp4`).
3. **Upload to Google Drive**:
   - Open [drive.google.com](https://drive.google.com) -> **New** -> **File upload** -> select `tone_steering_demo.mp4`.
   - Right-click the uploaded video -> **Share** -> **General access** -> change to **Anyone with the link (Viewer)** -> **Copy link**.

---

## Speaking Script (5–8 Minutes)

1. **Introduction (0:00 – 0:45)**
   - *"Hello, I am [Your Name], a final-year B.Tech AI & Data Science student. Today I am demonstrating my project: Tone Steering Service — Activation Steering with a Control Panel."*
   - *"Unlike prompt engineering, which adds instructions to the prompt, activation steering modifies the model's internal hidden states during generation using PyTorch forward hooks."*

2. **Starting the App & Checking Readiness (0:45 – 1:30)**
   - Show VS Code terminal running `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
   - Open `http://127.0.0.1:8000` in the browser. Point out **Backend: Connected** and **Model Status** (`Qwen/Qwen2.5-0.5B-Instruct`, `cpu`).

3. **Formal Preset & Baseline vs. Steered Comparison (1:30 – 3:00)**
   - Select the **Formal** preset (`Layer 12`, `Strength 2.0`).
   - Enter a held-out prompt (e.g. `"How can I reset my account password?"`) and click **Generate**.
   - Show **Normal Model Output** vs **Steered Model Output** side by side.

4. **Adjusting Steering Strength & Casual Preset (3:00 – 4:30)**
   - Adjust the **Steering Strength** slider/numeric input (e.g., `0.0` -> `1.0` -> `2.0`).
   - Select the **Casual** preset (`Layer 12`, `Strength 1.0`) and click **Generate** to show conversational tone shift.

5. **Evaluation Dashboard & Generation History (4:30 – 5:45)**
   - Click **Evaluate Outputs** to show the lexical tone score comparison (`Normal Score`, `Steered Score`, `Delta`).
   - Open the **Evaluation & History** tab to show persisted SQLite records.

6. **Code Walkthrough (5:45 – 7:00)**
   - Open `app/core/vector_builder.py` (contrastive activation extraction: `Mean(Target) - Mean(Contrast)`).
   - Open `app/core/steering_engine.py` (`SteeringHook` using `register_forward_hook` and guaranteed cleanup in `__exit__`).
   - Mention automated tests (`pytest -v`: 17+ passing tests). Thank the reviewers!
