# Beginner User Guide

## 1. Start the Server
In Windows PowerShell inside `tone-steering-service`:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## 2. Build Your First Steering Vector
1. Click the **Vector Builder** tab.
2. Keep or customize the default **Friendly** vs **Formal** examples.
3. Set **Target Layer Index** to `8` and click **Build & Save Vector**.
   *(The first run downloads `Qwen/Qwen2.5-0.5B-Instruct` from Hugging Face.)*

## 3. Find the Best Layer (Layer Sweep)
1. Click the **Layer Sweep** tab.
2. Enter layers such as `4, 8, 12, 16`.
3. Click **Run Layer Sweep** and inspect the table.
4. Click **Use Layer** on the row that gives the cleanest tone shift without losing fluency.

## 4. Compare Normal vs. Steered Outputs
1. Go to **Playground & Comparison**.
2. Select your saved vector in **Steering Vector**.
3. Adjust **Steering Strength** (try `1.0` to `2.0`).
4. Enter a prompt (e.g., `"My order has not arrived yet. Can you help?"`) and click **Generate**.
5. Click **Evaluate Outputs** to record the score comparison.

## 5. Save Reusable Presets
Go to the **Presets** tab to save your tested vector, layer, and strength combination for one-click reuse.
