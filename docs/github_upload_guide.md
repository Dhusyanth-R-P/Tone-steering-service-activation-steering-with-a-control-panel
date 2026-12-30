# Beginner's Guide: Uploading Tone Steering Service to GitHub

Follow these exact steps in **Windows PowerShell** inside your extracted `tone-steering-service` folder.

---

## Step 1: Open the Project in VS Code
1. Right-click `tone-steering-service.zip` and choose **Extract All...**
2. Open **VS Code**.
3. Click **File -> Open Folder...** and select the extracted `tone-steering-service` folder.
4. Open the VS Code terminal (`Ctrl + ~`) or **Windows PowerShell** in that folder.

---

## Step 2: Check Git & Configure Your Identity (One-Time Setup)
```powershell
git --version
git config --global user.name "Your Name"
git config --global user.email "your-email@example.com"
```

---

## Step 3: Initialize Git and Make Your First Commit
The project already includes a `.gitignore` file so `.venv/`, `__pycache__/`, `.env`, and local SQLite databases are automatically excluded.

```powershell
git init
git status
git add .
git commit -m "Initial commit: Tone Steering Service with activation steering control panel"
```

---

## Step 4: Create a Repository on GitHub
1. Log in to [GitHub](https://github.com).
2. Click the **+** icon (top right) -> **New repository**.
3. Name it `tone-steering-service`.
4. Keep **Public** (or **Private**), and **do not** initialize with README or `.gitignore` (you already have them).
5. Click **Create repository**.

---

## Step 5: Connect Local Repo and Push to GitHub
Copy your repository URL from GitHub (for example `https://github.com/<your-username>/tone-steering-service.git`) and run:

```powershell
git branch -M main
git remote add origin https://github.com/<your-username>/tone-steering-service.git
git push -u origin main
```

If prompted to sign in, complete the browser authentication window.

---

## Step 6: Verify on GitHub
Refresh your GitHub repository page in the browser. Confirm that:
- `app/`, `frontend/`, `tests/`, `docs/`, `scripts/`, `README.md`, `Dockerfile`, and `requirements.txt` are visible.
- `.venv/` and `.env` are **not** uploaded.
