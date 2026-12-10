# PhishGuard — Real-Time URL Phishing & Lexical Anomaly Detector

PhishGuard is a containerized machine learning microservice that scores URLs for phishing risk in real time using 22 lexical and statistical features (Shannon entropy, subdomain depth, IP-address hosting, suspicious tokens, digit ratios, TLD risk, and brand-impersonation signals).

It serves both a JSON REST API (`/predict`, `/health`, `/metrics`, `/docs`) and a single-page dark-mode web UI at `/` for instant inspection of risk scores, inference latency, and top triggering features.

---

## Tech Stack

- **Language & Package Manager:** Python 3.12 + [`uv`](https://docs.astral.sh/uv/) (`src/` layout)
- **Web & Validation:** FastAPI, Pydantic v2, Uvicorn
- **Machine Learning:** `scikit-learn` (`RandomForestClassifier`), `joblib`, `numpy`
- **Testing & Linting:** `pytest`, `httpx`, `ruff`
- **Container & CI/CD:** Multi-stage `Dockerfile`, Docker Compose, GitHub Actions, GitHub Container Registry (GHCR), Render

---

## Project Structure

```text
PhishGuard/
├── .github/
│   └── workflows/
│       ├── ci.yml           # Runs on PRs to dev or main
│       └── cd.yml           # Runs on merge/push to main
├── src/
│   └── phishguard/
│       ├── __init__.py
│       ├── features.py      # 22 lexical URL feature extractors
│       ├── train.py         # Deterministic dataset generator + model training
│       ├── predictor.py     # Model loader, inference timing & trigger attribution
│       ├── main.py          # FastAPI app serving UI + REST endpoints
│       └── static/
│           └── index.html   # Single-page dark-mode web UI
├── tests/
│   ├── test_api.py          # Endpoint, schema validation & edge-case tests
│   └── test_model.py        # ML validation gates (F1, ROC-AUC, sanity, latency)
├── Dockerfile               # Multi-stage uv build, non-root user, HEALTHCHECK
├── docker-compose.yml       # Local container run configuration
├── .dockerignore
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Local Development

### 1. Install `uv` and sync dependencies

```bash
uv sync
```

### 2. Train the model and generate artifacts

```bash
uv run python -m phishguard.train
```

This creates `artifacts/model.joblib` and `artifacts/metrics.json`.

### 3. Run linting and automated tests

```bash
uv run ruff check src tests
uv run pytest -v
```

### 4. Start the API & Web UI locally

```bash
uv run uvicorn phishguard.main:app --host 0.0.0.0 --port 8000 --reload
```

Open:
- Web UI: `http://localhost:8000/`
- Swagger Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### 5. Run with Docker

```bash
docker compose up --build
```

Or build and run directly:

```bash
docker build -t phishguard:local .
docker run -d --name phishguard -p 8000:8000 phishguard:local
curl -f http://localhost:8000/health
```

---

## API Usage

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "http://192.168.1.10/secure-paypal-login-verify.xyz/update"}'
```

Example response fields:
- `is_phishing`: boolean (`true` / `false`)
- `label`: `"phishing"` or `"benign"`
- `risk_score`: probability in `[0.0, 1.0]`
- `risk_level`: `"low"`, `"medium"`, or `"high"`
- `latency_ms`: single-URL inference time in milliseconds
- `top_triggers`: top 5 contributing lexical features
- `features`: all 22 extracted lexical feature values

---

## Git Branching Strategy (`main`, `dev`, `feature/*`)

All work follows a three-tier branching workflow:

```text
feature/*  ──(PR + CI)──▶  dev  ──(PR + CI)──▶  main  ──(CD)──▶  GHCR + Render
```

### Initial Repository Branch Setup

```bash
# Ensure main is pushed
git checkout -b main
git add .
git commit -m "chore: initial PhishGuard microservice setup"
git push -u origin main

# Create and push the integration branch
git checkout -b dev
git push -u origin dev

# Start new work on short-lived feature branches from dev
git checkout -b feature/ml-pipeline dev
```

### Day-to-Day Feature Workflow

```bash
# 1. Branch off dev
git checkout dev
git pull origin dev
git checkout -b feature/<task-name>

# 2. Commit changes and push
git add .
git commit -m "feat: describe change"
git push -u origin feature/<task-name>

# 3. Open a Pull Request into `dev` on GitHub (triggers CI)
# 4. Once `dev` is verified, open a Pull Request from `dev` into `main` (triggers CI)
# 5. Merging into `main` triggers CD (GHCR push + Render redeploy)
```

---

## GitHub Branch Protection Rules

Configure protection on **GitHub → Repository → Settings → Branches → Add branch protection rule**:

1. **Branch name pattern:** `main`
   - Check **Require a pull request before merging** (require at least 1 approval if collaborating).
   - Check **Require status checks to pass before merging**.
   - Search for and select status check: **`CI - Code & ML Validation`**.
   - Check **Require branches to be up to date before merging**.
2. *(Optional)* Add the same rule for **`dev`** so feature branches must also pass **`CI - Code & ML Validation`** before merging into integration.

---

## CI/CD Architecture

### Continuous Integration (`.github/workflows/ci.yml`)
Triggered on `pull_request` targeting `dev` or `main`:
1. Installs dependencies via `uv sync --frozen`.
2. Lints code with `ruff check src tests`.
3. Runs `uv run python -m phishguard.train`.
4. Executes `uv run pytest -v` (API schema/edge tests + ML gates: `F1 >= 0.85`, `ROC-AUC >= 0.90`, sanity checks, latency `< 50ms`).
5. Builds the multi-stage Docker image and verifies `/health` and `/predict` against the running container.

### Continuous Deployment (`.github/workflows/cd.yml`)
Triggered on `push` to `main` (after PR approval and merge):
1. Logs into `ghcr.io` using `${{ secrets.GITHUB_TOKEN }}`.
2. Builds and pushes `ghcr.io/<github-username>/phishguard:latest` and `:<commit-sha>`.
3. Sends a `POST` request to `${{ secrets.RENDER_DEPLOY_HOOK_URL }}` to redeploy the live service.

---

## Render Free-Tier Deployment Guide

1. Sign in to [Render](https://render.com/) and create a **New → Web Service**.
2. Connect your `Yeva916/PhishGuard` GitHub repository:
   - **Branch:** `main`
   - **Runtime:** `Docker`
   - **Instance Type:** `Free`
3. Deploy the initial service once so Render builds from `Dockerfile`.
4. Open the Render service **Settings**:
   - Set **Auto-Deploy** to **No** (so GitHub Actions deploys only after CI passes).
   - Copy the **Deploy Hook** URL.
5. In GitHub, open **Repository → Settings → Secrets and variables → Actions → New repository secret**:
   - **Name:** `RENDER_DEPLOY_HOOK_URL`
   - **Value:** paste the Render Deploy Hook URL.
6. Merge a PR into `main` to verify `.github/workflows/cd.yml` pushes the image to GHCR and triggers the live Render redeploy automatically.

print("hello")