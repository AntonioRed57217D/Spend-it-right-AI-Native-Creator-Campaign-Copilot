# Spend It Right — AI-Native Creator Campaign Copilot

[![EnCode 2027](https://img.shields.io/badge/EnCode%202027-IIT%20Guwahati%20%C3%97%20Live2.ai-4f46e5?style=flat-square)](https://live2.ai)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20%2B%20CQR-0d9488?style=flat-square)](https://lightgbm.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](LICENSE)

> **Live Prototype:** [https://AntonioRed57217D.github.io/spend-it-right/](https://AntonioRed57217D.github.io/spend-it-right/)

**Spend It Right** is an AI-native creator campaign decision intelligence platform built for **EnCode 2027 (UDGAM 27, IIT Guwahati × Live2.ai)**. Instead of forcing brand managers through search filters or ungrounded chatbots, it takes a plain-language campaign brief and budget and combines three cooperating ML agents into one auditable spending plan—with calibrated 80% uncertainty ranges, explicit conflict resolution, and instant natural-language replanning.

![Spend It Right — ₹10 Lakh Campaign Plan](assets/01_campaign_plan_10L.png)

---

## System Architecture

```mermaid
flowchart LR
    A["Manager Plain-Language Brief<br/>(e.g., ₹10L College Sunscreen)"] --> B1["Agent 1: Trend Scout<br/>Holt-Winters 4-Wk Forecast"]
    A --> B2["Agent 2: Influencer Intel<br/>Trained LightGBM + 80% CQR"]
    A --> B3["Agent 3: Campaign Auditor<br/>Isolation Forest + TF-IDF Fit"]
    B1 --> C["Conflict Resolver &<br/>Risk-Adjusted Optimizer"]
    B2 --> C
    B3 --> C
    C --> D["Unified Campaign Plan<br/>80% Ranges · Rejections · Replan"]
```

## Three Cooperating AI Agents

| Agent | Responsibility | ML Approach | Output in Product |
|---|---|---|---|
| **Trend Scout** | Forecast emerging vs. cooling topics | Damped Holt's linear trend (14 complete weeks) | 4-week growth rate per vertical (`Tech +24.7%`, `Youth Comedy +14.6%`, `College Ed +14.1%`, `Skincare +5.2%`, `News -15.7%`) |
| **Influencer Intel** | Predict next-post views & engagement with uncertainty | Trained LightGBM point + P10/P90 quantiles + Split CQR | Expected views/engagement, lift vs. creator median, calibrated 80% `[low, high]` interval |
| **Campaign Auditor** | Flag unusual metrics & brand mismatch | Isolation Forest (6 behavioral ratios) + TF-IDF cosine fit | Neutral pre-contract verification checks (38/183 flagged) and brand-safety filtering |

## Verified Evaluation Results (May 1 – June 13, 2018 · 2,842 Held-Out Later Posts)

Trained strictly on **11,779** pre-April 2018 public Indian YouTube posts, calibrated on **1,685** April 2018 posts, and evaluated on **2,842** held-out May–June 2018 posts (zero temporal leakage; all creators anonymized as `CR-0001`–`CR-1422`).

| Model / Baseline | Log-MAE ↓ | Log-RMSE ↓ | Log-R² ↑ | Spearman ρ ↑ |
|---|---:|---:|---:|---:|
| **Influencer Intel (LightGBM Views)** | **0.6140** | **0.8343** | **0.6032** | **0.7663** |
| Baseline 1: Creator Recent Average (5 posts) | 0.6305 | 0.8771 | 0.5615 | 0.7443 |
| Baseline 2: Zero-Shot LLM Metadata Proxy | 0.7255 | 0.9460 | 0.4899 | 0.6811 |
| **Influencer Intel (LightGBM Engagement)** | **0.6280** | **0.8657** | **0.7754** | **0.8798** |

- **80% Confidence Calibration (Check 3):** CQR improved held-out empirical coverage from `75.4%` (raw quantiles) to **`78.7%`** (target `80%`), adapting interval width from `25.5×` (cold-start 0–1 posts) to `5.2×` (15+ posts).
- **₹10,00,000 Plan Backtest (Check 4):** On identical ₹10L spend and identical simulated ₹250 CPM pricing across 382 test creators, Spend It Right matched reach (`-1.8%` views) while delivering **`+43.7%` more realized engagements** (`1.10M` vs. `766K`) across 8 vs. 5 creators.

![Model vs Baselines](assets/fig1_model_vs_baselines.png)
![10 Lakh Plan Backtest](assets/fig3_plan_backtest.png)

## Repository Structure

```text
spend-it-right/
├── .github/workflows/ci.yml          # Automated FastAPI & allocator CI check
├── app/
│   ├── main.py                       # FastAPI backend (/api/plan, /api/evaluation, /api/catalog)
│   └── static/index.html             # Interactive AI-native web UI
├── assets/                           # UI screenshots & evaluation charts
├── data/processed/                   # Anonymized dataset & 3-agent creator catalog
├── docs/
│   ├── SYSTEM_ARCHITECTURE.md        # Architecture & conflict-resolution spec
│   ├── DATASET_DOCUMENTATION.md      # Data provenance, anonymization & leakage controls
│   └── REPRODUCTION.md               # Step-by-step reproduction guide
├── evaluation/                       # Held-out JSON metrics & 220-DPI charts
├── models/                           # Trained LightGBM + Isolation Forest .joblib artifacts
├── src/
│   ├── data_prep.py                  # Phase 1: Anonymization & causal feature engineering
│   ├── train_influencer_intel.py     # Phase 2: LightGBM + CQR training & 4-check evaluation
│   ├── agents.py                     # Phase 3: Trend Scout, Influencer Intel, Campaign Auditor
│   ├── allocator.py                  # Phase 4: NL goal parser, conflict resolver & optimizer
│   ├── build_ui.py                   # Phase 5: Standalone & FastAPI UI bundler
│   └── llm_baseline_api.py           # Optional live Gemini API zero-shot baseline runner
├── Dockerfile                        # Container deployment (port 8000)
├── index.html                        # Root static entry for 1-click GitHub Pages
├── LICENSE                           # MIT License
├── README.md
├── render.yaml                       # 1-click Render deployment blueprint
└── requirements.txt
```

## Quick Start

```bash
git clone https://github.com/AntonioRed57217D/spend-it-right.git
cd spend-it-right
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000` (or open `index.html` directly in any browser).

## Privacy & Ethical Compliance
- Built strictly on public creator data; all creator handles are anonymized to `CR-0001`–`CR-1422` and raw names are excluded from the repository.
- Creator pricing uses a clearly labeled simulated INR rate card (`₹250 CPM + ₹15,000` base fee).
- Campaign Auditor flags are framed neutrally as metrics to verify prior to contracting, never accusations.
