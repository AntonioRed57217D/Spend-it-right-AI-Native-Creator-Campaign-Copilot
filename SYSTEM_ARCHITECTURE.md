# System Architecture — Spend It Right

## End-to-End Data & Decision Flow
1. **Natural-Language Brief Interpreter (`src/allocator.py`)**: Extracts budget (INR lakh/crore), target topics, primary objective (engagement/conversions vs. reach), tier preferences, and push-back overrides (`Reduce budget to ₹6 lakh`, `Why not CR-XXXX?`, `Exclude/Include CR-XXXX`) without search forms.
2. **Agent 1 — Trend Scout (`src/agents.py`)**: Aggregates 14 complete 7-day weeks prior to May 1, 2018 per topic and fits damped Holt's linear trend (`alpha=0.45, beta=0.25, phi=0.88`) to forecast 4-week volume and view velocity.
3. **Agent 2 — Influencer Intel (`src/train_influencer_intel.py`)**: Runs four trained LightGBM models (`views_point_model.joblib`, `views_q10_model.joblib`, `views_q90_model.joblib`, `engagement_point_model.joblib`) plus the April-2018 CQR calibration margin (`+0.0594` log-views).
4. **Agent 3 — Campaign Auditor (`src/agents.py`)**: Runs a fitted `IsolationForest(n_estimators=200, contamination=0.14)` (`campaign_auditor_iforest.joblib`) over 6 behavioral ratios (`like_rate`, `comment_to_like`, `dislike_to_like`, `view_cv`, `spike_ratio`, `disabled_rate`) alongside TF-IDF cosine brand-fit scoring.
5. **Conflict Resolver & Budget Optimizer (`src/allocator.py`)**:
   - Explicitly detects disagreements where Trend Scout and Influencer Intel are bullish but Campaign Auditor flags anomalies or brand mismatch.
   - Applies risk discounting (55% standard, 90% strict-clean), enforces a 45% single-creator concentration cap, and optimizes risk-adjusted value per INR across 1–2 posts per creator.
   - Surfaces plain-English rationales, rejected creators with opportunity costs, and honest uncertainty caveats.
6. **Serving Layer (`app/main.py` & `app/static/index.html`)**: FastAPI REST endpoints (`/api/plan`, `/api/evaluation`, `/api/catalog`) plus a self-contained single-page Decision Intelligence UI that deploys identically via Docker/Render or static GitHub Pages.
