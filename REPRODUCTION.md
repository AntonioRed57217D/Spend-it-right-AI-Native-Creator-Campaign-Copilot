# Reproduction Instructions

## 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Download Public Dataset
```bash
mkdir -p data/raw
curl -L -o data/raw/INvideos.csv \
  "https://raw.githubusercontent.com/MayurDeshmukh10/youtube_analysis/master/INvideos.csv"
```

## 3. Run End-to-End Pipeline
```bash
# Phase 1: Clean, anonymize (CR-XXXX), and compute strictly causal temporal features
python3 src/data_prep.py

# Phase 2: Train LightGBM + CQR models and run all 4 EnCode evaluation checks + charts
python3 src/train_influencer_intel.py

# Phase 3: Run Trend Scout, Influencer Intel, and Campaign Auditor (Isolation Forest)
PYTHONPATH=src python3 src/agents.py

# Phase 4: Build standalone + FastAPI UI bundle
python3 src/build_ui.py
```

## 4. Launch Live Prototype Locally
```bash
uvicorn app.main:app --reload --port 8000
```
Visit `http://localhost:8000` in your browser.
