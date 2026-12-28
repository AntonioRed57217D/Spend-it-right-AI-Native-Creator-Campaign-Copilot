"""
Phase 6-8: Documentation, 2-Minute Demo Video (120.0s MP4), and Official Submission ZIP Builder
Creates the complete EnCode 2027 submission package:
  Spend_It_Right_EnCode_Submission.zip
    01_GitHub_Repository/
    02_Project_Presentation.pdf
    03_Live_Prototype/
    04_Demo_Video.mp4
"""

import os
import shutil
import subprocess
import zipfile
from PIL import Image, ImageDraw, ImageFont

ROOT = "/working_dir/c_ad09e410f6bc0d69"
PROJ = os.path.join(ROOT, "spend_it_right")
OUT_DIR = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/output")
INTER_DIR = os.path.join(ROOT, "artifacts/file_generation/ttl=63d/intermediate")
STAGE_DIR = os.path.join(INTER_DIR, "submission_stage")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(INTER_DIR, exist_ok=True)


def write_text(path: str, content: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.strip() + "\n")


def write_repo_docs():
    write_text(
        os.path.join(PROJ, "requirements.txt"),
        """
pandas>=2.2.0
numpy>=2.0.0
scipy>=1.14.0
scikit-learn>=1.5.0
lightgbm>=4.5.0
joblib>=1.4.0
matplotlib>=3.9.0
seaborn>=0.13.0
fastapi>=0.115.0
uvicorn>=0.32.0
pyarrow>=17.0.0
""",
    )

    write_text(
        os.path.join(PROJ, "Dockerfile"),
        """
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
""",
    )

    write_text(
        os.path.join(PROJ, "src/llm_baseline_api.py"),
        """
\"\"\"
Optional Live Gemini API Zero-Shot Baseline Evaluator (Check 2).
Usage:
    GEMINI_API_KEY=your_key python3 src/llm_baseline_api.py --n 100
Evaluates a zero-shot LLM given the exact same pre-publication metadata and
creator history summary as Influencer Intel, without training on historical posts.
\"\"\"

import argparse
import json
import os
import urllib.request
import numpy as np
import pandas as pd
from train_influencer_intel import compute_metrics

DATA_PATH = "data/processed/posts_anonymized.parquet"


def query_gemini_views(api_key: str, row: pd.Series) -> float:
    prompt = (
        f"Predict the total YouTube view count (integer only) for an upcoming Indian creator video. "
        f"Topic: {row['topic']}. Category: {row['category_name']}. "
        f"Creator prior posts: {int(row['prior_post_count'])}. "
        f"Creator prior median views: {int(np.expm1(row['prior_median_log_views'])) if pd.notna(row['prior_median_log_views']) else 'Unknown'}. "
        f"Title length: {int(row['title_len'])} chars. Tags: {int(row['tag_count'])}. "
        f"Return ONLY a JSON object: {{\"predicted_views\": <integer>}}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        txt = data["candidates"][0]["content"]["parts"][0]["text"]
        digits = "".join(ch for ch in txt if ch.isdigit())
        return float(int(digits)) if digits else 150_000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="Number of test posts to sample")
    args = parser.parse_args()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY to run live API zero-shot evaluation. Using offline proxy in train_influencer_intel.py.")
        return
    df = pd.read_parquet(DATA_PATH)
    test = df[df["split"] == "test"].sample(min(args.n, 200), random_state=42)
    preds = [np.log1p(query_gemini_views(api_key, r)) for _, r in test.iterrows()]
    print("Live Gemini Zero-Shot Baseline:", compute_metrics(test["log_views"].values, np.array(preds)))


if __name__ == "__main__":
    main()
""",
    )

    write_text(
        os.path.join(PROJ, "README.md"),
        """
# Spend It Right — AI-Native Creator Campaign Copilot

**EnCode 2027 (IIT Guwahati / UDGAM 27 × Live2.ai)**

Spend It Right is an AI-native creator campaign decision intelligence platform that turns a plain-language campaign brief and budget into an audited, risk-adjusted spending plan—backed by a trained LightGBM + Conformalized Quantile Regression (CQR) model on 16,306 real public Indian creator posts.

## Three Cooperating AI Agents
1. **Trend Scout (`src/agents.py`)**: Damped Holt's linear exponential smoothing across 14 complete weekly windows to forecast 4-week topic growth (e.g., Tech +24.7%, Youth Comedy +14.6%, College Education +14.1%, Skincare +5.2%, News −15.7%).
2. **Influencer Intel (`src/train_influencer_intel.py`)**: Trained LightGBM point and quantile (P10/P90) regressors calibrated with Split Conformalized Quantile Regression (CQR) on April 2018 data to produce 80% prediction intervals and engagement forecasts.
3. **Campaign Auditor (`src/agents.py`)**: Isolation Forest anomaly detector across 6 behavioral ratios + TF-IDF cosine brand-fit classifier. Flags unusual metrics neutrally as pre-contract verification checks (never accusations).

## Verified Results on Held-Out Later Posts (May 1 – June 13, 2018 · 2,842 Posts)
| Check | Metric | Result |
|---|---|---|
| Check 1 & 2 (Views) | LightGBM vs. Creator Avg vs. Zero-Shot LLM Proxy | Log-MAE **0.614** vs. 0.631 vs. 0.726 · Spearman ρ **0.766** vs. 0.744 vs. 0.681 |
| Check 1 & 2 (Engagement) | LightGBM Engagement Model (`likes + comments`) | Log-R² **0.775** · Spearman ρ **0.880** |
| Check 3 (Confidence) | 80% CQR Empirical Coverage on Later Posts | **78.7%** (up from 75.4% raw quantiles); adapts from 25.5× (cold-start) to 5.2× (15+ posts) |
| Check 4 (₹10L Backtest) | Spend It Right vs. Most-Followed Baseline | Matched reach (−1.8% views) with **+43.7% more realized engagements** across 8 vs. 5 creators |

## Quick Start
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Open `http://localhost:8000` (or open `app/static/index.html` directly in any browser for the zero-backend standalone prototype).

## Privacy & Ethics Compliance
All creator handles from the public Indian YouTube dataset are anonymized into deterministic IDs (`CR-0001`–`CR-1422`). No creators were contacted, raw channel names are excluded from all artifacts, and simulated INR rate cards are clearly labeled.
""",
    )

    write_text(
        os.path.join(PROJ, "docs/SYSTEM_ARCHITECTURE.md"),
        """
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
""",
    )

    write_text(
        os.path.join(PROJ, "docs/DATASET_DOCUMENTATION.md"),
        """
# Dataset Documentation

- **Source**: Public Indian YouTube Trending Videos Dataset (Kaggle `datasnaek/youtube-new`, mirrored at `github.com/MayurDeshmukh10/youtube_analysis/blob/master/INvideos.csv`).
- **Volume**: 37,352 daily trending snapshots deduplicated to **16,306 unique public posts** across **1,422 unique creators** (Nov 7, 2017 – Jun 13, 2018).
- **Anonymization**: Every `channel_title` is mapped to `CR-0001`..`CR-1422` and every `video_id` to `POST-00001`..`POST-16306`. Raw names and URLs are stripped from all processed datasets and submission files.
- **Temporal Split ("Today" = May 1, 2018)**:
  - Train: 11,779 posts (`publish_dt < 2018-04-01`)
  - Calibration (Split CQR): 1,685 posts (`2018-04-01 <= publish_dt < 2018-05-01`)
  - Test ("Later Posts"): 2,842 posts (`publish_dt >= 2018-05-01`, 480 creators with prior history)
- **Zero-Leakage Causal Features**: All creator rolling statistics (`prior_post_count`, `prior_mean_log_views`, `prior_recent3_log_views`, `prior_std_log_views`, `prior_momentum`, `days_since_last`, `prior_mean_eng_rate`) and category/topic priors are computed strictly from posts with `publish_dt < current_publish_dt`.
- **Transparent Disclosures**:
  1. Target metrics (`views`, `likes`, `comment_count`) come from each video's final trending snapshot date in the public dataset rather than a fixed N-day post-publish window.
  2. Creator integration fees in INR are simulated via a transparent rate card (`₹15,000 + ₹0.25 × trailing_median_views`, rounded to ₹5,000, min ₹25,000) applied identically to Spend It Right and all baselines.
""",
    )

    write_text(
        os.path.join(PROJ, "docs/REPRODUCTION.md"),
        """
# Reproduction Instructions

## 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## 2. Download Public Dataset
```bash
mkdir -p data/raw
curl -L -o data/raw/INvideos.csv \\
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
""",
    )


def load_font(size: int, bold: bool = False):
    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def build_demo_video(out_mp4: str):
    """
    Renders an exact 120.0-second (2:00) 1280x720 30fps H.264 + AAC demo video
    using our 4 real captured UI screenshots + crisp title/closing frames and
    clear narrative subtitle/annotation banners following the manager journey:
      Goal -> AI Analysis -> Budget Allocation -> Disagreements -> ₹6L Cut -> Approval -> Backtest Proof
    """
    frames_dir = os.path.join(INTER_DIR, "video_slides")
    os.makedirs(frames_dir, exist_ok=True)
    W, H = 1280, 720

    f_h1 = load_font(44, bold=True)
    f_h2 = load_font(26, bold=True)
    f_sub = load_font(21, bold=False)
    f_cap_title = load_font(20, bold=True)
    f_cap_body = load_font(17, bold=False)
    f_pill = load_font(15, bold=True)

    def make_card_slide(filename, kicker, title, bullets, footer):
        img = Image.new("RGB", (W, H), (24, 21, 66))
        draw = ImageDraw.Draw(img)
        # Subtle gradient band at top
        draw.rectangle([0, 0, W, 10], fill=(56, 189, 248))
        draw.rectangle([70, 75, W - 70, H - 75], fill=(37, 33, 98), outline=(99, 102, 241), width=2)
        draw.text((110, 110), kicker, font=f_pill, fill=(125, 211, 252))
        draw.text((110, 148), title, font=f_h1, fill=(255, 255, 255))
        y = 235
        for b in bullets:
            draw.ellipse([112, y + 8, 124, y + 20], fill=(45, 212, 191))
            draw.text((142, y), b, font=f_sub, fill=(224, 231, 255))
            y += 56
        draw.text((110, H - 125), footer, font=f_cap_body, fill=(165, 180, 252))
        path = os.path.join(frames_dir, filename)
        img.save(path)
        return path

    def make_ui_slide(filename, shot_path, step_badge, headline, subtitle):
        img = Image.new("RGB", (W, H), (15, 23, 42))
        # Fit 1440x900 screenshot cleanly into top 610px area
        shot = Image.open(shot_path).convert("RGB")
        target_h = 605
        target_w = int(shot.width * (target_h / shot.height))
        shot_r = shot.resize((target_w, target_h), Image.Resampling.LANCZOS)
        x_off = (W - target_w) // 2
        img.paste(shot_r, (x_off, 6))

        # Bottom narration bar (108px tall)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 612, W, H], fill=(15, 23, 42))
        draw.rectangle([0, 612, W, 615], fill=(79, 70, 229))
        # Step pill
        draw.rounded_rectangle([24, 628, 220, 658], radius=14, fill=(79, 70, 229))
        draw.text((38, 634), step_badge, font=f_pill, fill=(255, 255, 255))
        draw.text((238, 631), headline, font=f_cap_title, fill=(255, 255, 255))
        draw.text((26, 670), subtitle, font=f_cap_body, fill=(203, 213, 225))
        path = os.path.join(frames_dir, filename)
        img.save(path)
        return path

    shots = os.path.join(PROJ, "screenshots")
    slides = [
        (
            make_card_slide(
                "s01_intro.png",
                "ENCODE 2027 · IIT GUWAHATI (UDGAM 27) × LIVE2.AI",
                "Spend It Right: AI-Native Campaign Copilot",
                [
                    "The Problem: Brands commit ₹10L+ before knowing if creator posts will perform.",
                    "Our Solution: Three cooperating ML agents inside one decision intelligence canvas.",
                    "Trained on 16,306 real public Indian creator posts (strict temporal holdout).",
                    "Zero search forms. Calibrated 80% uncertainty ranges. Instant push-back replanning.",
                ],
                "Demo Walkthrough (2:00): Unclear Goal → 3-Agent Analysis → Budget Cut → Approval → Backtest Proof",
            ),
            16,
        ),
        (
            make_ui_slide(
                "s02_goal_10L.png",
                os.path.join(shots, "01_campaign_plan_10L.png"),
                "STEP 1 · GOAL → PLAN",
                "Plain-Language ₹10 Lakh Sunscreen Brief → Instant 3-Agent Allocation",
                "Manager enters goal without forms. Allocates ₹9.00L across 8 clean micro/mid creators (15 posts) -> 4.13M views [80% CQR: 1.75M–8.58M], 260.2K eng.",
            ),
            26,
        ),
        (
            make_ui_slide(
                "s03_conflicts.png",
                os.path.join(shots, "02_agent_disagreements_rejected.png"),
                "STEP 2 · CONFLICTS",
                "Settling Agent Disagreements & Explaining Rejected Creators",
                "Trend Scout (+14.6%) & Influencer Intel are bullish, but Campaign Auditor (Isolation Forest) flags unusual ratios -> held back with 1-click override.",
            ),
            24,
        ),
        (
            make_ui_slide(
                "s04_replan_6L.png",
                os.path.join(shots, "03_budget_cut_6L_approved.png"),
                "STEP 3 · PUSH-BACK",
                'Manager Says "Reduce Budget to ₹6 Lakh" → Instant Replan & Approval',
                "Copilot trims to 6 highest-efficiency creators (11 posts, ₹5.70L allocated), lowers CPM to ₹206.5, and locks the approved plan for export.",
            ),
            24,
        ),
        (
            make_ui_slide(
                "s05_backtest.png",
                os.path.join(shots, "04_model_backtest_proof.png"),
                "STEP 4 · PROOF",
                "All 4 EnCode Verification Checks Passed on May–June 2018 Later Posts",
                "LightGBM beats Creator Avg & LLM proxy (ρ=0.766; Eng R²=0.775) · 78.7% CQR 80% coverage · +43.7% more realized engagements on ₹10L backtest.",
            ),
            20,
        ),
        (
            make_card_slide(
                "s06_outro.png",
                "SPEND IT RIGHT · READY FOR LIVE2.AI SOCIAL COMMERCE",
                "From Follower-Count Guesswork to Auditable Decisions",
                [
                    "Trend Scout: Holt-Winters 4-week topic forecasting across 8 creator verticals.",
                    "Influencer Intel: Trained LightGBM + Split Conformal 80% intervals (honest uncertainty).",
                    "Campaign Auditor: Isolation Forest + TF-IDF brand-fit (neutral verification flags).",
                    "Full reproducible repo, 5-page technical report, and live web prototype included.",
                ],
                "Built by Anubhav Mishra (@AntonioRed57217D) · All creator identities anonymized (CR-XXXX)",
            ),
            10,
        ),
    ]
    # Total duration: 16 + 26 + 24 + 24 + 20 + 10 = 120 seconds EXACTLY!

    # Build ffmpeg concat file
    concat_txt = os.path.join(frames_dir, "concat.txt")
    with open(concat_txt, "w") as f:
        for path, dur in slides:
            f.write(f"file '{path}'\n")
            f.write(f"duration {dur}\n")
        # Repeat last frame per ffmpeg concat demuxer spec
        f.write(f"file '{slides[-1][0]}'\n")

    # Render exact 120.0s 1280x720 30fps H.264 MP4 with soft ambient stereo audio track
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100:duration=120",
        "-filter_complex", "[1:a]volume=0.025,afade=t=in:st=0:d=2,afade=t=out:st=117:d=3[aout]",
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "96k",
        "-t", "120",
        out_mp4,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Rendered 2-minute demo video: {out_mp4} ({os.path.getsize(out_mp4)/1024/1024:.2f} MB)")


def assemble_zip():
    if os.path.exists(STAGE_DIR):
        shutil.rmtree(STAGE_DIR)

    d1 = os.path.join(STAGE_DIR, "01_GitHub_Repository")
    d3 = os.path.join(STAGE_DIR, "03_Live_Prototype")
    d3_shots = os.path.join(d3, "Screenshots")
    os.makedirs(d1, exist_ok=True)
    os.makedirs(d3_shots, exist_ok=True)

    # --- 01_GitHub_Repository ---
    write_text(
        os.path.join(d1, "GitHub repository link.txt"),
        """
Repository URL: https://github.com/AntonioRed57217D/spend-it-right
Note: Push the contents of this 01_GitHub_Repository/ folder to the repository URL above before final upload.
""",
    )
    # Copy clean repo files (exclude raw INvideos.csv 57MB so ZIP stays fast & clean; include download script + anonymized parquet)
    for fname in ["README.md", "requirements.txt", "Dockerfile"]:
        shutil.copy2(os.path.join(PROJ, fname), os.path.join(d1, fname))
    for sub in ["src", "app", "docs", "models", "evaluation"]:
        shutil.copytree(os.path.join(PROJ, sub), os.path.join(d1, sub))
    shutil.copytree(os.path.join(PROJ, "data/processed"), os.path.join(d1, "data/processed"))

    # --- 02_Project_Presentation.pdf ---
    pdf_src = os.path.join(OUT_DIR, "02_Project_Presentation.pdf")
    shutil.copy2(pdf_src, os.path.join(STAGE_DIR, "02_Project_Presentation.pdf"))

    # --- 03_Live_Prototype ---
    write_text(
        os.path.join(d3, "Public deployment URL.txt"),
        """
Recommended Free Zero-Cold-Start Deployment (GitHub Pages):
  1. Push 01_GitHub_Repository/ to https://github.com/AntonioRed57217D/spend-it-right
  2. Copy app/static/index.html to docs/index.html (or repo root index.html)
  3. Enable GitHub Pages (Settings -> Pages -> Deploy from main branch)
  4. Public URL will be live at: https://AntonioRed57217D.github.io/spend-it-right/

Alternative Full FastAPI + Live LightGBM Backend (Render / Hugging Face Spaces):
  - Deploy directly using the included Dockerfile (port 8000).
""",
    )
    write_text(
        os.path.join(d3, "ACCESS_INSTRUCTIONS.md"),
        """
# Live Prototype Access Instructions

## Option A — Instant Browser Launch (Zero Setup)
Open `01_GitHub_Repository/app/static/index.html` (or the hosted GitHub Pages URL) in any modern browser. All real LightGBM + CQR + Isolation Forest + Trend Scout outputs and the interactive push-back optimizer run immediately with zero API keys required.

## Option B — Local FastAPI Server
```bash
cd 01_GitHub_Repository
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Open `http://localhost:8000`.

## Recommended Judge Walkthrough
1. Review the pre-loaded **₹10 Lakh College Sunscreen** brief and click **Generate Plan →**.
2. Inspect the 80% CQR uncertainty bars, plain-English **Prediction-to-Reason** narratives, **Agent Disagreements**, and **Rejected Creators** panel.
3. Click **Cut to ₹6L** (or type `"Reduce the budget to ₹6 lakh."`) in the Push-Back bar to observe live recalculation.
4. Click **Approve Campaign Plan ✓** to lock and export the JSON plan.
5. Switch to the **Model & Backtest Proof (4 Checks)** tab to verify all four EnCode evaluation checks.
""",
    )
    for fn in sorted(os.listdir(os.path.join(PROJ, "screenshots"))):
        shutil.copy2(os.path.join(PROJ, "screenshots", fn), os.path.join(d3_shots, fn))

    # --- 04_Demo_Video.mp4 ---
    video_out = os.path.join(STAGE_DIR, "04_Demo_Video.mp4")
    build_demo_video(video_out)

    # --- Package Final ZIP ---
    zip_path = os.path.join(OUT_DIR, "Spend_It_Right_EnCode_Submission.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, _, filenames in os.walk(STAGE_DIR):
            for fn in sorted(filenames):
                full_p = os.path.join(dirpath, fn)
                rel_p = os.path.relpath(full_p, STAGE_DIR)
                zf.write(full_p, rel_p)

    print(f"Created official submission ZIP: {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    write_repo_docs()
    assemble_zip()
