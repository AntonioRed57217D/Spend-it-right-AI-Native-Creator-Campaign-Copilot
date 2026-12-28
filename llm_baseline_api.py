"""
Optional Live Gemini API Zero-Shot Baseline Evaluator (Check 2).
Usage:
    GEMINI_API_KEY=your_key python3 src/llm_baseline_api.py --n 100
Evaluates a zero-shot LLM given the exact same pre-publication metadata and
creator history summary as Influencer Intel, without training on historical posts.
"""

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
        f"Return ONLY a JSON object: {{"predicted_views": <integer>}}"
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
