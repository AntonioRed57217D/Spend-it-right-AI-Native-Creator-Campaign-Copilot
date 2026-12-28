"""
Phase 3: The Three Cooperating AI Agents for Spend It Right
1. Trend Scout      — Weekly time-series forecasting (Holt linear trend) on topic velocity
2. Influencer Intel — Trained LightGBM + Conformalized Quantile Regression (80% intervals)
3. Campaign Auditor — Isolation Forest anomaly detection + TF-IDF brand-fit classification

All outputs are strictly anonymized (CR-XXXX) and computed strictly as of "Today" = 2018-05-01.
"""

import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from train_influencer_intel import FEATURE_COLS, simulated_rate_inr

warnings.filterwarnings("ignore")

DATA_PATH = "spend_it_right/data/processed/posts_anonymized.parquet"
MODELS_DIR = "spend_it_right/models"
OUT_DIR = "spend_it_right/data/processed"


def holt_linear_forecast(series: np.ndarray, alpha: float = 0.45, beta: float = 0.25, steps: int = 4) -> tuple[float, float, str]:
    """Simple damped Holt's linear exponential smoothing for 4-week trend forecasting."""
    if len(series) < 3:
        return 0.0, float(series[-1]) if len(series) else 0.0, "Steady"
    level = float(series[0])
    trend = float(series[1] - series[0])
    phi = 0.88  # damping factor to prevent runaway extrapolation
    for val in series[1:]:
        prev_level = level
        level = alpha * float(val) + (1 - alpha) * (level + phi * trend)
        trend = beta * (level - prev_level) + (1 - beta) * phi * trend
    forecast_4w = max(0.0, level + sum(phi**k for k in range(1, steps + 1)) * trend)
    baseline = max(float(np.mean(series[-4:])), 1.0)
    growth_pct = ((forecast_4w - baseline) / baseline) * 100.0
    growth_pct = float(np.clip(growth_pct, -35.0, 55.0))
    if growth_pct >= 6.0:
        status = "Rising"
    elif growth_pct <= -6.0:
        status = "Cooling"
    else:
        status = "Steady"
    return round(growth_pct, 1), round(forecast_4w, 1), status


def run_trend_scout(pre_df: pd.DataFrame) -> dict:
    """Forecast 4-week topic growth using weekly volume & median-view momentum prior to 2018-05-01."""
    df = pre_df.copy()
    df["week"] = df["publish_dt"].dt.to_period("W").apply(lambda p: p.start_time)
    weeks = sorted(df["week"].unique())[-15:-1]  # last 14 COMPLETE 7-day weeks before May 1, 2018
    df = df[df["week"].isin(weeks)]

    trends = {}
    for topic, grp in df.groupby("topic"):
        wk_vol = grp.groupby("week")["post_id"].count().reindex(weeks, fill_value=0).values.astype(float)
        wk_views = grp.groupby("week")["views"].median().reindex(weeks).ffill().bfill().fillna(0).values.astype(float)

        vol_growth, _, _ = holt_linear_forecast(wk_vol)
        view_growth, _, _ = holt_linear_forecast(wk_views / 1000.0)
        composite_growth = round(0.55 * vol_growth + 0.45 * view_growth, 1)
        if composite_growth >= 5.0:
            status = "Rising"
        elif composite_growth <= -5.0:
            status = "Cooling"
        else:
            status = "Steady"

        trends[topic] = {
            "topic": topic,
            "forecast_4w_growth_pct": composite_growth,
            "volume_growth_pct": vol_growth,
            "view_velocity_pct": view_growth,
            "status": status,
            "recent_weekly_posts": [int(x) for x in wk_vol[-8:]],
            "total_pre_posts": int(len(grp)),
            "median_topic_views": int(round(grp["views"].median())),
        }
    return trends


def build_creator_catalog():
    """
    Runs all 3 agents as of 'Today' = 2018-05-01 and builds the anonymized creator
    intelligence catalog used by the FastAPI backend and standalone web prototype.
    """
    df = pd.read_parquet(DATA_PATH)
    pre_df = df[df["split"].isin(["train", "calibration"])].copy()
    test_df = df[df["split"] == "test"].copy()

    # Load trained Influencer Intel models
    model_v = joblib.load(os.path.join(MODELS_DIR, "views_point_model.joblib"))
    model_q10 = joblib.load(os.path.join(MODELS_DIR, "views_q10_model.joblib"))
    model_q90 = joblib.load(os.path.join(MODELS_DIR, "views_q90_model.joblib"))
    model_e = joblib.load(os.path.join(MODELS_DIR, "engagement_point_model.joblib"))
    with open(os.path.join(MODELS_DIR, "model_metadata.json")) as f:
        meta = json.load(f)
    cqr_margin = float(meta["cqr_margin_80"])

    # Agent 1: Trend Scout
    trends = run_trend_scout(pre_df)

    # Build creator-level feature snapshot as of 2018-05-01 (using creators with >= 3 pre-cutoff posts)
    cutoff_ts = pd.Timestamp("2018-05-01", tz="UTC")
    creator_groups = pre_df.groupby("creator_id")

    rows = []
    for cid, g in creator_groups:
        if len(g) < 3:
            continue
        g = g.sort_values("publish_dt")
        last = g.iloc[-1]
        lv = g["log_views"].values
        le = g["log_engagement"].values
        er = g["engagement_rate"].values
        k = len(g)

        primary_topic = g["topic"].mode().iloc[0]
        primary_cat_id = int(g["category_id"].mode().iloc[0])
        primary_cat_name = g["category_name"].mode().iloc[0]
        recent3_lv = float(np.mean(lv[-3:]))
        mean_lv = float(np.mean(lv))
        median_views = float(g["views"].median())
        mean_views = float(g["views"].mean())
        std_views = float(g["views"].std()) if k >= 2 else 0.0
        max_views = float(g["views"].max())

        # Tier classification based on pre-cutoff trailing median views
        if median_views < 150_000:
            tier = "Micro"
        elif median_views < 500_000:
            tier = "Mid-Tier"
        else:
            tier = "Macro"

        # Aggregate text corpus for TF-IDF brand-fit matching (anonymized titles & tags)
        corpus_text = " ".join((g["title"].tail(8) + " " + g["tags"].tail(8)).tolist())
        corpus_text = corpus_text.replace("|", " ").replace('"', " ")[:1200]

        # Feature vector for predicting next post as of 2018-05-01
        days_since = max(1.0, (cutoff_ts - last["publish_dt"]).total_seconds() / 86400.0)
        feat = {
            "category_id": primary_cat_id,
            "title_len": float(g["title_len"].median()),
            "title_word_count": float(g["title_word_count"].median()),
            "title_upper_ratio": float(g["title_upper_ratio"].median()),
            "title_has_question": int(g["title_has_question"].mean() >= 0.3),
            "title_has_excl": int(g["title_has_excl"].mean() >= 0.3),
            "title_has_digits": int(g["title_has_digits"].mean() >= 0.3),
            "tag_count": float(g["tag_count"].median()),
            "desc_len": float(g["desc_len"].median()),
            "desc_has_links": int(g["desc_has_links"].mean() >= 0.5),
            "publish_hour": int(g["publish_hour"].mode().iloc[0]),
            "publish_dow": int(g["publish_dow"].mode().iloc[0]),
            "is_weekend": int(g["is_weekend"].mean() >= 0.4),
            "comments_disabled": int(g["comments_disabled"].mean() >= 0.2),
            "ratings_disabled": int(g["ratings_disabled"].mean() >= 0.2),
            "prior_post_count": k,
            "prior_mean_log_views": mean_lv,
            "prior_median_log_views": float(np.median(lv)),
            "prior_std_log_views": float(np.std(lv)),
            "prior_recent3_log_views": recent3_lv,
            "prior_recent5_log_views": float(np.mean(lv[-5:])),
            "prior_last_log_views": float(lv[-1]),
            "prior_mean_log_eng": float(np.mean(le)),
            "prior_recent3_log_eng": float(np.mean(le[-3:])),
            "prior_mean_eng_rate": float(np.mean(er[-5:])),
            "prior_momentum": float(np.exp(recent3_lv - mean_lv)),
            "days_since_last": min(days_since, 90.0),
            "prior_topic_match_rate": float((g["topic"] == primary_topic).mean()),
            "cat_prior_log_views": float(last["cat_prior_log_views"]) if pd.notna(last["cat_prior_log_views"]) else mean_lv,
            "topic_prior_log_views": float(last["topic_prior_log_views"]) if pd.notna(last["topic_prior_log_views"]) else mean_lv,
            "topic_recent14d_count": int(last["topic_recent14d_count"]),
        }

        # Behavioral metrics for Agent 3 (Campaign Auditor Isolation Forest)
        like_rate = float(g["like_rate"].median())
        comment_to_like = float(g["comment_to_like"].median())
        dislike_to_like = float(g["dislike_to_like"].median())
        view_cv = float(std_views / max(mean_views, 1.0))
        spike_ratio = float(max_views / max(median_views, 1.0))
        disabled_rate = float(((g["comments_disabled"] == 1) | (g["ratings_disabled"] == 1)).mean())

        rows.append({
            "creator_id": cid,
            "primary_topic": primary_topic,
            "primary_category": primary_cat_name,
            "tier": tier,
            "prior_posts": k,
            "historical_median_views": int(round(median_views)),
            "historical_mean_eng_rate_pct": round(float(np.mean(er[-5:])) * 100.0, 2),
            "simulated_cost_inr": simulated_rate_inr(median_views),
            "days_since_last_post": round(days_since, 1),
            "like_rate": like_rate,
            "comment_to_like": comment_to_like,
            "dislike_to_like": dislike_to_like,
            "view_cv": view_cv,
            "spike_ratio": spike_ratio,
            "disabled_rate": disabled_rate,
            "corpus_text": corpus_text,
            "feat": feat,
        })

    cat_df = pd.DataFrame(rows)

    # Agent 2: Influencer Intel batch prediction
    X_inf = pd.DataFrame(cat_df["feat"].tolist())[FEATURE_COLS]
    pred_lv = model_v.predict(X_inf)
    pred_q10 = model_q10.predict(X_inf)
    pred_q90 = model_q90.predict(X_inf)
    pred_le = model_e.predict(X_inf)

    low_lv = np.minimum(pred_q10 - cqr_margin, pred_lv - 0.05)
    high_lv = np.maximum(pred_q90 + cqr_margin, pred_lv + 0.05)

    cat_df["pred_views"] = np.round(np.expm1(pred_lv)).astype(int)
    cat_df["pred_views_low"] = np.round(np.expm1(low_lv)).astype(int)
    cat_df["pred_views_high"] = np.round(np.expm1(high_lv)).astype(int)
    cat_df["pred_engagement"] = np.round(np.expm1(pred_le)).astype(int)
    cat_df["pred_lift_vs_usual_pct"] = np.round(
        (cat_df["pred_views"] - cat_df["historical_median_views"])
        / np.maximum(cat_df["historical_median_views"], 1) * 100.0,
        1,
    )
    cat_df["interval_ratio"] = np.round(
        cat_df["pred_views_high"] / np.maximum(cat_df["pred_views_low"], 1), 2
    )

    # Confidence label tied directly to interval ratio & post count
    def conf_label(row):
        if row["prior_posts"] >= 10 and row["interval_ratio"] <= 6.5:
            return "High"
        if row["prior_posts"] >= 5 and row["interval_ratio"] <= 10.5:
            return "Moderate"
        return "Low"

    cat_df["confidence_level"] = cat_df.apply(conf_label, axis=1)

    # Agent 3: Campaign Auditor (Isolation Forest anomaly detection)
    audit_features = ["like_rate", "comment_to_like", "dislike_to_like", "view_cv", "spike_ratio", "disabled_rate"]
    X_aud = cat_df[audit_features].fillna(0.0).values
    iso = IsolationForest(n_estimators=200, contamination=0.14, random_state=42)
    iso.fit(X_aud)
    joblib.dump(iso, os.path.join(MODELS_DIR, "campaign_auditor_iforest.joblib"))

    raw_scores = iso.decision_function(X_aud)  # lower = more anomalous
    # Normalize to 0-100 risk score (higher = more to verify)
    min_s, max_s = float(raw_scores.min()), float(raw_scores.max())
    risk_score = np.round((max_s - raw_scores) / max(max_s - min_s, 1e-6) * 100.0, 1)
    cat_df["audit_risk_score"] = risk_score
    cat_df["audit_flagged"] = (iso.predict(X_aud) == -1) | (cat_df["disabled_rate"] >= 0.25)

    # Neutral, non-accusatory audit notes (per EnCode page 9)
    p90_ctl = float(cat_df["comment_to_like"].quantile(0.90))
    p90_dtl = float(cat_df["dislike_to_like"].quantile(0.90))
    p90_spk = float(cat_df["spike_ratio"].quantile(0.90))
    p10_lr = float(cat_df["like_rate"].quantile(0.10))

    def build_audit_note(r):
        flags = []
        if r["disabled_rate"] >= 0.20:
            flags.append("comments or ratings disabled on recent posts")
        if r["spike_ratio"] >= p90_spk:
            flags.append(f"high view volatility (peak {r['spike_ratio']:.1f}x usual median)")
        if r["dislike_to_like"] >= p90_dtl:
            flags.append("elevated dislike-to-like ratio")
        if r["comment_to_like"] >= p90_ctl:
            flags.append("unusual comment-to-like ratio")
        if r["like_rate"] <= p10_lr and r["historical_median_views"] >= 150_000:
            flags.append("low like-to-view ratio relative to reach")
        if not flags and r["audit_flagged"]:
            flags.append("atypical engagement pattern detected by Isolation Forest")
        if not flags:
            return "Clean metrics — consistent engagement ratios across prior posts."
        return "Worth verifying before contracting: " + "; ".join(flags) + "."

    cat_df["audit_status"] = np.where(cat_df["audit_flagged"], "Review Flagged", "Verified Clean")
    cat_df["audit_note"] = cat_df.apply(build_audit_note, axis=1)

    # Attach Trend Scout topic forecast to each creator
    cat_df["topic_growth_4w_pct"] = cat_df["primary_topic"].map(lambda t: trends[t]["forecast_4w_growth_pct"])
    cat_df["topic_trend_status"] = cat_df["primary_topic"].map(lambda t: trends[t]["status"])

    # Attach actual May-June 2018 holdout outcome (for transparent post-hoc verification badge only; NEVER used in planning!)
    test_agg = test_df.groupby("creator_id").agg(
        actual_may_jun_posts=("views", "count"),
        actual_may_jun_mean_views=("views", "mean"),
        actual_may_jun_mean_eng=("engagement", "mean"),
    ).reset_index()
    cat_df = cat_df.merge(test_agg, on="creator_id", how="left")

    # Save full creator catalog + compact top-180 active catalog for fast UI loading
    full_records = cat_df.drop(columns=["feat"]).to_dict(orient="records")
    # Select balanced, active catalog (affordable within <= ₹6L, diverse across all 8 topics, prioritizing creators with >=4 posts)
    balanced = []
    for topic, grp in cat_df[cat_df["simulated_cost_inr"] <= 550_000].groupby("primary_topic"):
        # Sort by mix of engagement rate, activity recency, and clean/flagged diversity
        grp_s = grp.sort_values(["prior_posts", "historical_mean_eng_rate_pct"], ascending=[False, False])
        balanced.append(grp_s.head(24))
    compact_df = pd.concat(balanced, ignore_index=True).drop_duplicates(subset=["creator_id"])
    compact_records = compact_df.drop(columns=["feat"]).to_dict(orient="records")

    # Replace NaNs with None for valid JSON
    def clean_nans(recs):
        cleaned = []
        for r in recs:
            cr = {}
            for k, v in r.items():
                if isinstance(v, float) and np.isnan(v):
                    cr[k] = None
                elif isinstance(v, (np.bool_,)):
                    cr[k] = bool(v)
                elif isinstance(v, (np.integer,)):
                    cr[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    cr[k] = float(v)
                else:
                    cr[k] = v
            cleaned.append(cr)
        return cleaned

    payload = {
        "as_of_date": "2018-05-01",
        "dataset_source": "Public Indian YouTube Trending Videos (anonymized CR-XXXX)",
        "pricing_note": "Simulated INR rate card (₹250 CPM on pre-cutoff median views + ₹15,000 base fee)",
        "trends": trends,
        "creators": clean_nans(compact_records),
        "total_catalog_creators": len(full_records),
    }
    out_json = os.path.join(OUT_DIR, "creator_intelligence_catalog.json")
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Built 3-Agent Creator Intelligence Catalog: {len(compact_records)} active creators across {len(trends)} topics.")
    print("Trend Scout 4-Week Forecasts:")
    for t, info in sorted(trends.items(), key=lambda x: x[1]["forecast_4w_growth_pct"], reverse=True):
        print(f"  {t:28s}: {info['forecast_4w_growth_pct']:+5.1f}% ({info['status']})")
    print(f"Campaign Auditor Flagged Creators in active pool: {int(compact_df['audit_flagged'].sum())} / {len(compact_df)}")


if __name__ == "__main__":
    build_creator_catalog()
