"""
Phase 1: Data Preparation & Anonymization for Spend It Right (EnCode 2027)
Source: Public Indian YouTube Trending Videos Dataset (Kaggle datasnaek/youtube-new,
        mirrored at github.com/MayurDeshmukh10/youtube_analysis/blob/master/INvideos.csv).

Key guarantees:
1. Strict creator anonymization: every channel_title is replaced by CR-XXXX.
   Raw channel names are never written to processed outputs.
2. Zero temporal leakage: all creator history and category trend features are computed
   strictly from posts published BEFORE each post's publish_time.
3. Transparent disclosure: post outcomes (views, likes, comments) are from the latest
   trending snapshot in the public dataset; simulated INR creator rate cards are
   explicitly flagged as simulated.
"""

import json
import os
import re
import numpy as np
import pandas as pd

RAW_PATH = "spend_it_right/data/raw/INvideos.csv"
OUT_DIR = "spend_it_right/data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

CATEGORY_MAP = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
    29: "Nonprofits & Activism",
    30: "Movies",
    43: "Shows",
}

# Topic keyword taxonomy for Trend Scout & Campaign Auditor brand-fit classification
TOPIC_KEYWORDS = {
    "Skincare & Beauty": [
        "skin", "skincare", "sunscreen", "spf", "makeup", "beauty", "glow", "acne",
        "face", "hair", "routine", "cream", "serum", "grooming", "fashion", "style",
        "dermat", "lotion", "moisturizer", "summer", "tan", "tutorial", "diy", "care"
    ],
    "College & Youth Education": [
        "college", "student", "exam", "study", "campus", "hostel", "university",
        "tips", "career", "jee", "neet", "upsc", "learn", "motivation", "class",
        "school", "tutorial", "guide", "hack", "productivity", "youth"
    ],
    "Lifestyle & Daily Vlogs": [
        "vlog", "daily", "day in", "routine", "lifestyle", "travel", "food", "recipe",
        "shopping", "haul", "review", "morning", "weekend", "family", "friends", "home"
    ],
    "Youth Comedy & Relatable": [
        "comedy", "funny", "sketch", "prank", "roast", "college life", "friends",
        "standup", "meme", "parody", "relatable", "hostel", "school", "fun", "laugh"
    ],
    "Tech & Gadgets": [
        "tech", "phone", "smartphone", "unboxing", "review", "gadget", "laptop",
        "earbuds", "camera", "app", "android", "iphone", "comparison", "specs", "best"
    ],
    "Fitness & Sports": [
        "fitness", "workout", "gym", "cricket", "ipl", "sports", "health", "diet",
        "yoga", "running", "outdoor", "match", "training", "weight"
    ],
    "Music & Entertainment": [
        "song", "music", "trailer", "teaser", "official", "movie", "film", "dance",
        "episode", "promo", "serial", "bollywood", "tollywood", "album", "video song"
    ],
    "News & Politics": [
        "news", "breaking", "live", "modi", "politics", "election", "government",
        "debate", "arrest", "crime", "court", "minister", "scam", "protest", "police"
    ],
}


def classify_topic(title: str, tags: str, cat_name: str) -> str:
    text = f"{title} {tags}".lower()
    scores = {}
    for topic, kws in TOPIC_KEYWORDS.items():
        scores[topic] = sum(1 for kw in kws if kw in text)

    # Category priors when keyword match is tied or weak
    cat_default = {
        "Howto & Style": "Skincare & Beauty",
        "Education": "College & Youth Education",
        "People & Blogs": "Lifestyle & Daily Vlogs",
        "Comedy": "Youth Comedy & Relatable",
        "Science & Technology": "Tech & Gadgets",
        "Sports": "Fitness & Sports",
        "News & Politics": "News & Politics",
        "Music": "Music & Entertainment",
        "Entertainment": "Music & Entertainment",
        "Film & Animation": "Music & Entertainment",
        "Shows": "Music & Entertainment",
    }.get(cat_name, "Lifestyle & Daily Vlogs")

    best_topic = max(scores, key=scores.get)
    if scores[best_topic] == 0:
        return cat_default
    if scores[best_topic] == 1 and cat_name in ("Howto & Style", "Education", "Science & Technology", "News & Politics"):
        # Give slight tie-break priority to strong category match
        if scores.get(cat_default, 0) >= 1:
            return cat_default
    return best_topic


def build_dataset():
    print("Loading raw INvideos.csv...")
    raw = pd.read_csv(RAW_PATH, low_memory=False)
    raw["publish_dt"] = pd.to_datetime(raw["publish_time"], errors="coerce", utc=True)
    raw["trend_dt"] = pd.to_datetime(raw["trending_date"], format="%y.%d.%m", errors="coerce", utc=True)
    raw = raw.dropna(subset=["publish_dt", "trend_dt", "channel_title", "views"]).copy()

    # Keep latest trending snapshot per unique video_id
    raw = raw.sort_values(["video_id", "trend_dt"])
    df = raw.drop_duplicates(subset=["video_id"], keep="last").copy()

    # Filter to main longitudinal window (Nov 2017 - Jun 2018) to avoid sparse 2017-early outliers
    df = df[df["publish_dt"] >= pd.Timestamp("2017-11-01", tz="UTC")].copy()
    df = df[df["views"] > 0].copy()
    df = df.sort_values(["publish_dt", "video_id"]).reset_index(drop=True)

    # Deterministic anonymization of creators (sorted by first appearance)
    unique_channels = df["channel_title"].drop_duplicates().tolist()
    channel_to_id = {ch: f"CR-{i+1:04d}" for i, ch in enumerate(unique_channels)}
    df["creator_id"] = df["channel_title"].map(channel_to_id)

    # Map category & topic
    df["category_name"] = df["category_id"].map(CATEGORY_MAP).fillna("Other")
    df["title"] = df["title"].fillna("").astype(str)
    df["tags"] = df["tags"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["topic"] = [
        classify_topic(t, g, c)
        for t, g, c in zip(df["title"], df["tags"], df["category_name"])
    ]

    # Outcomes (real post results)
    df["views"] = pd.to_numeric(df["views"], errors="coerce").fillna(0).astype(np.int64)
    df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0).astype(np.int64)
    df["dislikes"] = pd.to_numeric(df["dislikes"], errors="coerce").fillna(0).astype(np.int64)
    df["comment_count"] = pd.to_numeric(df["comment_count"], errors="coerce").fillna(0).astype(np.int64)
    df["engagement"] = df["likes"] + df["comment_count"]
    df["engagement_rate"] = df["engagement"] / np.maximum(df["views"], 1)
    df["like_rate"] = df["likes"] / np.maximum(df["views"], 1)
    df["comment_to_like"] = df["comment_count"] / np.maximum(df["likes"], 1)
    df["dislike_to_like"] = df["dislikes"] / np.maximum(df["likes"], 1)
    df["log_views"] = np.log1p(df["views"])
    df["log_engagement"] = np.log1p(df["engagement"])

    # Pre-publication metadata features (known BEFORE post goes live)
    df["title_len"] = df["title"].str.len()
    df["title_word_count"] = df["title"].str.split().str.len()
    df["title_upper_ratio"] = df["title"].apply(
        lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1)
    )
    df["title_has_question"] = df["title"].str.contains(r"\?", regex=True).astype(int)
    df["title_has_excl"] = df["title"].str.contains(r"!", regex=True).astype(int)
    df["title_has_digits"] = df["title"].str.contains(r"\d", regex=True).astype(int)
    df["tag_count"] = df["tags"].apply(
        lambda s: 0 if s.strip() in ("", "[none]") else len(s.split("|"))
    )
    df["desc_len"] = df["description"].str.len()
    df["desc_has_links"] = df["description"].str.contains("http", case=False).astype(int)
    df["publish_hour"] = df["publish_dt"].dt.hour
    df["publish_dow"] = df["publish_dt"].dt.dayofweek
    df["is_weekend"] = (df["publish_dow"] >= 5).astype(int)
    df["comments_disabled"] = df["comments_disabled"].astype(int)
    df["ratings_disabled"] = df["ratings_disabled"].astype(int)

    # Strictly causal creator history features (computed ONLY from earlier posts)
    print("Computing strictly causal creator history features...")
    n = len(df)
    prior_post_count = np.zeros(n, dtype=np.int32)
    prior_mean_log_views = np.full(n, np.nan)
    prior_median_log_views = np.full(n, np.nan)
    prior_std_log_views = np.full(n, np.nan)
    prior_recent3_log_views = np.full(n, np.nan)
    prior_recent5_log_views = np.full(n, np.nan)
    prior_last_log_views = np.full(n, np.nan)
    prior_mean_log_eng = np.full(n, np.nan)
    prior_recent3_log_eng = np.full(n, np.nan)
    prior_mean_eng_rate = np.full(n, np.nan)
    prior_momentum = np.full(n, 1.0)
    days_since_last = np.full(n, np.nan)
    prior_topic_match_rate = np.full(n, 0.0)

    # Track global/category expanding priors strictly causally
    cat_prior_log_views = np.full(n, np.nan)
    topic_prior_log_views = np.full(n, np.nan)
    topic_recent14d_count = np.zeros(n, dtype=np.int32)

    creator_hist = {}
    cat_hist = {}
    topic_hist = {}
    topic_times = {}

    pub_ts = df["publish_dt"].astype("int64").values // 10**9  # seconds
    cids = df["creator_id"].values
    cats = df["category_id"].values
    topics = df["topic"].values
    lviews = df["log_views"].values
    lengs = df["log_engagement"].values
    erates = df["engagement_rate"].values

    for i in range(n):
        cid = cids[i]
        cat = cats[i]
        top = topics[i]
        t_now = pub_ts[i]

        # Category & topic causal priors
        ch = cat_hist.get(cat, [])
        if ch:
            cat_prior_log_views[i] = float(np.mean(ch[-200:]))

        th = topic_hist.get(top, [])
        if th:
            topic_prior_log_views[i] = float(np.mean(th[-200:]))

        tt = topic_times.get(top, [])
        if tt:
            cutoff_14d = t_now - 14 * 86400
            # tt is sorted ascending
            cnt = 0
            for t_prev in reversed(tt):
                if t_prev >= cutoff_14d:
                    cnt += 1
                else:
                    break
            topic_recent14d_count[i] = cnt

        # Creator causal history
        h = creator_hist.get(cid)
        if h is not None and len(h["lv"]) > 0:
            lv_arr = h["lv"]
            le_arr = h["le"]
            er_arr = h["er"]
            k = len(lv_arr)
            prior_post_count[i] = k
            prior_mean_log_views[i] = float(np.mean(lv_arr))
            prior_median_log_views[i] = float(np.median(lv_arr))
            prior_std_log_views[i] = float(np.std(lv_arr)) if k >= 2 else 0.75
            prior_recent3_log_views[i] = float(np.mean(lv_arr[-3:]))
            prior_recent5_log_views[i] = float(np.mean(lv_arr[-5:]))
            prior_last_log_views[i] = float(lv_arr[-1])
            prior_mean_log_eng[i] = float(np.mean(le_arr))
            prior_recent3_log_eng[i] = float(np.mean(le_arr[-3:]))
            prior_mean_eng_rate[i] = float(np.mean(er_arr[-5:]))
            prior_momentum[i] = float(np.exp(prior_recent3_log_views[i] - prior_mean_log_views[i]))
            days_since_last[i] = max(0.0, (t_now - h["ts"][-1]) / 86400.0)
            prior_topic_match_rate[i] = sum(1 for tp in h["tp"] if tp == top) / k
        else:
            prior_post_count[i] = 0

        # Update histories AFTER recording features for post i
        if cid not in creator_hist:
            creator_hist[cid] = {"lv": [], "le": [], "er": [], "ts": [], "tp": []}
        creator_hist[cid]["lv"].append(lviews[i])
        creator_hist[cid]["le"].append(lengs[i])
        creator_hist[cid]["er"].append(erates[i])
        creator_hist[cid]["ts"].append(t_now)
        creator_hist[cid]["tp"].append(top)

        cat_hist.setdefault(cat, []).append(lviews[i])
        topic_hist.setdefault(top, []).append(lviews[i])
        topic_times.setdefault(top, []).append(t_now)

    df["prior_post_count"] = prior_post_count
    df["prior_mean_log_views"] = prior_mean_log_views
    df["prior_median_log_views"] = prior_median_log_views
    df["prior_std_log_views"] = prior_std_log_views
    df["prior_recent3_log_views"] = prior_recent3_log_views
    df["prior_recent5_log_views"] = prior_recent5_log_views
    df["prior_last_log_views"] = prior_last_log_views
    df["prior_mean_log_eng"] = prior_mean_log_eng
    df["prior_recent3_log_eng"] = prior_recent3_log_eng
    df["prior_mean_eng_rate"] = prior_mean_eng_rate
    df["prior_momentum"] = prior_momentum
    df["days_since_last"] = days_since_last
    df["prior_topic_match_rate"] = prior_topic_match_rate
    df["cat_prior_log_views"] = cat_prior_log_views
    df["topic_prior_log_views"] = topic_prior_log_views
    df["topic_recent14d_count"] = topic_recent14d_count

    # Temporal split labels:
    # Train: < 2018-04-01
    # Calibration (CQR): 2018-04-01 to 2018-04-30
    # Test ("Later Posts"): >= 2018-05-01 (treating 2018-05-01 as "Today")
    cal_start = pd.Timestamp("2018-04-01", tz="UTC")
    test_start = pd.Timestamp("2018-05-01", tz="UTC")

    df["split"] = np.where(
        df["publish_dt"] < cal_start,
        "train",
        np.where(df["publish_dt"] < test_start, "calibration", "test"),
    )

    # Drop raw identifying columns (channel_title, thumbnail_link, video_id) from processed export
    # Keep anonymized post_id (POST-00001) and creator_id (CR-0001)
    df["post_id"] = [f"POST-{i+1:05d}" for i in range(len(df))]
    export_cols = [
        "post_id", "creator_id", "publish_dt", "split",
        "category_id", "category_name", "topic",
        "title", "tags",
        "views", "likes", "dislikes", "comment_count", "engagement",
        "engagement_rate", "like_rate", "comment_to_like", "dislike_to_like",
        "log_views", "log_engagement",
        "title_len", "title_word_count", "title_upper_ratio",
        "title_has_question", "title_has_excl", "title_has_digits",
        "tag_count", "desc_len", "desc_has_links",
        "publish_hour", "publish_dow", "is_weekend",
        "comments_disabled", "ratings_disabled",
        "prior_post_count", "prior_mean_log_views", "prior_median_log_views",
        "prior_std_log_views", "prior_recent3_log_views", "prior_recent5_log_views",
        "prior_last_log_views", "prior_mean_log_eng", "prior_recent3_log_eng",
        "prior_mean_eng_rate", "prior_momentum", "days_since_last",
        "prior_topic_match_rate", "cat_prior_log_views", "topic_prior_log_views",
        "topic_recent14d_count",
    ]
    out_df = df[export_cols].copy()
    out_path = os.path.join(OUT_DIR, "posts_anonymized.parquet")
    out_df.to_parquet(out_path, index=False)

    summary = {
        "source": "Public Indian YouTube Trending Videos Dataset (Kaggle datasnaek/youtube-new; GitHub mirror MayurDeshmukh10/youtube_analysis/INvideos.csv)",
        "total_unique_posts": int(len(out_df)),
        "unique_anonymized_creators": int(out_df["creator_id"].nunique()),
        "date_min": str(out_df["publish_dt"].min()),
        "date_max": str(out_df["publish_dt"].max()),
        "as_of_today_date": "2018-05-01",
        "split_counts": out_df["split"].value_counts().to_dict(),
        "topic_counts": out_df["topic"].value_counts().to_dict(),
        "test_posts_with_prior_history": int(((out_df["split"] == "test") & (out_df["prior_post_count"] >= 1)).sum()),
        "test_creators_with_prior_history": int(out_df[(out_df["split"] == "test") & (out_df["prior_post_count"] >= 1)]["creator_id"].nunique()),
    }
    with open(os.path.join(OUT_DIR, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved anonymized dataset:", out_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build_dataset()
