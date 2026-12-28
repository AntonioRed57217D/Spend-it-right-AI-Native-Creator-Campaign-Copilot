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
