"""
Phase 4: Campaign Allocation, Natural-Language Goal Parsing & Multi-Agent Conflict Resolution
Combines outputs from Trend Scout, Influencer Intel (trained LightGBM + CQR), and
Campaign Auditor (Isolation Forest + TF-IDF brand fit) into one actionable, explainable plan.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CATALOG_PATH = "spend_it_right/data/processed/creator_intelligence_catalog.json"

TOPIC_HINTS = {
    "Skincare & Beauty": ["sunscreen", "spf", "skin", "skincare", "beauty", "makeup", "cosmetic", "serum", "acne", "grooming", "fashion", "hair", "face", "summer", "tan", "cream", "moisturizer", "personal care"],
    "College & Youth Education": ["college", "student", "students", "campus", "hostel", "university", "youth", "exam", "study", "edtech", "course", "career", "upskilling", "gen-z", "gen z"],
    "Lifestyle & Daily Vlogs": ["lifestyle", "vlog", "daily", "routine", "travel", "food", "snack", "beverage", "d2c", "home", "shopping", "fashion", "cafe", "wellness"],
    "Youth Comedy & Relatable": ["college", "student", "students", "youth", "gen-z", "gen z", "funny", "relatable", "comedy", "meme", "viral", "campus", "sunscreen", "app"],
    "Tech & Gadgets": ["tech", "earbuds", "phone", "smartphone", "laptop", "gadget", "app", "saas", "ai", "electronics", "audio", "watch", "wearable", "gaming"],
    "Fitness & Sports": ["fitness", "gym", "protein", "sports", "running", "outdoor", "sunscreen", "sweat", "athletic", "cricket", "health", "nutrition", "activewear"],
    "Music & Entertainment": ["music", "movie", "ott", "series", "concert", "festival", "entertainment", "mass", "awareness", "launch"],
    "News & Politics": ["news", "finance", "policy", "civic", "current affairs", "economy"],
}


def format_inr(amount: int) -> str:
    if amount >= 10_000_000:
        return f"₹{amount / 10_000_000:.2f} Cr"
    if amount >= 100_000:
        return f"₹{amount / 100_000:.2f}L"
    return f"₹{amount:,}"


def format_num(n: float) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(int(round(n)))


class SpendItRightEngine:
    def __init__(self, catalog_path: str = CATALOG_PATH):
        with open(catalog_path, "r") as f:
            self.catalog = json.load(f)
        self.creators: List[Dict[str, Any]] = self.catalog["creators"]
        self.trends: Dict[str, Any] = self.catalog["trends"]
        self.creator_by_id = {c["creator_id"]: c for c in self.creators}

        # Pre-fit TF-IDF on anonymized creator content corpus for Campaign Auditor brand-fit scoring
        self.vectorizer = TfidfVectorizer(max_features=2500, stop_words="english", ngram_range=(1, 2))
        corpus = [
            f"{c['primary_topic']} {c['primary_category']} {c.get('corpus_text', '')}"
            for c in self.creators
        ]
        self.corpus_matrix = self.vectorizer.fit_transform(corpus)

    def parse_goal(self, text: str, prev_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Parse natural-language campaign goal or follow-up refinement without forms or filters."""
        state = dict(prev_state) if prev_state else {
            "raw_goal": text,
            "budget_inr": 1_000_000,
            "target_topics": [],
            "objective": "engagement",  # engagement | views
            "prefer_micro": False,
            "strict_clean": False,
            "excluded_ids": [],
            "forced_ids": [],
            "challenged_id": None,
            "last_instruction": text,
        }
        state["last_instruction"] = text
        low = text.lower()

        # 1. Extract budget (handles ₹10 lakh, 6L, ₹6,00,000, 1.5 crore, etc.)
        m_cr = re.search(r"₹?\s*(\d+(?:\.\d+)?)\s*(?:crore|cr)\b", low)
        m_lakh = re.search(r"₹?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)\b", low)
        m_raw = re.search(r"₹\s*([\d,]{5,})", low)
        if m_cr:
            state["budget_inr"] = int(float(m_cr.group(1)) * 10_000_000)
        elif m_lakh:
            state["budget_inr"] = int(float(m_lakh.group(1)) * 100_000)
        elif m_raw:
            state["budget_inr"] = int(m_raw.group(1).replace(",", ""))

        # Clamp sensible range
        state["budget_inr"] = max(100_000, min(state["budget_inr"], 20_000_000))

        # 2. Detect creator IDs mentioned (e.g., "Why not CR-0042?", "Exclude CR-0018", "Add CR-0042")
        mentioned_ids = [cid.upper() for cid in re.findall(r"\bCR-\d{4}\b", text, flags=re.IGNORECASE)]
        state["challenged_id"] = None
        if mentioned_ids:
            cid = mentioned_ids[0]
            if any(w in low for w in ["why not", "explain", "what about", "why was"]):
                state["challenged_id"] = cid
            elif any(w in low for w in ["exclude", "remove", "drop", "replace", "kick"]):
                if cid not in state["excluded_ids"]:
                    state["excluded_ids"] = list(set(state["excluded_ids"] + [cid]))
                state["forced_ids"] = [x for x in state["forced_ids"] if x != cid]
            elif any(w in low for w in ["include", "add", "force", "back", "keep"]):
                if cid not in state["forced_ids"]:
                    state["forced_ids"] = list(set(state["forced_ids"] + [cid]))
                state["excluded_ids"] = [x for x in state["excluded_ids"] if x != cid]

        # 3. Detect objective, tier & credibility constraints
        if any(w in low for w in ["conversion", "conversions", "engagement", "credible", "trust", "community"]):
            state["objective"] = "engagement"
        elif any(w in low for w in ["awareness", "maximum views", "max reach", "reach", "impressions", "eyeballs"]):
            state["objective"] = "views"

        if any(w in low for w in ["micro", "micro-influencer", "micro-creator", "smaller creator", "rising creator"]):
            state["prefer_micro"] = True
        elif any(w in low for w in ["macro", "big creator", "mega", "large creator"]):
            state["prefer_micro"] = False

        if any(w in low for w in ["credible", "clean", "no flag", "avoid flag", "drop flag", "strict", "safe", "zero risk"]):
            state["strict_clean"] = True

        # 4. Infer relevant topics if this is a new campaign brief (or mentions domain keywords)
        matched_topics = []
        for topic, kws in TOPIC_HINTS.items():
            hits = sum(1 for kw in kws if kw in low)
            if hits > 0:
                matched_topics.append((topic, hits))
        if matched_topics:
            matched_topics.sort(key=lambda x: x[1], reverse=True)
            state["target_topics"] = [t for t, _ in matched_topics[:4]]
            if not prev_state:
                state["raw_goal"] = text
        elif not state["target_topics"]:
            state["target_topics"] = ["Skincare & Beauty", "College & Youth Education", "Youth Comedy & Relatable", "Lifestyle & Daily Vlogs"]

        return state

    def plan_campaign(self, goal_text: str, prev_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        state = self.parse_goal(goal_text, prev_state)
        budget = state["budget_inr"]
        target_topics = state["target_topics"]
        prefer_micro = state["prefer_micro"]
        strict_clean = state["strict_clean"]
        objective = state["objective"]
        excluded_ids = set(state["excluded_ids"])
        forced_ids = set(state["forced_ids"])

        # TF-IDF brand-fit similarity against full campaign goal + inferred topics
        query_str = f"{state['raw_goal']} {' '.join(target_topics)}"
        q_vec = self.vectorizer.transform([query_str])
        tfidf_sims = cosine_similarity(q_vec, self.corpus_matrix).flatten()

        # Score every creator by combining all 3 agents transparently
        scored = []
        for idx, c in enumerate(self.creators):
            cid = c["creator_id"]
            topic = c["primary_topic"]
            in_target_topic = topic in target_topics
            topic_rank = target_topics.index(topic) if in_target_topic else 99

            # Brand-fit score (0-100): combines topic alignment + TF-IDF semantic match + category safety
            base_fit = 0.0
            if topic_rank == 0:
                base_fit = 82.0
            elif topic_rank == 1:
                base_fit = 74.0
            elif topic_rank <= 3:
                base_fit = 64.0
            elif topic == "News & Politics" and "News & Politics" not in target_topics:
                base_fit = 15.0  # Brand-safety mismatch for consumer campaigns
            else:
                base_fit = 35.0
            brand_fit = float(np.clip(base_fit + float(tfidf_sims[idx]) * 45.0, 5.0, 99.0))

            # Trend Scout multiplier
            t_growth = float(c["topic_growth_4w_pct"])
            trend_mult = 1.0 + np.clip(t_growth / 100.0, -0.20, 0.25)

            # Campaign Auditor multiplier (penalizes flagged anomalies & poor brand fit)
            flagged = bool(c["audit_flagged"])
            audit_mult = 0.45 if flagged else 1.0
            if strict_clean and flagged and cid not in forced_ids:
                audit_mult = 0.10
            if brand_fit < 45.0:
                audit_mult *= 0.35

            # Tier alignment multiplier
            tier_mult = 1.0
            if prefer_micro:
                if c["tier"] == "Micro":
                    tier_mult = 1.38
                elif c["tier"] == "Mid-Tier":
                    tier_mult = 1.08
                else:
                    tier_mult = 0.65

            # Risk-adjusted expected value from Influencer Intel (trained LightGBM + CQR lower bound)
            pred_v = float(c["pred_views"])
            pred_v_lo = float(c["pred_views_low"])
            pred_e = float(c["pred_engagement"])
            cost = int(c["simulated_cost_inr"])

            if objective == "engagement":
                # Emphasize predicted engagement & conservative views
                raw_val = (0.45 * pred_v + 0.25 * pred_v_lo) + 22.0 * pred_e
            else:
                raw_val = (0.70 * pred_v + 0.30 * pred_v_lo) + 6.0 * pred_e

            adjusted_val = raw_val * trend_mult * audit_mult * tier_mult * (brand_fit / 80.0)
            efficiency = adjusted_val / max(cost, 1)

            # Detect multi-agent disagreement explicitly
            bullish_intel_trend = (t_growth >= 5.0 and (c["pred_lift_vs_usual_pct"] >= -5.0 or pred_v >= 180_000))
            disagreement = None
            if bullish_intel_trend and flagged:
                disagreement = {
                    "creator_id": cid,
                    "topic": topic,
                    "trend_scout_signal": f"Bullish — {topic} forecasted at {t_growth:+.1f}% over next 4 weeks",
                    "influencer_intel_signal": f"Predicts {format_num(pred_v)} views (80% range: {format_num(c['pred_views_low'])}–{format_num(c['pred_views_high'])})",
                    "campaign_auditor_signal": c["audit_note"],
                    "resolution": "Held back from primary budget allocation; risk-discounted due to audit flags. Recommend manual audience verification before contracting." if (strict_clean or audit_mult <= 0.45) else "Included with capped post count.",
                    "severity": "High",
                }
            elif in_target_topic is False and pred_v >= 350_000 and topic == "News & Politics":
                disagreement = {
                    "creator_id": cid,
                    "topic": topic,
                    "trend_scout_signal": f"Cooling topic ({t_growth:+.1f}%)",
                    "influencer_intel_signal": f"High raw reach ({format_num(pred_v)} predicted views)",
                    "campaign_auditor_signal": f"Low brand fit ({brand_fit:.0f}/100) — News & Politics content mismatches consumer campaign tone.",
                    "resolution": "Rejected for brand safety despite high raw reach.",
                    "severity": "Medium",
                }

            scored.append({
                **c,
                "brand_fit_score": round(brand_fit, 1),
                "efficiency_score": round(efficiency, 3),
                "disagreement": disagreement,
                "is_excluded": cid in excluded_ids,
                "is_forced": cid in forced_ids,
                "in_target_topic": in_target_topic,
            })

        # --- ALLOCATION OPTIMIZER (1-2 posts per creator, subject to budget & diversification) ---
        eligible = [
            x for x in scored
            if not x["is_excluded"]
            and x["simulated_cost_inr"] <= budget * 0.45  # diversification guardrail: max 45% in 1 creator
            and (x["brand_fit_score"] >= 50.0 or x["is_forced"])
            and (not (strict_clean and x["audit_flagged"]) or x["is_forced"])
        ]
        # Fallback if budget is tiny
        if not eligible:
            eligible = [x for x in scored if not x["is_excluded"] and x["simulated_cost_inr"] <= budget]

        # Sort by forced first, then efficiency_score
        eligible.sort(key=lambda x: (1 if x["is_forced"] else 0, x["efficiency_score"]), reverse=True)

        selected = []
        spent = 0
        max_creators = 8 if budget >= 800_000 else (6 if budget >= 450_000 else 4)

        # Pass 1: Allocate 1 post to top diverse creators
        for c in eligible:
            if len(selected) >= max_creators:
                break
            cost = c["simulated_cost_inr"]
            if spent + cost <= budget:
                entry = dict(c)
                entry["posts_allocated"] = 1
                entry["allocated_inr"] = cost
                selected.append(entry)
                spent += cost

        # Pass 2: Upgrade highest-confidence, clean, rising creators to 2 posts if budget allows
        for entry in selected:
            if entry["audit_flagged"] or entry["confidence_level"] == "Low":
                continue
            cost = entry["simulated_cost_inr"]
            if entry["posts_allocated"] < 2 and spent + cost <= budget and (entry["allocated_inr"] + cost) <= budget * 0.40:
                entry["posts_allocated"] += 1
                entry["allocated_inr"] += cost
                spent += cost

        # Build plain-English "Prediction to a Reason" narratives for each selected creator
        selected_ids = {s["creator_id"] for s in selected}
        for s in selected:
            p = s["posts_allocated"]
            tot_v = s["pred_views"] * p
            tot_lo = s["pred_views_low"] * p
            tot_hi = s["pred_views_high"] * p
            tot_e = s["pred_engagement"] * p
            s["total_pred_views"] = tot_v
            s["total_pred_views_low"] = tot_lo
            s["total_pred_views_high"] = tot_hi
            s["total_pred_engagement"] = tot_e

            lift_str = f"{s['pred_lift_vs_usual_pct']:+.1f}% vs. their usual median"
            conf_reason = (
                f"high confidence from {s['prior_posts']} prior posts"
                if s["confidence_level"] == "High"
                else (
                    f"moderate certainty across {s['prior_posts']} prior posts"
                    if s["confidence_level"] == "Moderate"
                    else f"wider range because they have only {s['prior_posts']} prior posts"
                )
            )
            s["plain_english_reason"] = (
                f"Back {s['creator_id']} for {p} {'post' if p == 1 else 'posts'} ({format_inr(s['allocated_inr'])} simulated). "
                f"Influencer Intel projects {format_num(s['pred_views'])} views/post ({lift_str}) in "
                f"{s['topic_trend_status'].lower()} {s['primary_topic']} ({s['topic_growth_4w_pct']:+.1f}% 4w trend), "
                f"with {conf_reason}. Campaign Auditor: {s['audit_status']}."
            )

        # Build Agent Disagreements list (prioritizing high-profile conflicts in target topics)
        disagreements = [
            x["disagreement"] for x in scored
            if x["disagreement"] is not None and (x["in_target_topic"] or x["disagreement"]["severity"] == "High")
        ]
        disagreements.sort(key=lambda d: (0 if d["severity"] == "High" else 1, d["creator_id"]))
        disagreements = disagreements[:4]

        # Build Rejected Creators & Opportunity Cost panel
        rejected_candidates = [x for x in scored if x["creator_id"] not in selected_ids]
        rejected_candidates.sort(
            key=lambda x: (
                1 if x["creator_id"] == state["challenged_id"] else 0,
                1 if (x["in_target_topic"] and x["audit_flagged"]) else 0,
                x["pred_views"],
            ),
            reverse=True,
        )
        rejected_panel = []
        avg_sel_cpm = spent / max(sum(s["total_pred_views"] for s in selected) / 1000.0, 1.0)
        for r in rejected_candidates[:6]:
            if r["is_excluded"]:
                reason = "Explicitly excluded by campaign manager."
            elif r["audit_flagged"]:
                reason = f"Campaign Auditor flagged for pre-contract review: {r['audit_note']}"
            elif r["brand_fit_score"] < 50.0:
                reason = f"Low brand fit ({r['brand_fit_score']:.0f}/100) — primary topic '{r['primary_topic']}' does not align with campaign objective."
            elif r["simulated_cost_inr"] > budget * 0.45:
                reason = f"Exceeds 45% single-creator concentration guardrail ({format_inr(r['simulated_cost_inr'])} per post)."
            else:
                r_cpm = r["simulated_cost_inr"] / max(r["pred_views"] / 1000.0, 1.0)
                reason = f"Lower risk-adjusted efficiency (₹{r_cpm:.0f} projected CPM vs. ₹{avg_sel_cpm:.0f} portfolio average) or budget displaced by higher-engagement creators."

            rejected_panel.append({
                "creator_id": r["creator_id"],
                "tier": r["tier"],
                "primary_topic": r["primary_topic"],
                "simulated_cost_inr": r["simulated_cost_inr"],
                "pred_views": r["pred_views"],
                "pred_engagement": r["pred_engagement"],
                "audit_status": r["audit_status"],
                "brand_fit_score": r["brand_fit_score"],
                "rejection_reason": reason,
            })

        # Specific answer if manager asked "Why not CR-XXXX?"
        challenged_response = None
        if state["challenged_id"]:
            cid = state["challenged_id"]
            if cid in selected_ids:
                challenged_response = f"{cid} is ALREADY included in the current campaign plan."
            elif cid in self.creator_by_id:
                match = next((x for x in scored if x["creator_id"] == cid), None)
                if match:
                    challenged_response = (
                        f"Why {cid} was not selected: Cost is {format_inr(match['simulated_cost_inr'])}/post "
                        f"(predicted {format_num(match['pred_views'])} views, 80% range {format_num(match['pred_views_low'])}–{format_num(match['pred_views_high'])}). "
                        f"Brand fit: {match['brand_fit_score']:.0f}/100 ({match['primary_topic']}). "
                        f"Campaign Auditor: {match['audit_status']} — {match['audit_note']}"
                    )
            else:
                challenged_response = f"Creator ID {cid} was not found in the active anonymized catalog."

        # Aggregate totals & uncertainty
        total_views = int(sum(s["total_pred_views"] for s in selected))
        total_views_low = int(sum(s["total_pred_views_low"] for s in selected))
        total_views_high = int(sum(s["total_pred_views_high"] for s in selected))
        total_eng = int(sum(s["total_pred_engagement"] for s in selected))
        total_posts = int(sum(s["posts_allocated"] for s in selected))
        reserve = budget - spent

        # What could prove this plan wrong (honest risk disclosure per EnCode page 4 & 8)
        risk_caveats = [
            f"80% conformal range spans {format_num(total_views_low)} to {format_num(total_views_high)} views; viral breakouts (>3M views) or sudden algorithm shifts fall outside historical bounds.",
            "Creator integration fees are simulated (₹250 CPM + ₹15K base) and must be verified against live creator rate cards before contracting.",
            "Historical data reflects public Indian YouTube trends as of May 1, 2018; conversion rates depend on landing-page offer and creative execution.",
        ]

        return {
            "state": state,
            "as_of_date": self.catalog["as_of_date"],
            "pricing_disclaimer": self.catalog["pricing_note"],
            "interpreted_brief": {
                "budget_inr": budget,
                "budget_formatted": format_inr(budget),
                "objective": "Engagement & Conversions" if objective == "engagement" else "Maximum Reach & Awareness",
                "tier_preference": "Micro-Creator Preferred" if prefer_micro else "Balanced Mix",
                "credibility_mode": "Strict Clean Only" if strict_clean else "Risk-Adjusted (Flagged Discounted)",
                "inferred_topics": [
                    {
                        "topic": t,
                        "forecast_4w_growth_pct": self.trends[t]["forecast_4w_growth_pct"],
                        "status": self.trends[t]["status"],
                    }
                    for t in target_topics if t in self.trends
                ],
            },
            "portfolio_summary": {
                "budget_inr": budget,
                "allocated_inr": spent,
                "reserve_inr": reserve,
                "utilization_pct": round(spent / max(budget, 1) * 100.0, 1),
                "creators_count": len(selected),
                "total_posts": total_posts,
                "expected_views": total_views,
                "expected_views_low": total_views_low,
                "expected_views_high": total_views_high,
                "expected_engagement": total_eng,
                "effective_cpm_inr": round(spent / max(total_views / 1000.0, 1.0), 1),
                "effective_eng_rate_pct": round(total_eng / max(total_views, 1) * 100.0, 2),
            },
            "selected_creators": selected,
            "agent_disagreements": disagreements,
            "rejected_creators": rejected_panel,
            "challenged_response": challenged_response,
            "what_could_prove_wrong": risk_caveats,
        }


if __name__ == "__main__":
    engine = SpendItRightEngine()
    p1 = engine.plan_campaign(
        "We are launching a sunscreen brand for college students. Our budget is ₹10 lakh. "
        "We want maximum engagement and conversions, with a preference for credible micro-influencers."
    )
    print("=== PLAN 1: ₹10 LAKH SUNSCREEN LAUNCH ===")
    print("Portfolio:", json.dumps(p1["portfolio_summary"], indent=2))
    print(f"Selected ({len(p1['selected_creators'])}):")
    for s in p1["selected_creators"]:
        print(f"  - {s['creator_id']} ({s['tier']}, {s['primary_topic']}): {s['posts_allocated']} posts, {format_inr(s['allocated_inr'])}, {format_num(s['total_pred_views'])} views [{format_num(s['total_pred_views_low'])}–{format_num(s['total_pred_views_high'])}]")
    print(f"Agent Disagreements surfaced: {len(p1['agent_disagreements'])}")

    p2 = engine.plan_campaign("Reduce the budget to ₹6 lakh.", prev_state=p1["state"])
    print("\n=== PLAN 2: BUDGET CUT TO ₹6 LAKH ===")
    print("Portfolio:", json.dumps(p2["portfolio_summary"], indent=2))
    print(f"Selected ({len(p2['selected_creators'])}):", [s["creator_id"] for s in p2["selected_creators"]])
