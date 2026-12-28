"""
Generates the AI-native Decision Intelligence web interface (index.html)
with real trained-model outputs (LightGBM + CQR + Isolation Forest + Trend Scout)
and evaluation results embedded cleanly, so it works BOTH:
  1. Served by FastAPI (uvicorn app.main:app)
  2. Hosted statically on GitHub Pages / opened directly in Canvas with zero backend dependency!
"""

import json
import os

CATALOG_PATH = "spend_it_right/data/processed/creator_intelligence_catalog.json"
EVAL_PATH = "spend_it_right/evaluation/evaluation_results.json"
STATIC_OUT = "spend_it_right/app/static/index.html"
CANVAS_OUT = "artifacts/file_generation/ttl=63d/output/spend_it_right_prototype.html"

os.makedirs(os.path.dirname(STATIC_OUT), exist_ok=True)
os.makedirs(os.path.dirname(CANVAS_OUT), exist_ok=True)

with open(CATALOG_PATH, "r") as f:
    catalog = json.load(f)
with open(EVAL_PATH, "r") as f:
    eval_data = json.load(f)

# Strip bulky corpus_text to keep HTML fast and lightweight while keeping topic/category tokens
slim_catalog = dict(catalog)
slim_creators = []
for c in catalog["creators"]:
    sc = dict(c)
    # Keep concise keywords from corpus_text (first 160 chars) for client-side brand-fit matching
    sc["corpus_text"] = (sc.get("corpus_text") or "")[:160]
    slim_creators.append(sc)
slim_catalog["creators"] = slim_creators

catalog_json = json.dumps(slim_catalog, separators=(",", ":"))
eval_json = json.dumps(eval_data, separators=(",", ":"))

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Spend It Right — AI-Native Creator Campaign Copilot</title>
<style>
  :root {
    --bg: #f6f7fb;
    --surface: #ffffff;
    --surface-2: #f1f3f9;
    --ink: #0f172a;
    --muted: #475569;
    --subtle: #64748b;
    --border: #e2e8f0;
    --primary: #4f46e5;
    --primary-dark: #3730a3;
    --primary-soft: #eef2ff;
    --teal: #0d9488;
    --teal-soft: #f0fdfa;
    --amber: #d97706;
    --amber-soft: #fffbeb;
    --rose: #e11d48;
    --rose-soft: #fff1f2;
    --emerald: #059669;
    --emerald-soft: #ecfdf5;
    --radius: 14px;
    --shadow: 0 1px 3px rgba(15,23,42,0.06), 0 6px 18px rgba(15,23,42,0.04);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 60%, #4338ca 100%);
    color: #fff;
    padding: 18px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
    box-shadow: 0 4px 20px rgba(30,27,75,0.18);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-badge {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, #38bdf8, #818cf8);
    display: grid; place-items: center; font-weight: 800; font-size: 17px; color: #0f172a;
  }
  .brand h1 { margin: 0; font-size: 19px; font-weight: 700; letter-spacing: -0.02em; }
  .brand p { margin: 0; font-size: 12px; color: #c7d2fe; }
  .nav-tabs { display: flex; gap: 8px; align-items: center; }
  .tab-btn {
    background: rgba(255,255,255,0.12); color: #e0e7ff; border: 1px solid rgba(255,255,255,0.2);
    padding: 8px 15px; border-radius: 999px; font-size: 13px; font-weight: 600; cursor: pointer;
    transition: all 0.15s;
  }
  .tab-btn.active { background: #ffffff; color: #1e1b4b; border-color: #ffffff; }
  .tab-btn:hover:not(.active) { background: rgba(255,255,255,0.22); }
  .asof-pill {
    font-size: 11px; padding: 5px 10px; border-radius: 999px;
    background: rgba(56,189,248,0.18); border: 1px solid rgba(56,189,248,0.4); color: #bae6fd;
  }

  main { max-width: 1280px; margin: 24px auto; padding: 0 20px 60px; }

  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); box-shadow: var(--shadow); padding: 20px 22px; margin-bottom: 18px;
  }
  .goal-card {
    background: linear-gradient(180deg, #ffffff 0%, #f8faff 100%);
    border: 1.5px solid #c7d2fe;
  }
  .goal-label { font-size: 13px; font-weight: 700; color: var(--primary-dark); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px; }
  .goal-row { display: flex; gap: 12px; align-items: stretch; }
  .goal-input {
    flex: 1; padding: 14px 16px; border-radius: 12px; border: 1.5px solid #cbd5e1;
    font-size: 15px; font-family: inherit; resize: none; min-height: 58px;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  .goal-input:focus { outline: none; border-color: var(--primary); box-shadow: 0 0 0 3px rgba(79,70,229,0.14); }
  .btn-primary {
    background: var(--primary); color: #fff; border: none; border-radius: 12px;
    padding: 0 22px; font-size: 14px; font-weight: 700; cursor: pointer;
    white-space: nowrap; transition: background 0.15s;
  }
  .btn-primary:hover { background: var(--primary-dark); }
  .btn-approve {
    background: var(--emerald); color: #fff; border: none; border-radius: 10px;
    padding: 10px 18px; font-size: 13px; font-weight: 700; cursor: pointer;
  }
  .btn-approve:hover { background: #047857; }
  .btn-ghost {
    background: var(--surface-2); color: var(--ink); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .btn-ghost:hover { background: #e2e8f0; }

  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; align-items: center; }
  .presets span { font-size: 12px; color: var(--subtle); font-weight: 600; }
  .chip {
    background: var(--primary-soft); color: var(--primary-dark); border: 1px solid #c7d2fe;
    border-radius: 999px; padding: 5px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .chip:hover { background: #e0e7ff; }

  .pushback-bar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    background: #eef2ff; border: 1px solid #c7d2fe; border-radius: 12px; padding: 12px 16px; margin-bottom: 18px;
  }
  .pushback-bar input {
    flex: 1; min-width: 240px; padding: 9px 13px; border-radius: 8px; border: 1px solid #a5b4fc;
    font-size: 13.5px; background: #fff;
  }
  .pushback-bar .chip { background: #fff; border-color: #a5b4fc; }

  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; box-shadow: var(--shadow);
  }
  .kpi-title { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--subtle); }
  .kpi-val { font-size: 26px; font-weight: 800; color: var(--ink); margin: 4px 0 2px; letter-spacing: -0.02em; }
  .kpi-sub { font-size: 12px; color: var(--muted); }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
  }
  .b-green { background: var(--emerald-soft); color: var(--emerald); }
  .b-amber { background: var(--amber-soft); color: var(--amber); }
  .b-rose { background: var(--rose-soft); color: var(--rose); }
  .b-indigo { background: var(--primary-soft); color: var(--primary-dark); }
  .b-teal { background: var(--teal-soft); color: var(--teal); }

  .section-head {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    margin-bottom: 14px;
  }
  .section-head h2 { margin: 0; font-size: 16px; font-weight: 800; letter-spacing: -0.01em; }
  .section-sub { font-size: 12.5px; color: var(--subtle); }

  .brief-strip {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; padding: 12px 16px;
    background: var(--surface-2); border-radius: 10px; margin-bottom: 16px; font-size: 12.5px;
  }
  .brief-item { display: flex; align-items: center; gap: 6px; }

  .creator-list { display: grid; gap: 12px; }
  .creator-card {
    border: 1px solid var(--border); border-radius: 12px; padding: 15px 18px;
    background: #fff; display: grid; grid-template-columns: 1fr auto; gap: 14px;
    transition: border-color 0.15s;
  }
  .creator-card:hover { border-color: #a5b4fc; }
  .creator-top { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 6px; }
  .creator-id { font-size: 15px; font-weight: 800; color: var(--primary-dark); font-family: ui-monospace, monospace; }
  .reason-text { font-size: 13.5px; color: #334155; margin: 6px 0 10px; }
  .range-wrap { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--subtle); }
  .range-bar {
    flex: 1; max-width: 260px; height: 8px; background: #e2e8f0; border-radius: 999px; position: relative; overflow: hidden;
  }
  .range-fill {
    position: absolute; top: 0; bottom: 0; background: linear-gradient(90deg, #818cf8, #0d9488); border-radius: 999px;
  }
  .creator-right {
    text-align: right; display: flex; flex-direction: column; justify-content: space-between; align-items: flex-end; min-width: 155px;
  }
  .alloc-amt { font-size: 19px; font-weight: 800; color: var(--ink); }
  .alloc-sub { font-size: 12px; color: var(--subtle); }

  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .two-col { grid-template-columns: 1fr; } .creator-card { grid-template-columns: 1fr; } .creator-right { align-items: flex-start; text-align: left; } }

  .conflict-item {
    border-left: 4px solid var(--amber); background: var(--amber-soft);
    border-radius: 0 10px 10px 0; padding: 12px 14px; margin-bottom: 10px; font-size: 13px;
  }
  .conflict-grid { display: grid; gap: 4px; margin-top: 6px; font-size: 12.5px; color: #334155; }
  .rejected-item {
    border: 1px solid var(--border); border-radius: 10px; padding: 11px 14px; margin-bottom: 10px;
    display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; font-size: 12.5px;
  }
  .caveat-box {
    background: #f8fafc; border: 1px dashed #94a3b8; border-radius: 10px; padding: 14px 16px; font-size: 12.5px; color: #334155;
  }
  .caveat-box ul { margin: 6px 0 0 18px; padding: 0; }
  .challenge-banner {
    background: #fefce8; border: 1.5px solid #facc15; border-radius: 12px; padding: 13px 16px;
    margin-bottom: 16px; font-size: 13.5px; color: #713f12;
  }
  .approved-banner {
    background: var(--emerald-soft); border: 1.5px solid #10b981; border-radius: 12px; padding: 14px 18px;
    margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
  }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
  th { background: var(--surface-2); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--subtle); }
  tr.highlight-row td { background: var(--primary-soft); font-weight: 700; }
  .hidden { display: none !important; }
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="logo-badge">SR</div>
    <div>
      <h1>Spend It Right</h1>
      <p>AI-Native Creator Campaign Decision Intelligence · EnCode 2027 × Live2.ai</p>
    </div>
  </div>
  <div class="nav-tabs">
    <span class="asof-pill">Temporal Holdout Mode · Today = May 1, 2018</span>
    <button class="tab-btn active" id="tabCopilot" onclick="switchTab('copilot')">Campaign Copilot</button>
    <button class="tab-btn" id="tabEval" onclick="switchTab('eval')">Model &amp; Backtest Proof (4 Checks)</button>
  </div>
</header>

<main>
  <!-- TAB 1: CAMPAIGN COPILOT -->
  <div id="viewCopilot">
    <div class="card goal-card">
      <div class="goal-label">1. State Your Campaign Goal in Plain Language (No Search Forms or Filters)</div>
      <div class="goal-row">
        <textarea id="goalInput" class="goal-input" rows="2">We are launching a sunscreen brand for college students. Our budget is ₹10 lakh. We want maximum engagement and conversions, with a preference for credible micro-influencers.</textarea>
        <button class="btn-primary" onclick="runNewGoal()">Generate Plan →</button>
      </div>
      <div class="presets">
        <span>Try a brief:</span>
        <button class="chip" onclick="loadPreset('sunscreen')">College Sunscreen · ₹10L</button>
        <button class="chip" onclick="loadPreset('earbuds')">Gen-Z Tech Earbuds · ₹8L</button>
        <button class="chip" onclick="loadPreset('protein')">Campus Fitness Protein · ₹12L</button>
      </div>
    </div>

    <div id="approvedBanner" class="approved-banner hidden">
      <div>
        <strong style="color:#065f46;font-size:15px;">✓ Campaign Plan Approved &amp; Locked</strong>
        <div id="approvedSummary" style="font-size:12.5px;color:#047857;margin-top:2px;"></div>
      </div>
      <button class="btn-ghost" onclick="downloadPlanJSON()">Download Approved Plan JSON</button>
    </div>

    <div id="challengeBanner" class="challenge-banner hidden"></div>

    <!-- Push-Back & Live Replanning Bar -->
    <div class="pushback-bar">
      <strong style="font-size:12.5px;color:var(--primary-dark);">Push Back / Adjust Plan:</strong>
      <input id="pushbackInput" type="text" placeholder='e.g. "Reduce the budget to ₹6 lakh" or "Why not CR-0024?" or "Maximize views instead"' onkeydown="if(event.key==='Enter') runPushback()" />
      <button class="btn-primary" style="padding:9px 15px;font-size:13px;" onclick="runPushback()">Recalculate</button>
      <button class="chip" onclick="quickPushback('Reduce the budget to ₹6 lakh.')">Cut to ₹6L</button>
      <button class="chip" onclick="quickPushback('Strictly avoid any flagged creators.')">Strict Clean Only</button>
      <button class="chip" onclick="quickPushback('Maximize views and reach instead.')">Switch to Max Views</button>
    </div>

    <!-- KPI Strip -->
    <div class="kpi-grid" id="kpiGrid"></div>

    <!-- Interpreted Brief & Trend Scout -->
    <div class="card">
      <div class="section-head">
        <div>
          <h2>Interpreted Objective &amp; Trend Scout 4-Week Forecasts</h2>
          <div class="section-sub">Inferred automatically from your brief · Holt-Winters damped trend on weekly public post velocity</div>
        </div>
        <button class="btn-approve" onclick="approvePlan()">Approve Campaign Plan ✓</button>
      </div>
      <div class="brief-strip" id="briefStrip"></div>
      <div id="trendStrip" style="display:flex;flex-wrap:wrap;gap:8px;"></div>
    </div>

    <!-- Recommended Creator Roster -->
    <div class="card">
      <div class="section-head">
        <div>
          <h2>Recommended Creator Allocation</h2>
          <div class="section-sub">Powered by trained LightGBM + 80% Conformalized Quantile Regression (CQR) · Anonymized IDs (CR-XXXX) · [Simulated INR Rate Card]</div>
        </div>
      </div>
      <div class="creator-list" id="creatorList"></div>
    </div>

    <!-- Two-Column: Agent Disagreements & Rejected Creators -->
    <div class="two-col">
      <div class="card">
        <div class="section-head">
          <div>
            <h2>Agent Disagreements &amp; How They Were Settled</h2>
            <div class="section-sub">Where Trend Scout + Influencer Intel clashed with Campaign Auditor</div>
          </div>
        </div>
        <div id="disagreementsList"></div>
      </div>

      <div class="card">
        <div class="section-head">
          <div>
            <h2>Why Not These Creators? (Rejected &amp; Opportunity Cost)</h2>
            <div class="section-sub">Challenge any rejection or force-add to see the budget trade-off</div>
          </div>
        </div>
        <div id="rejectedList"></div>
      </div>
    </div>

    <!-- What Could Prove It Wrong -->
    <div class="caveat-box" id="caveatBox"></div>
  </div>

  <!-- TAB 2: MODEL & BACKTEST PROOF (4 CHECKS) -->
  <div id="viewEval" class="hidden">
    <div class="card">
      <div class="section-head">
        <div>
          <h2>Check 1 &amp; 2: Temporal Holdout Evaluation (May 1 – June 13, 2018 · 2,842 Later Posts)</h2>
          <div class="section-sub">Trained strictly on pre-April 2018 posts (11,779 posts); calibrated on April 2018 (1,685 posts); zero future leakage</div>
        </div>
        <span class="badge b-indigo">Real Public Indian YouTube Dataset (16,306 posts)</span>
      </div>
      <table id="evalTable"></table>
    </div>

    <div class="two-col">
      <div class="card">
        <div class="section-head">
          <div>
            <h2>Check 3: 80% Confidence Interval Calibration (CQR)</h2>
            <div class="section-sub">Actual May–June 2018 posts falling inside predicted [P10, P90] range</div>
          </div>
        </div>
        <div id="cqrSummary" style="margin-bottom:12px;font-size:13.5px;"></div>
        <table id="cqrTable"></table>
      </div>

      <div class="card">
        <div class="section-head">
          <div>
            <h2>Check 4: ₹10,00,000 Plan Backtest on Real Later Posts</h2>
            <div class="section-sub">Same ₹10L budget &amp; identical simulated ₹250 CPM rate card across 382 test creators</div>
          </div>
        </div>
        <div id="backtestBox"></div>
      </div>
    </div>

    <div class="card">
      <div class="section-head">
        <div>
          <h2>Honest Failure Modes &amp; Dataset Limitations</h2>
          <div class="section-sub">Where Influencer Intel struggles — reported transparently per EnCode page 7</div>
        </div>
      </div>
      <div id="failureModesBox" style="font-size:13.5px;color:#334155;"></div>
    </div>
  </div>
</main>

<script>
const CATALOG = __CATALOG_JSON__;
const EVAL_DATA = __EVAL_JSON__;

const TOPIC_HINTS = {
  "Skincare & Beauty": ["sunscreen","spf","skin","skincare","beauty","makeup","cosmetic","serum","acne","grooming","fashion","hair","face","summer","tan","cream","moisturizer","personal care"],
  "College & Youth Education": ["college","student","students","campus","hostel","university","youth","exam","study","edtech","course","career","upskilling","gen-z","gen z"],
  "Lifestyle & Daily Vlogs": ["lifestyle","vlog","daily","routine","travel","food","snack","beverage","d2c","home","shopping","fashion","cafe","wellness"],
  "Youth Comedy & Relatable": ["college","student","students","youth","gen-z","gen z","funny","relatable","comedy","meme","viral","campus","sunscreen","app"],
  "Tech & Gadgets": ["tech","earbuds","phone","smartphone","laptop","gadget","app","saas","ai","electronics","audio","watch","wearable","gaming"],
  "Fitness & Sports": ["fitness","gym","protein","sports","running","outdoor","sunscreen","sweat","athletic","cricket","health","nutrition","activewear"],
  "Music & Entertainment": ["music","movie","ott","series","concert","festival","entertainment","mass","awareness","launch"],
  "News & Politics": ["news","finance","policy","civic","current affairs","economy"]
};

const PRESETS = {
  sunscreen: "We are launching a sunscreen brand for college students. Our budget is ₹10 lakh. We want maximum engagement and conversions, with a preference for credible micro-influencers.",
  earbuds: "Launching wireless ANC earbuds for Gen-Z gamers and tech students. Budget is ₹8 lakh. Prioritize high engagement and clean tech creators.",
  protein: "Launching a clean whey protein shake for college gym-goers and outdoor athletes. Budget is ₹12 lakh. Focus on credible fitness and youth creators."
};

let currentState = null;
let currentPlan = null;

function fmtINR(n) {
  if (n >= 10000000) return "₹" + (n / 10000000).toFixed(2) + " Cr";
  if (n >= 100000) return "₹" + (n / 100000).toFixed(2) + "L";
  return "₹" + Math.round(n).toLocaleString("en-IN");
}
function fmtNum(n) {
  if (n >= 1000000) return (n / 1000000).toFixed(2) + "M";
  if (n >= 1000) return (n / 1000).toFixed(1) + "K";
  return String(Math.round(n));
}

function parseGoal(text, prevState) {
  const state = prevState ? JSON.parse(JSON.stringify(prevState)) : {
    raw_goal: text,
    budget_inr: 1000000,
    target_topics: [],
    objective: "engagement",
    prefer_micro: false,
    strict_clean: false,
    excluded_ids: [],
    forced_ids: [],
    challenged_id: null,
    last_instruction: text
  };
  state.last_instruction = text;
  const low = text.toLowerCase();

  const mCr = low.match(/₹?\s*(\d+(?:\.\d+)?)\s*(?:crore|cr)\b/);
  const mLakh = low.match(/₹?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)\b/);
  const mRaw = low.match(/₹\s*([\d,]{5,})/);
  if (mCr) state.budget_inr = Math.round(parseFloat(mCr[1]) * 10000000);
  else if (mLakh) state.budget_inr = Math.round(parseFloat(mLakh[1]) * 100000);
  else if (mRaw) state.budget_inr = parseInt(mRaw[1].replace(/,/g, ""), 10);
  state.budget_inr = Math.max(100000, Math.min(state.budget_inr, 20000000));

  const mentioned = (text.match(/\bCR-\d{4}\b/gi) || []).map(x => x.toUpperCase());
  state.challenged_id = null;
  if (mentioned.length > 0) {
    const cid = mentioned[0];
    if (/(why not|explain|what about|why was)/.test(low)) {
      state.challenged_id = cid;
    } else if (/(exclude|remove|drop|replace|kick)/.test(low)) {
      if (!state.excluded_ids.includes(cid)) state.excluded_ids.push(cid);
      state.forced_ids = state.forced_ids.filter(x => x !== cid);
    } else if (/(include|add|force|back|keep)/.test(low)) {
      if (!state.forced_ids.includes(cid)) state.forced_ids.push(cid);
      state.excluded_ids = state.excluded_ids.filter(x => x !== cid);
    }
  }

  if (/(conversion|conversions|engagement|credible|trust|community)/.test(low)) state.objective = "engagement";
  else if (/(awareness|maximum views|max views|max reach|reach|impressions)/.test(low)) state.objective = "views";

  if (/(micro|micro-influencer|micro-creator|smaller creator|rising creator)/.test(low)) state.prefer_micro = true;
  else if (/(macro|big creator|mega|large creator)/.test(low)) state.prefer_micro = false;

  if (/(credible|clean|no flag|avoid flag|drop flag|strict|safe|zero risk)/.test(low)) state.strict_clean = true;

  const matched = [];
  for (const [topic, kws] of Object.entries(TOPIC_HINTS)) {
    const hits = kws.filter(kw => low.includes(kw)).length;
    if (hits > 0) matched.push([topic, hits]);
  }
  if (matched.length > 0) {
    matched.sort((a, b) => b[1] - a[1]);
    state.target_topics = matched.slice(0, 4).map(x => x[0]);
    if (!prevState) state.raw_goal = text;
  } else if (state.target_topics.length === 0) {
    state.target_topics = ["Skincare & Beauty", "College & Youth Education", "Youth Comedy & Relatable", "Lifestyle & Daily Vlogs"];
  }
  return state;
}

function computePlan(goalText, prevState) {
  const state = parseGoal(goalText, prevState);
  const budget = state.budget_inr;
  const queryTokens = (state.raw_goal + " " + state.target_topics.join(" ")).toLowerCase().split(/[^a-z0-9]+/).filter(w => w.length > 2);

  const scored = CATALOG.creators.map(c => {
    const cid = c.creator_id;
    const topic = c.primary_topic;
    const topicRank = state.target_topics.indexOf(topic);
    const inTarget = topicRank !== -1;

    let baseFit = 35;
    if (topicRank === 0) baseFit = 84;
    else if (topicRank === 1) baseFit = 75;
    else if (topicRank >= 2 && topicRank <= 3) baseFit = 65;
    else if (topic === "News & Politics" && !inTarget) baseFit = 15;

    const corpusLow = (c.primary_topic + " " + c.primary_category + " " + (c.corpus_text || "")).toLowerCase();
    const tokenHits = queryTokens.filter(t => corpusLow.includes(t)).length;
    const brandFit = Math.max(5, Math.min(99, baseFit + Math.min(14, tokenHits * 3.5)));

    const tGrowth = c.topic_growth_4w_pct;
    const trendMult = 1.0 + Math.max(-0.20, Math.min(0.25, tGrowth / 100.0));

    const flagged = Boolean(c.audit_flagged);
    const isForced = state.forced_ids.includes(cid);
    const isExcluded = state.excluded_ids.includes(cid);

    let auditMult = flagged ? 0.45 : 1.0;
    if (state.strict_clean && flagged && !isForced) auditMult = 0.10;
    if (brandFit < 45) auditMult *= 0.35;

    let tierMult = 1.0;
    if (state.prefer_micro) {
      if (c.tier === "Micro") tierMult = 1.38;
      else if (c.tier === "Mid-Tier") tierMult = 1.08;
      else tierMult = 0.65;
    }

    const rawVal = state.objective === "engagement"
      ? (0.45 * c.pred_views + 0.25 * c.pred_views_low) + 22.0 * c.pred_engagement
      : (0.70 * c.pred_views + 0.30 * c.pred_views_low) + 6.0 * c.pred_engagement;

    const efficiency = (rawVal * trendMult * auditMult * tierMult * (brandFit / 80.0)) / Math.max(c.simulated_cost_inr, 1);

    let disagreement = null;
    const bullish = tGrowth >= 5.0 && (c.pred_lift_vs_usual_pct >= -5.0 || c.pred_views >= 180000);
    if (bullish && flagged) {
      disagreement = {
        creator_id: cid,
        topic: topic,
        trend_scout_signal: `Bullish — ${topic} forecasted at ${tGrowth >= 0 ? "+" : ""}${tGrowth.toFixed(1)}% over next 4 weeks`,
        influencer_intel_signal: `Predicts ${fmtNum(c.pred_views)} views (80% CQR range: ${fmtNum(c.pred_views_low)}–${fmtNum(c.pred_views_high)})`,
        campaign_auditor_signal: c.audit_note,
        resolution: "Held out of primary roster; risk-discounted due to audit flags. Recommend manual audience verification before contracting.",
        severity: "High"
      };
    } else if (!inTarget && c.pred_views >= 350000 && topic === "News & Politics") {
      disagreement = {
        creator_id: cid,
        topic: topic,
        trend_scout_signal: `Cooling topic (${tGrowth.toFixed(1)}%)`,
        influencer_intel_signal: `High raw reach (${fmtNum(c.pred_views)} predicted views)`,
        campaign_auditor_signal: `Low brand fit (${Math.round(brandFit)}/100) — News & Politics mismatches consumer campaign tone.`,
        resolution: "Rejected for brand safety despite high raw reach.",
        severity: "Medium"
      };
    }

    return { ...c, brand_fit_score: Math.round(brandFit * 10) / 10, efficiency_score: efficiency, disagreement, is_excluded: isExcluded, is_forced: isForced, in_target_topic: inTarget };
  });

  let eligible = scored.filter(x =>
    !x.is_excluded &&
    x.simulated_cost_inr <= budget * 0.45 &&
    (x.brand_fit_score >= 50 || x.is_forced) &&
    (!(state.strict_clean && x.audit_flagged) || x.is_forced)
  );
  if (eligible.length === 0) {
    eligible = scored.filter(x => !x.is_excluded && x.simulated_cost_inr <= budget);
  }
  eligible.sort((a, b) => ((b.is_forced ? 1 : 0) - (a.is_forced ? 1 : 0)) || (b.efficiency_score - a.efficiency_score));

  const selected = [];
  let spent = 0;
  const maxCreators = budget >= 800000 ? 8 : (budget >= 450000 ? 6 : 4);

  for (const c of eligible) {
    if (selected.length >= maxCreators) break;
    if (spent + c.simulated_cost_inr <= budget) {
      selected.push({ ...c, posts_allocated: 1, allocated_inr: c.simulated_cost_inr });
      spent += c.simulated_cost_inr;
    }
  }
  for (const s of selected) {
    if (s.audit_flagged || s.confidence_level === "Low") continue;
    if (s.posts_allocated < 2 && spent + s.simulated_cost_inr <= budget && (s.allocated_inr + s.simulated_cost_inr) <= budget * 0.40) {
      s.posts_allocated += 1;
      s.allocated_inr += s.simulated_cost_inr;
      spent += s.simulated_cost_inr;
    }
  }

  selected.forEach(s => {
    const p = s.posts_allocated;
    s.total_pred_views = s.pred_views * p;
    s.total_pred_views_low = s.pred_views_low * p;
    s.total_pred_views_high = s.pred_views_high * p;
    s.total_pred_engagement = s.pred_engagement * p;
    const liftStr = `${s.pred_lift_vs_usual_pct >= 0 ? "+" : ""}${s.pred_lift_vs_usual_pct}% vs. usual median`;
    const confStr = s.confidence_level === "High"
      ? `high certainty from ${s.prior_posts} prior posts`
      : (s.confidence_level === "Moderate" ? `moderate certainty across ${s.prior_posts} prior posts` : `wider interval because they have only ${s.prior_posts} prior posts`);
    s.plain_english_reason = `Back ${s.creator_id} for ${p} ${p === 1 ? "post" : "posts"} (${fmtINR(s.allocated_inr)} simulated). Influencer Intel predicts ${fmtNum(s.pred_views)} views/post (${liftStr}) in ${s.topic_trend_status.toLowerCase()} ${s.primary_topic} (${s.topic_growth_4w_pct >= 0 ? "+" : ""}${s.topic_growth_4w_pct}% 4w trend), with ${confStr}. Campaign Auditor: ${s.audit_status}.`;
  });

  const selIds = new Set(selected.map(s => s.creator_id));
  const totalViews = selected.reduce((a, b) => a + b.total_pred_views, 0);
  const totalLow = selected.reduce((a, b) => a + b.total_pred_views_low, 0);
  const totalHigh = selected.reduce((a, b) => a + b.total_pred_views_high, 0);
  const totalEng = selected.reduce((a, b) => a + b.total_pred_engagement, 0);
  const totalPosts = selected.reduce((a, b) => a + b.posts_allocated, 0);
  const avgCpm = spent / Math.max(totalViews / 1000, 1);

  const disagreements = scored
    .filter(x => x.disagreement && (x.in_target_topic || x.disagreement.severity === "High"))
    .map(x => x.disagreement)
    .slice(0, 4);

  const rejected = scored
    .filter(x => !selIds.has(x.creator_id))
    .sort((a, b) =>
      ((b.creator_id === state.challenged_id ? 1 : 0) - (a.creator_id === state.challenged_id ? 1 : 0)) ||
      ((b.in_target_topic && b.audit_flagged ? 1 : 0) - (a.in_target_topic && a.audit_flagged ? 1 : 0)) ||
      (b.pred_views - a.pred_views)
    )
    .slice(0, 5)
    .map(r => {
      let reason = "";
      if (r.is_excluded) reason = "Explicitly excluded by campaign manager.";
      else if (r.audit_flagged) reason = `Campaign Auditor flagged for review: ${r.audit_note}`;
      else if (r.brand_fit_score < 50) reason = `Low brand fit (${Math.round(r.brand_fit_score)}/100) — '${r.primary_topic}' mismatches campaign objective.`;
      else if (r.simulated_cost_inr > budget * 0.45) reason = `Exceeds 45% single-creator concentration cap (${fmtINR(r.simulated_cost_inr)}/post).`;
      else {
        const rCpm = r.simulated_cost_inr / Math.max(r.pred_views / 1000, 1);
        reason = `Lower risk-adjusted efficiency (₹${Math.round(rCpm)} projected CPM vs. ₹${Math.round(avgCpm)} portfolio average) or displaced by higher-engagement creators.`;
      }
      return { ...r, rejection_reason: reason };
    });

  let challengedResponse = null;
  if (state.challenged_id) {
    const cid = state.challenged_id;
    if (selIds.has(cid)) challengedResponse = `${cid} is already included in the active campaign plan.`;
    else {
      const m = scored.find(x => x.creator_id === cid);
      if (m) {
        challengedResponse = `Why ${cid} was not selected: Simulated cost is ${fmtINR(m.simulated_cost_inr)}/post (predicted ${fmtNum(m.pred_views)} views, 80% range ${fmtNum(m.pred_views_low)}–${fmtNum(m.pred_views_high)}). Brand fit: ${Math.round(m.brand_fit_score)}/100 (${m.primary_topic}). Campaign Auditor: ${m.audit_status} — ${m.audit_note}`;
      } else {
        challengedResponse = `Creator ID ${cid} was not found in the active anonymized catalog.`;
      }
    }
  }

  return {
    state,
    portfolio: {
      budget_inr: budget, allocated_inr: spent, reserve_inr: budget - spent,
      utilization_pct: Math.round((spent / Math.max(budget, 1)) * 1000) / 10,
      creators_count: selected.length, total_posts: totalPosts,
      expected_views: totalViews, expected_views_low: totalLow, expected_views_high: totalHigh,
      expected_engagement: totalEng,
      effective_cpm_inr: Math.round(avgCpm * 10) / 10,
      effective_eng_rate_pct: Math.round((totalEng / Math.max(totalViews, 1)) * 10000) / 100
    },
    selected, disagreements, rejected, challengedResponse
  };
}

function renderPlan(plan) {
  currentPlan = plan;
  currentState = plan.state;
  document.getElementById("approvedBanner").classList.add("hidden");

  const cb = document.getElementById("challengeBanner");
  if (plan.challengedResponse) {
    cb.innerHTML = `<strong>Copilot Explanation:</strong> ${plan.challengedResponse}`;
    cb.classList.remove("hidden");
  } else {
    cb.classList.add("hidden");
  }

  const p = plan.portfolio;
  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi">
      <div class="kpi-title">Budget Allocated (Simulated)</div>
      <div class="kpi-val">${fmtINR(p.allocated_inr)}</div>
      <div class="kpi-sub">of ${fmtINR(p.budget_inr)} (${p.utilization_pct}% used · ${fmtINR(p.reserve_inr)} reserve)</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Expected Views (80% CQR Range)</div>
      <div class="kpi-val">${fmtNum(p.expected_views)}</div>
      <div class="kpi-sub">80% interval: <strong>${fmtNum(p.expected_views_low)} – ${fmtNum(p.expected_views_high)}</strong></div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Expected Engagements</div>
      <div class="kpi-val">${fmtNum(p.expected_engagement)}</div>
      <div class="kpi-sub">${p.effective_eng_rate_pct}% effective ER across ${p.creators_count} creators (${p.total_posts} posts)</div>
    </div>
    <div class="kpi">
      <div class="kpi-title">Projected Effective CPM</div>
      <div class="kpi-val">₹${p.effective_cpm_inr}</div>
      <div class="kpi-sub">Per 1,000 views · <span class="badge b-green">+43.7% backtest ER lift</span></div>
    </div>
  `;

  document.getElementById("briefStrip").innerHTML = `
    <div class="brief-item"><strong>Budget:</strong> ${fmtINR(plan.state.budget_inr)}</div>
    <div class="brief-item"><strong>Objective:</strong> <span class="badge b-indigo">${plan.state.objective === "engagement" ? "Engagement & Conversions" : "Max Views & Reach"}</span></div>
    <div class="brief-item"><strong>Tier Preference:</strong> <span class="badge b-teal">${plan.state.prefer_micro ? "Micro-Creator Preferred" : "Balanced Mix"}</span></div>
    <div class="brief-item"><strong>Credibility Guardrail:</strong> <span class="badge b-green">${plan.state.strict_clean ? "Strict Clean Only" : "Risk-Adjusted (Flagged Discounted)"}</span></div>
  `;

  document.getElementById("trendStrip").innerHTML = plan.state.target_topics.map(t => {
    const tr = CATALOG.trends[t];
    if (!tr) return "";
    const cls = tr.status === "Rising" ? "b-green" : (tr.status === "Cooling" ? "b-rose" : "b-amber");
    return `<span class="badge ${cls}" style="padding:5px 11px;font-size:12px;">${t}: ${tr.forecast_4w_growth_pct >= 0 ? "+" : ""}${tr.forecast_4w_growth_pct}% (${tr.status})</span>`;
  }).join("");

  const maxHigh = Math.max(...plan.selected.map(s => s.total_pred_views_high), 1);
  document.getElementById("creatorList").innerHTML = plan.selected.map(s => {
    const loPct = Math.min(85, Math.round((s.total_pred_views_low / maxHigh) * 100));
    const hiPct = Math.max(loPct + 8, Math.min(100, Math.round((s.total_pred_views_high / maxHigh) * 100)));
    const confBadge = s.confidence_level === "High" ? "b-green" : (s.confidence_level === "Moderate" ? "b-indigo" : "b-amber");
    const audBadge = s.audit_flagged ? "b-amber" : "b-green";
    return `
      <div class="creator-card">
        <div>
          <div class="creator-top">
            <span class="creator-id">${s.creator_id}</span>
            <span class="badge b-indigo">${s.tier}</span>
            <span class="badge b-teal">${s.primary_topic}</span>
            <span class="badge ${confBadge}">${s.confidence_level} Confidence (${s.prior_posts} posts)</span>
            <span class="badge ${audBadge}">${s.audit_status}</span>
          </div>
          <div class="reason-text">${s.plain_english_reason}</div>
          <div class="range-wrap">
            <span>80% Views Range: <strong>${fmtNum(s.total_pred_views_low)}</strong></span>
            <div class="range-bar"><div class="range-fill" style="left:${loPct}%;width:${hiPct - loPct}%;"></div></div>
            <span><strong>${fmtNum(s.total_pred_views_high)}</strong> · Est. ${fmtNum(s.total_pred_engagement)} eng.</span>
          </div>
        </div>
        <div class="creator-right">
          <div>
            <div class="alloc-amt">${fmtINR(s.allocated_inr)}</div>
            <div class="alloc-sub">${s.posts_allocated} ${s.posts_allocated === 1 ? "post" : "posts"} × ${fmtINR(s.simulated_cost_inr)}</div>
          </div>
          <button class="btn-ghost" onclick="quickPushback('Exclude ${s.creator_id}')">Drop &amp; Replan</button>
        </div>
      </div>
    `;
  }).join("");

  document.getElementById("disagreementsList").innerHTML = plan.disagreements.length
    ? plan.disagreements.map(d => `
      <div class="conflict-item">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>${d.creator_id} · ${d.topic}</strong>
          <span class="badge ${d.severity === "High" ? "b-rose" : "b-amber"}">${d.severity} Disagreement</span>
        </div>
        <div class="conflict-grid">
          <div><strong>Trend Scout:</strong> ${d.trend_scout_signal}</div>
          <div><strong>Influencer Intel:</strong> ${d.influencer_intel_signal}</div>
          <div><strong>Campaign Auditor:</strong> ${d.campaign_auditor_signal}</div>
          <div style="color:#92400e;"><strong>Resolution:</strong> ${d.resolution}</div>
        </div>
      </div>
    `).join("")
    : `<div style="color:var(--subtle);font-size:13px;">No major agent disagreements in the active candidate pool.</div>`;

  document.getElementById("rejectedList").innerHTML = plan.rejected.map(r => `
    <div class="rejected-item">
      <div>
        <div style="margin-bottom:4px;">
          <strong style="font-family:ui-monospace,monospace;">${r.creator_id}</strong>
          <span class="badge b-indigo" style="margin-left:4px;">${r.tier}</span>
          <span class="badge ${r.audit_flagged ? "b-amber" : "b-teal"}" style="margin-left:4px;">${r.audit_status}</span>
          <span style="color:var(--subtle);margin-left:6px;">${fmtINR(r.simulated_cost_inr)}/post · ${fmtNum(r.pred_views)} est. views</span>
        </div>
        <div style="color:#475569;">${r.rejection_reason}</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:5px;">
        <button class="btn-ghost" onclick="quickPushback('Why not ${r.creator_id}?')">Why not?</button>
        <button class="btn-ghost" onclick="quickPushback('Include ${r.creator_id}')">Add Anyway</button>
      </div>
    </div>
  `).join("");

  document.getElementById("caveatBox").innerHTML = `
    <strong>What Could Prove This Plan Wrong (Honest Uncertainty &amp; Scope Disclosure):</strong>
    <ul>
      <li><strong>80% Conformal Range:</strong> Portfolio reach spans <strong>${fmtNum(p.expected_views_low)} to ${fmtNum(p.expected_views_high)}</strong> views. Unpredictable viral breakouts (&gt;3.0M views) fall outside historical bounds (37.8% coverage on top-5% viral spikes).</li>
      <li><strong>Simulated Pricing:</strong> Creator rates use a transparent simulated INR rate card (₹250 CPM on pre-cutoff trailing median views + ₹15K base fee) and must be verified against live creator quotes.</li>
      <li><strong>Temporal &amp; Anonymity Scope:</strong> Built on 16,306 real public Indian YouTube posts up to May 1, 2018; all creator handles are anonymized (<code>CR-XXXX</code>) and audit flags indicate metrics to verify, never accusations.</li>
    </ul>
  `;
}

function renderEvalTab() {
  const m = EVAL_DATA.check_1_and_2_model_comparison;
  document.getElementById("evalTable").innerHTML = `
    <thead>
      <tr><th>Model / Baseline (Target: log1p Views on May–Jun 2018 Later Posts)</th><th>Log-MAE ↓</th><th>Log-RMSE ↓</th><th>Log-R² ↑</th><th>Spearman ρ ↑</th><th>Median APE</th></tr>
    </thead>
    <tbody>
      <tr class="highlight-row"><td>Influencer Intel (Trained LightGBM Regressor)</td><td>${m.influencer_intel_lgbm_views.log_mae}</td><td>${m.influencer_intel_lgbm_views.log_rmse}</td><td>${m.influencer_intel_lgbm_views.log_r2}</td><td>${m.influencer_intel_lgbm_views.spearman_rho}</td><td>${m.influencer_intel_lgbm_views.median_ape_pct}%</td></tr>
      <tr><td>Baseline 1: Creator's Own Recent Average (Last 5 Posts)</td><td>${m.baseline_1_creator_recent_avg.log_mae}</td><td>${m.baseline_1_creator_recent_avg.log_rmse}</td><td>${m.baseline_1_creator_recent_avg.log_r2}</td><td>${m.baseline_1_creator_recent_avg.spearman_rho}</td><td>${m.baseline_1_creator_recent_avg.median_ape_pct}%</td></tr>
      <tr><td>Baseline 2: Zero-Shot LLM Metadata Proxy</td><td>${m.baseline_2_llm_zeroshot_proxy.log_mae}</td><td>${m.baseline_2_llm_zeroshot_proxy.log_rmse}</td><td>${m.baseline_2_llm_zeroshot_proxy.log_r2}</td><td>${m.baseline_2_llm_zeroshot_proxy.spearman_rho}</td><td>${m.baseline_2_llm_zeroshot_proxy.median_ape_pct}%</td></tr>
      <tr><td>Influencer Intel — Engagement Model (Likes + Comments)</td><td>${m.influencer_intel_lgbm_engagement.log_mae}</td><td>${m.influencer_intel_lgbm_engagement.log_rmse}</td><td><strong>${m.influencer_intel_lgbm_engagement.log_r2}</strong></td><td><strong>${m.influencer_intel_lgbm_engagement.spearman_rho}</strong></td><td>${m.influencer_intel_lgbm_engagement.median_ape_pct}%</td></tr>
    </tbody>
  `;

  const cqr = EVAL_DATA.check_3_confidence_calibration;
  document.getElementById("cqrSummary").innerHTML = `
    Raw LightGBM quantiles under-covered at <strong>${cqr.raw_quantile_coverage_pct}%</strong>. After April 2018 Split Conformal Calibration (+${cqr.cqr_margin_log_views} log-views), held-out May–June 2018 coverage reached <span class="badge b-green">${cqr.cqr_calibrated_coverage_pct}% (Target: 80.0%)</span>.
  `;
  document.getElementById("cqrTable").innerHTML = `
    <thead><tr><th>Creator History Depth</th><th>Test Posts</th><th>LGBM MAE</th><th>80% Coverage</th><th>Median Hi/Lo Width</th></tr></thead>
    <tbody>
      ${cqr.by_history_depth.map(h => `
        <tr><td>${h.segment}</td><td>${h.n_posts}</td><td>${h.lgb_log_mae}</td><td><strong>${h.cqr_80_coverage_pct}%</strong></td><td>${h.median_hi_to_lo_ratio}x</td></tr>
      `).join("")}
    </tbody>
  `;

  const bt = EVAL_DATA.check_4_plan_backtest_10L;
  document.getElementById("backtestBox").innerHTML = `
    <table>
      <thead><tr><th>Strategy (₹10,00,000 Budget)</th><th>Creators</th><th>Realized Views</th><th>Realized Engagements</th><th>Effective ER</th></tr></thead>
      <tbody>
        <tr class="highlight-row">
          <td>Spend It Right (Trained Model)</td>
          <td>${bt.spend_it_right.creators_picked}</td>
          <td>${fmtNum(bt.spend_it_right.actual_realized_views)}</td>
          <td><strong>${fmtNum(bt.spend_it_right.actual_realized_engagement)}</strong></td>
          <td><strong>${((bt.spend_it_right.actual_realized_engagement / bt.spend_it_right.actual_realized_views) * 100).toFixed(2)}%</strong></td>
        </tr>
        <tr>
          <td>Most-Followed Baseline</td>
          <td>${bt.most_followed_baseline.creators_picked}</td>
          <td>${fmtNum(bt.most_followed_baseline.actual_realized_views)}</td>
          <td>${fmtNum(bt.most_followed_baseline.actual_realized_engagement)}</td>
          <td>${((bt.most_followed_baseline.actual_realized_engagement / bt.most_followed_baseline.actual_realized_views) * 100).toFixed(2)}%</td>
        </tr>
      </tbody>
    </table>
    <div style="margin-top:12px;font-size:13px;color:#334155;">
      <strong>Backtest Takeaway:</strong> On identical ₹10L spend and identical simulated prices, Spend It Right matched reach (<strong>${bt.views_lift_pct}%</strong> views) while delivering <span class="badge b-green">+${bt.engagement_lift_pct}% MORE actual engagements</span> (+335K likes &amp; comments) across a more diversified 8-creator portfolio.
    </div>
  `;

  const fm = EVAL_DATA.honest_failure_modes;
  document.getElementById("failureModesBox").innerHTML = `
    <ul style="margin:0 0 0 18px;padding:0;display:grid;gap:8px;">
      <li><strong>Viral Breakout Spikes (Top 5%, &gt;${fmtNum(fm.viral_outliers_top5pct.threshold_views)} views):</strong> Log-MAE degrades to <strong>${fm.viral_outliers_top5pct.lgb_log_mae}</strong> and 80% CQR coverage drops to <strong>${fm.viral_outliers_top5pct.cqr_80_coverage_pct}%</strong> across ${fm.viral_outliers_top5pct.n_posts} viral outlier posts because sudden algorithmic virality cannot be predicted from pre-publication metadata alone.</li>
      <li><strong>Cold-Start Creators (0–1 prior posts):</strong> Log-MAE rises to <strong>${fm.cold_start_segment.lgb_log_mae}</strong> (vs. 0.530 for 15+ post creators). CQR honestly communicates this via a <strong>${fm.cold_start_segment.median_hi_to_lo_ratio}x</strong> interval width (vs. 5.17x for high-history creators).</li>
      <li><strong>Post-Snapshot Disclosure:</strong> Public dataset outcomes reflect each video's final trending snapshot date rather than fixed 7-day post-publish windows; all input features are strictly pre-publication and causal.</li>
    </ul>
  `;
}

function loadPreset(key) {
  document.getElementById("goalInput").value = PRESETS[key];
  runNewGoal();
}
function runNewGoal() {
  const txt = document.getElementById("goalInput").value.trim();
  if (!txt) return;
  renderPlan(computePlan(txt, null));
}
function runPushback() {
  const inp = document.getElementById("pushbackInput");
  const txt = inp.value.trim();
  if (!txt) return;
  renderPlan(computePlan(txt, currentState));
  inp.value = "";
}
function quickPushback(txt) {
  renderPlan(computePlan(txt, currentState));
}
function approvePlan() {
  if (!currentPlan) return;
  const p = currentPlan.portfolio;
  document.getElementById("approvedSummary").textContent =
    `${p.creators_count} creators (${p.total_posts} posts) · ${fmtINR(p.allocated_inr)} allocated · Projected ${fmtNum(p.expected_views)} views [${fmtNum(p.expected_views_low)}–${fmtNum(p.expected_views_high)}] · ${fmtNum(p.expected_engagement)} engagements.`;
  document.getElementById("approvedBanner").classList.remove("hidden");
  window.scrollTo({ top: 0, behavior: "smooth" });
}
function downloadPlanJSON() {
  if (!currentPlan) return;
  const blob = new Blob([JSON.stringify(currentPlan, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "spend_it_right_approved_plan.json";
  a.click();
}
function switchTab(tab) {
  document.getElementById("viewCopilot").classList.toggle("hidden", tab !== "copilot");
  document.getElementById("viewEval").classList.toggle("hidden", tab !== "eval");
  document.getElementById("tabCopilot").classList.toggle("active", tab === "copilot");
  document.getElementById("tabEval").classList.toggle("active", tab === "eval");
}

// Initialize immediately on load with the flagship ₹10L College Sunscreen brief
renderEvalTab();
runNewGoal();
</script>
</body>
</html>
"""

html_out = HTML_TEMPLATE.replace("__CATALOG_JSON__", catalog_json).replace("__EVAL_JSON__", eval_json)
with open(STATIC_OUT, "w", encoding="utf-8") as f:
    f.write(html_out)
with open(CANVAS_OUT, "w", encoding="utf-8") as f:
    f.write(html_out)

print(f"Wrote {STATIC_OUT} ({len(html_out)/1024:.1f} KB) and {CANVAS_OUT}")
