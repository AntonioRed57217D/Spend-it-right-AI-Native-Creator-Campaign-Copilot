"""
Phase 5: FastAPI Backend for Spend It Right (EnCode 2027)
Serves the AI-native Decision Intelligence web interface and live planning API.
Run locally: uvicorn app.main:app --reload --port 8000 (from spend_it_right/)
"""

import json
import os
import sys
from typing import Any, Dict, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# Ensure src/ is importable whether run from repo root or spend_it_right/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from allocator import SpendItRightEngine  # noqa: E402

CATALOG_PATH = os.path.join(BASE_DIR, "data", "processed", "creator_intelligence_catalog.json")
EVAL_PATH = os.path.join(BASE_DIR, "evaluation", "evaluation_results.json")
STATIC_INDEX = os.path.join(BASE_DIR, "app", "static", "index.html")

app = FastAPI(
    title="Spend It Right — AI-Native Creator Campaign Copilot",
    description="EnCode 2027 (IIT Guwahati / Live2.ai) 3-Agent Campaign Decision Intelligence API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = SpendItRightEngine(catalog_path=CATALOG_PATH)


class PlanRequest(BaseModel):
    goal: str
    prev_state: Optional[Dict[str, Any]] = None


@app.get("/")
def serve_home():
    return FileResponse(STATIC_INDEX)


@app.get("/api/health")
def health():
    return {"status": "ok", "as_of_date": engine.catalog["as_of_date"], "creators_loaded": len(engine.creators)}


@app.post("/api/plan")
def generate_plan(req: PlanRequest):
    return JSONResponse(engine.plan_campaign(req.goal, prev_state=req.prev_state))


@app.get("/api/evaluation")
def get_evaluation():
    with open(EVAL_PATH, "r") as f:
        return JSONResponse(json.load(f))


@app.get("/api/catalog")
def get_catalog():
    return JSONResponse(engine.catalog)
