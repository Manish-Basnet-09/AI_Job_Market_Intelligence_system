"""
api/main.py
-----------
FastAPI backend for the AI Job Market Intelligence System.

Endpoints
---------
GET  /              → health check
GET  /jobs          → merged job dataset (paginated)
GET  /skills        → top skills from postings
GET  /salary        → salary insights
POST /recommend     → skill recommendations for a user
"""

import os
import sys
import logging
from functools import lru_cache
from typing import List, Optional
import uvicorn

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from processing.merge_data import build_master_df, salary_insights
from processing.skill_extraction import get_top_skills, recommend_skills, parse_user_skills

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Job Market Intelligence API",
    description="Analyse job market trends, skills, and salary data.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Data loading (cached at startup)
# ---------------------------------------------------------------------------

_salaries_df: Optional[pd.DataFrame] = None
_postings_df: Optional[pd.DataFrame] = None
_merged_df: Optional[pd.DataFrame] = None
_model = None
_vectorizer = None


@app.on_event("startup")
async def startup_event():
    """Load datasets and models once at startup."""
    global _salaries_df, _postings_df, _merged_df, _model, _vectorizer

    logger.info("Loading datasets...")
    try:
        _salaries_df, _postings_df, _merged_df = build_master_df()
        logger.info(f"Salaries: {len(_salaries_df)} rows | Postings: {len(_postings_df)} rows")
    except FileNotFoundError as exc:
        logger.warning(f"Dataset not found: {exc}. API will serve empty responses.")
        _salaries_df = pd.DataFrame()
        _postings_df = pd.DataFrame()
        _merged_df = pd.DataFrame()

    logger.info("Loading ML models...")
    try:
        _model = joblib.load("models/model.pkl")
        _vectorizer = joblib.load("models/vectorizer.pkl")
        logger.info("Models loaded successfully.")
    except FileNotFoundError:
        logger.warning("Model files not found. /predict endpoint unavailable.")


def _require_data(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if df is None or df.empty:
        raise HTTPException(status_code=503, detail=f"{name} dataset not available.")
    return df


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class RecommendRequest(BaseModel):
    skills: str  # comma-separated skill string
    top_n: int = 10


class RecommendResponse(BaseModel):
    user_skills: List[str]
    recommended_skills: List[str]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def health():
    """Health check endpoint."""
    return {"status": "ok", "service": "AI Job Market Intelligence API"}


@app.get("/jobs", tags=["Jobs"])
def get_jobs(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=500, description="Rows per page"),
    job_title: Optional[str] = Query(None, description="Filter by job title (case-insensitive)"),
    location: Optional[str] = Query(None, description="Filter by location"),
):
    """
    Return paginated job postings with salary info.

    Query params
    ------------
    page, page_size : pagination controls
    job_title       : optional title filter
    location        : optional location filter
    """
    df = _require_data(_merged_df, "Merged jobs")

    if job_title:
        df = df[df["job_title"].str.contains(job_title, case=False, na=False)]
    if location and "location" in df.columns:
        df = df[df["location"].str.contains(location, case=False, na=False)]

    total = len(df)
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end]

    # Serialise lists so JSON is happy
    records = page_df.copy()
    if "skills" in records.columns:
        records["skills"] = records["skills"].apply(
            lambda x: x if isinstance(x, list) else []
        )

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "data": records.where(pd.notna(records), None).to_dict(orient="records"),
    }


@app.get("/skills", tags=["Skills"])
def get_skills(top_n: int = Query(30, ge=5, le=100)):
    """Return top N most in-demand skills from job postings."""
    df = _require_data(_postings_df, "Postings")

    if "skills" not in df.columns:
        raise HTTPException(status_code=503, detail="Skills column not found.")

    top = get_top_skills(df["skills"], top_n=top_n)
    return top.to_dict(orient="records")


@app.get("/salary", tags=["Salary"])
def get_salary_insights():
    """Return salary statistics by experience, company size, remote ratio, and role."""
    df = _require_data(_salaries_df, "Salaries")
    return salary_insights(df)


@app.post("/recommend", response_model=RecommendResponse, tags=["Recommendations"])
def recommend(request: RecommendRequest):
    """
    Given a user's current skills, return the most in-demand missing skills.

    Body
    ----
    skills : comma-separated string of skills the user already has
    top_n  : number of recommendations to return (default 10)
    """
    df = _require_data(_postings_df, "Postings")

    if "skills" not in df.columns:
        raise HTTPException(status_code=503, detail="Skills column not found.")

    # Derive market top skills
    market_top = get_top_skills(df["skills"], top_n=50)["skill"].tolist()

    user_skills = parse_user_skills(request.skills)
    recommendations = recommend_skills(user_skills, market_top, top_n=request.top_n)

    return RecommendResponse(
        user_skills=user_skills,
        recommended_skills=recommendations,
    )


@app.get("/roles", tags=["Jobs"])
def get_top_roles(top_n: int = Query(20, ge=5, le=100)):
    """Return top N most frequent job roles from postings."""
    df = _require_data(_postings_df, "Postings")
    if "job_title" not in df.columns:
        raise HTTPException(status_code=503, detail="job_title column not found.")

    top = (
        df["job_title"]
        .value_counts()
        .nlargest(top_n)
        .reset_index()
        .rename(columns={"index": "job_title", "job_title": "count"})
    )
    # pandas 2.x value_counts returns differently
    top.columns = ["job_title", "count"]
    return top.to_dict(orient="records")

# Run the server
if __name__ == "__main__":
    print("Server started! Go to http://127.0.0.1:8000/docs to see the Swagger UI.")
    uvicorn.run(app, host="127.0.0.1", port=8000)
