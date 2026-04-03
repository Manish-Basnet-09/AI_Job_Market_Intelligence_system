"""
Advanced skill recommendation system using ML models.
AI Job Market Intelligence System
"""

import os
import sys

# Ensure the project root is on sys.path so package imports work when scripts are
# executed from within the processing folder.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import json
import joblib
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import Counter

from processing.skill_extraction import (
    get_top_skills,
    parse_user_skills,
    get_skill_category,
    SKILL_TAXONOMY
)


class SkillRecommender:
    """Advanced skill recommender using ML models and market analysis."""

    def __init__(self, model_path: str = "models/model.pkl",
                 vectorizer_path: str = "models/vectorizer.pkl",
                 classes_path: str = "models/classes.json"):
        """Initialize the recommender with trained models."""
        self.model = None
        self.vectorizer = None
        self.classes = None

        # Load models if they exist
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
        if os.path.exists(vectorizer_path):
            self.vectorizer = joblib.load(vectorizer_path)
        if os.path.exists(classes_path):
            with open(classes_path, 'r') as f:
                self.classes = json.load(f)

    def predict_job_title(self, description: str) -> Tuple[str, float]:
        """Predict job title from a description using the ML model."""
        if not all([self.model, self.vectorizer, self.classes]):
            return "Unknown", 0.0

        # Clean and vectorize the description
        from processing.preprocess import clean_text
        clean_desc = clean_text(description)

        # Transform and predict
        X = self.vectorizer.transform([clean_desc])
        pred_idx = self.model.predict(X)[0]
        confidence = self.model.predict_proba(X).max()

        # Convert index back to class label
        pred_class = self.classes[pred_idx] if isinstance(pred_idx, int) else pred_idx

        return pred_class, confidence

    def get_job_specific_skills(self, job_title: str, postings_df: pd.DataFrame,
                               top_n: int = 20) -> List[str]:
        """Get skills most associated with a specific job title."""
        if "job_title" not in postings_df.columns or "skills" not in postings_df.columns:
            return []

        # Filter postings for this job title
        job_postings = postings_df[postings_df["job_title"].str.lower() == job_title.lower()]

        if job_postings.empty:
            return []

        # Count skill frequencies for this job
        skill_counts = Counter()
        for skills_list in job_postings["skills"]:
            if isinstance(skills_list, list):
                skill_counts.update(skills_list)

        # Return top skills
        return [skill for skill, _ in skill_counts.most_common(top_n)]

    def get_career_path_recommendations(self, current_skills: List[str],
                                       target_job: str, postings_df: pd.DataFrame,
                                       salaries_df: pd.DataFrame) -> Dict:
        """Generate career path recommendations."""
        target_skills = self.get_job_specific_skills(target_job, postings_df)

        # Find missing skills
        current_lower = {s.lower() for s in current_skills}
        missing_skills = [s for s in target_skills if s.lower() not in current_lower]

        # Get salary info for target job
        salary_info = {}
        if not salaries_df.empty and "job_title" in salaries_df.columns:
            job_salaries = salaries_df[salaries_df["job_title"].str.lower() == target_job.lower()]
            if not job_salaries.empty:
                salary_info = {
                    "median_salary": job_salaries["salary_in_usd"].median(),
                    "avg_salary": job_salaries["salary_in_usd"].mean(),
                    "salary_count": len(job_salaries)
                }

        return {
            "target_job": target_job,
            "missing_skills": missing_skills[:10],  # Top 10 missing skills
            "current_match_percentage": len(target_skills) - len(missing_skills) / max(len(target_skills), 1) * 100,
            "salary_info": salary_info,
            "skill_categories_needed": list(set(get_skill_category(s) for s in missing_skills if get_skill_category(s) != "other"))
        }

    def get_personalized_recommendations(self, user_skills: List[str],
                                       user_description: str,
                                       postings_df: pd.DataFrame,
                                       salaries_df: pd.DataFrame,
                                       top_n: int = 10) -> Dict:
        """Generate personalized skill recommendations based on user's profile."""

        # Predict user's target job from their description
        predicted_job, confidence = self.predict_job_title(user_description)

        # Get market-wide top skills
        market_top = get_top_skills(postings_df["skills"], top_n=50)["skill"].tolist() if "skills" in postings_df.columns else []

        # Get job-specific skills
        job_specific = self.get_job_specific_skills(predicted_job, postings_df)

        # Find missing skills
        user_lower = {s.lower() for s in user_skills}
        missing_market = [s for s in market_top if s.lower() not in user_lower]
        missing_job = [s for s in job_specific if s.lower() not in user_lower]

        # Prioritize job-specific skills, then market skills
        recommendations = missing_job + [s for s in missing_market if s not in missing_job]

        # Add skill difficulty levels (rough estimate based on category)
        skill_difficulty = {
            "beginner": ["python", "sql", "excel", "communication", "problem solving"],
            "intermediate": ["pandas", "scikit-learn", "tensorflow", "aws", "docker"],
            "advanced": ["kubernetes", "mlops", "reinforcement learning", "distributed systems"]
        }

        def get_difficulty(skill: str) -> str:
            skill_lower = skill.lower()
            for level, skills in skill_difficulty.items():
                if skill_lower in skills:
                    return level
            return "intermediate"  # default

        enhanced_recs = [{
            "skill": skill,
            "category": get_skill_category(skill),
            "difficulty": get_difficulty(skill),
            "source": "job_specific" if skill in missing_job else "market_demand"
        } for skill in recommendations[:top_n]]

        return {
            "predicted_job": predicted_job,
            "prediction_confidence": confidence,
            "recommendations": enhanced_recs,
            "career_path": self.get_career_path_recommendations(user_skills, predicted_job, postings_df, salaries_df)
        }

    def get_jobs_for_skills(self, user_skills: List[str], postings_df: pd.DataFrame,
                            top_n: int = 10) -> List[Dict[str, object]]:
        """Recommend jobs matching user-provided skills."""
        if "skills" not in postings_df.columns or "job_title" not in postings_df.columns:
            return []

        user_lower = {s.strip().lower() for s in user_skills if s and isinstance(s, str)}
        if not user_lower:
            return []

        # Calculate matches per posting
        def count_matches(skills_list):
            if isinstance(skills_list, list):
                return sum(1 for s in skills_list if s.strip().lower() in user_lower)
            return 0

        matches = postings_df.copy()
        matches["match_count"] = matches["skills"].apply(count_matches)
        matches = matches[matches["match_count"] > 0]

        if matches.empty:
            return []

        # Aggregate by job title and score by total matched skills and occurrences
        agg = (
            matches.groupby("job_title")
            .agg(
                postings_count=("match_count", "count"),
                total_skill_matches=("match_count", "sum"),
            )
            .reset_index()
        )

        agg["match_score"] = agg["total_skill_matches"] / agg["postings_count"]
        agg = agg.sort_values(["match_score", "postings_count"], ascending=False).head(top_n)

        return agg.to_dict(orient="records")


# Global recommender instance
recommender = SkillRecommender()


def recommend_skills_enhanced(
    user_skills: List[str],
    user_description: str,
    postings_df: pd.DataFrame,
    salaries_df: pd.DataFrame,
    top_n: int = 10
) -> Dict:
    """
    Enhanced skill recommendation using ML models.

    Parameters
    ----------
    user_skills : List[str]
        Skills the user currently has.
    user_description : str
        User's career description/goals.
    postings_df : pd.DataFrame
        Job postings dataframe with skills column.
    salaries_df : pd.DataFrame
        Salaries dataframe.
    top_n : int
        Number of recommendations to return.

    Returns
    -------
    Dict
        Enhanced recommendations with job predictions and career insights.
    """
    return recommender.get_personalized_recommendations(
        user_skills, user_description, postings_df, salaries_df, top_n
    )


# Backward compatibility - keep the old function for now
def recommend_skills(
    user_skills: List[str],
    top_market_skills: List[str],
    top_n: int = 10,
) -> List[str]:
    """Legacy function for backward compatibility."""
    user_lower = {s.strip().lower() for s in user_skills}
    missing = [s for s in top_market_skills if s.lower() not in user_lower]
    return missing[:top_n]