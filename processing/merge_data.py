"""
merge_data.py
-------------
Functions to merge the salaries and postings datasets into a unified
analytical DataFrame.
"""

import os
import sys

# Ensure the project root is on sys.path so package imports work when running
# scripts from inside the processing folder directly.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")
import pandas as pd

from processing.preprocess import clean_salaries, clean_postings, load_salaries, load_postings
from processing.skill_extraction import extract_skills_batch


# ---------------------------------------------------------------------------
# Merge helpers
# ---------------------------------------------------------------------------

def load_and_clean_all(
    salaries_path: str = os.path.join(DATA_DIR, "salaries.csv"),
    postings_path: str = os.path.join(DATA_DIR, "postings.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and clean both datasets.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (clean_salaries_df, clean_postings_df)
    """
    sal = clean_salaries(load_salaries(salaries_path))
    post = clean_postings(load_postings(postings_path))
    return sal, post


def enrich_postings(postings_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add extracted skill lists to the postings DataFrame.

    Parameters
    ----------
    postings_df : pd.DataFrame
        Cleaned postings dataframe with a 'description' column.

    Returns
    -------
    pd.DataFrame
        Postings dataframe with an additional 'skills' column.
    """
    df = postings_df.copy()
    if "description" in df.columns:
        df["skills"] = extract_skills_batch(df["description"])
    else:
        df["skills"] = [[] for _ in range(len(df))]
    return df


def merge_on_title(
    salaries_df: pd.DataFrame,
    postings_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge salaries and postings on normalised job title.

    The merge is a LEFT join from postings to average salary data so every
    posting is retained.  A 'avg_salary_usd' column is added from the
    salary aggregation.

    Parameters
    ----------
    salaries_df : pd.DataFrame
        Cleaned salaries dataframe.
    postings_df : pd.DataFrame
        Enriched postings dataframe.

    Returns
    -------
    pd.DataFrame
        Merged dataframe.
    """
    # Aggregate salary stats per job_title
    sal_agg = (
        salaries_df.groupby("job_title")["salary_in_usd"]
        .agg(avg_salary_usd="mean", median_salary_usd="median", salary_count="count")
        .reset_index()
    )

    merged = postings_df.merge(sal_agg, on="job_title", how="left")
    merged["avg_salary_usd"] = merged["avg_salary_usd"].round(0)
    merged["median_salary_usd"] = merged["median_salary_usd"].round(0)
    return merged


def build_master_df(
     salaries_path: str = os.path.join(DATA_DIR, "salaries.csv"),
    postings_path: str = os.path.join(DATA_DIR, "postings.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full pipeline: load → clean → enrich → merge.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (salaries_df, postings_df, merged_df)
    """
    import os
    
    # Try to load pre-processed postings with skills already extracted
    postings_with_skills_path = os.path.join(DATA_DIR, "postings_with_skills.csv")
    if os.path.exists(postings_with_skills_path):
        sal = clean_salaries(load_salaries(salaries_path))
        post = pd.read_csv(postings_with_skills_path)
        # Parse skills column from JSON string if needed
        if "skills" in post.columns and isinstance(post["skills"].iloc[0], str):
            import json
            post["skills"] = post["skills"].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
    else:
        sal, post = load_and_clean_all(salaries_path, postings_path)
        post = enrich_postings(post)
    
    merged = merge_on_title(sal, post)
    return sal, post, merged


# ---------------------------------------------------------------------------
# Summary helpers used by the API
# ---------------------------------------------------------------------------

def salary_insights(salaries_df: pd.DataFrame) -> dict:
    """
    Return a dict of high-level salary insights.

    Parameters
    ----------
    salaries_df : pd.DataFrame
        Cleaned salaries dataframe.

    Returns
    -------
    dict
        Keys: overall_stats, by_experience, by_company_size,
              by_remote, top_paying_roles
    """
    overall = salaries_df["salary_in_usd"].describe().round(0).to_dict()

    by_exp = (
        salaries_df.groupby("experience_label")["salary_in_usd"]
        .median()
        .round(0)
        .to_dict()
    )

    by_size = (
        salaries_df.groupby("company_size_label")["salary_in_usd"]
        .median()
        .round(0)
        .to_dict()
    )

    by_remote = (
        salaries_df.groupby("remote_label")["salary_in_usd"]
        .median()
        .round(0)
        .to_dict()
    )

    top_roles = (
        salaries_df.groupby("job_title")["salary_in_usd"]
        .median()
        .nlargest(10)
        .round(0)
        .to_dict()
    )

    return {
        "overall_stats": overall,
        "by_experience": by_exp,
        "by_company_size": by_size,
        "by_remote": by_remote,
        "top_paying_roles": top_roles,
    }
