"""
skill_extraction.py
-------------------
Multi-domain skill extraction from free-text job descriptions.
Covers Technology, Data Science, Cloud, DevOps, Soft Skills,
Sales, Management, Finance, and more.
"""

import re
from collections import Counter
from typing import List, Dict

import pandas as pd

# ---------------------------------------------------------------------------
# Master skill taxonomy
# ---------------------------------------------------------------------------

SKILL_TAXONOMY: Dict[str, List[str]] = {
    # ── Programming languages ──────────────────────────────────────────────
    "programming": [
        "python", "r", "java", "scala", "c++", "c#", "javascript", "typescript",
        "go", "golang", "rust", "swift", "kotlin", "ruby", "php", "perl",
        "bash", "shell", "powershell", "matlab", "julia",
    ],
    # ── Data & ML ─────────────────────────────────────────────────────────
    "data_ml": [
        "machine learning", "deep learning", "neural network", "nlp",
        "natural language processing", "computer vision", "reinforcement learning",
        "data science", "data analysis", "data engineering", "data pipeline",
        "feature engineering", "model training", "model deployment", "mlops",
        "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
        "xgboost", "lightgbm", "hugging face", "transformers", "bert", "gpt",
        "time series", "forecasting", "anomaly detection", "recommendation system",
        "a/b testing", "statistical modeling", "bayesian",
    ],
    # ── Databases ─────────────────────────────────────────────────────────
    "databases": [
        "sql", "mysql", "postgresql", "sqlite", "oracle", "sql server",
        "mongodb", "cassandra", "redis", "elasticsearch", "dynamodb",
        "neo4j", "snowflake", "bigquery", "redshift", "hive", "presto",
        "dbt", "airflow", "etl", "data warehouse", "data lake",
    ],
    # ── Cloud & infrastructure ────────────────────────────────────────────
    "cloud": [
        "aws", "azure", "gcp", "google cloud", "cloud computing",
        "ec2", "s3", "lambda", "sagemaker", "azure ml",
        "kubernetes", "docker", "terraform", "ansible", "helm",
        "ci/cd", "jenkins", "github actions", "gitlab ci",
    ],
    # ── Visualization & BI ────────────────────────────────────────────────
    "visualization": [
        "tableau", "power bi", "looker", "qlik", "metabase",
        "matplotlib", "seaborn", "plotly", "d3.js", "grafana",
        "excel", "google sheets", "data visualization",
    ],
    # ── Web & APIs ────────────────────────────────────────────────────────
    "web_api": [
        "react", "angular", "vue", "node.js", "django", "flask", "fastapi",
        "rest api", "graphql", "microservices", "html", "css",
        "spring boot", "express", "laravel",
    ],
    # ── Soft skills ───────────────────────────────────────────────────────
    "soft_skills": [
        "communication", "teamwork", "collaboration", "problem solving",
        "critical thinking", "leadership", "time management", "adaptability",
        "creativity", "attention to detail", "presentation", "storytelling",
        "stakeholder management", "cross-functional",
    ],
    # ── Management & strategy ─────────────────────────────────────────────
    "management": [
        "project management", "product management", "agile", "scrum", "kanban",
        "jira", "confluence", "roadmap", "strategic planning", "okr",
        "budgeting", "hiring", "mentoring", "performance management",
    ],
    # ── Sales & marketing ─────────────────────────────────────────────────
    "sales_marketing": [
        "sales", "crm", "salesforce", "hubspot", "marketing", "seo", "sem",
        "google analytics", "digital marketing", "content marketing",
        "email marketing", "lead generation", "customer success",
        "account management", "business development",
    ],
    # ── Finance & accounting ──────────────────────────────────────────────
    "finance": [
        "financial modeling", "accounting", "forecasting", "budgeting",
        "financial analysis", "valuation", "excel", "quickbooks",
        "gaap", "ifrs", "audit", "tax", "risk management",
    ],
    # ── Design & UX ───────────────────────────────────────────────────────
    "design": [
        "ux design", "ui design", "figma", "sketch", "adobe xd",
        "user research", "wireframing", "prototyping", "design thinking",
        "adobe photoshop", "illustrator", "indesign",
    ],
    # ── Security ─────────────────────────────────────────────────────────
    "security": [
        "cybersecurity", "penetration testing", "vulnerability assessment",
        "siem", "soc", "firewall", "encryption", "identity management",
        "compliance", "gdpr", "iso 27001",
    ],
}

# Flat list for fast lookup (lower-cased)
_ALL_SKILLS: List[str] = [
    skill
    for skills in SKILL_TAXONOMY.values()
    for skill in skills
]

# Sort longest first so multi-word phrases match before single words
_ALL_SKILLS_SORTED = sorted(set(_ALL_SKILLS), key=len, reverse=True)


# ---------------------------------------------------------------------------
# Core extraction functions
# ---------------------------------------------------------------------------

def extract_skills_from_text(text: str) -> List[str]:
    """
    Extract skills from a single text string using exact phrase matching.

    Parameters
    ----------
    text : str
        Raw or cleaned job description.

    Returns
    -------
    List[str]
        Unique skills found in the text (preserves taxonomy casing).
    """
    if not isinstance(text, str) or not text.strip():
        return []

    text_lower = text.lower()
    found: List[str] = []

    for skill in _ALL_SKILLS_SORTED:
        # Word-boundary aware match
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.append(skill)
            # Remove matched text to avoid substring double-counts
            text_lower = re.sub(pattern, " ", text_lower)

    return list(dict.fromkeys(found))  # preserve insertion order, deduplicate


def extract_skills_batch(texts: pd.Series) -> pd.Series:
    """
    Apply skill extraction to a pandas Series of texts.

    Parameters
    ----------
    texts : pd.Series
        Series of text strings.

    Returns
    -------
    pd.Series
        Series of lists of extracted skills.
    """
    return texts.apply(extract_skills_from_text)


def get_top_skills(skill_series: pd.Series, top_n: int = 30) -> pd.DataFrame:
    """
    Compute skill frequency across all job postings.

    Parameters
    ----------
    skill_series : pd.Series
        Each element is a list of skills for one posting.
    top_n : int
        Number of top skills to return.

    Returns
    -------
    pd.DataFrame
        Columns: skill, count, percentage
    """
    counter: Counter = Counter()
    total = len(skill_series)

    for skills in skill_series:
        if isinstance(skills, list):
            counter.update(skills)

    top = counter.most_common(top_n)
    df = pd.DataFrame(top, columns=["skill", "count"])
    df["percentage"] = (df["count"] / total * 100).round(2)
    return df


# ---------------------------------------------------------------------------
# Recommendation engine
# ---------------------------------------------------------------------------

def recommend_skills(
    user_skills: List[str],
    top_market_skills: List[str],
    top_n: int = 10,
) -> List[str]:
    """
    Recommend skills the user is missing compared to the market.

    Parameters
    ----------
    user_skills : List[str]
        Skills the user already has (free text, will be normalised).
    top_market_skills : List[str]
        Ordered list of most in-demand skills from the market analysis.
    top_n : int
        Maximum number of recommendations to return.

    Returns
    -------
    List[str]
        Recommended skills ordered by market demand.
    """
    # Normalise user input
    user_lower = {s.strip().lower() for s in user_skills}
    missing = [s for s in top_market_skills if s.lower() not in user_lower]
    return missing[:top_n]


def parse_user_skills(user_input: str) -> List[str]:
    """
    Parse a comma- or newline-separated string of skills into a list.

    Parameters
    ----------
    user_input : str
        Raw user input, e.g. "python, sql, machine learning".

    Returns
    -------
    List[str]
        Cleaned list of skill strings.
    """
    if not user_input:
        return []
    # Split on commas or newlines
    parts = re.split(r"[,\n]+", user_input)
    return [p.strip().lower() for p in parts if p.strip()]


def get_skill_category(skill: str) -> str:
    """Return the taxonomy category for a given skill, or 'other'."""
    skill_lower = skill.lower()
    for category, skills in SKILL_TAXONOMY.items():
        if skill_lower in skills:
            return category
    return "other"
