"""
preprocess.py
-------------
Reusable data cleaning and preprocessing functions for the
AI Job Market Intelligence System.
"""

import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (safe to call multiple times)
for pkg in ["stopwords", "punkt", "wordnet", "omw-1.4"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Salary dataset helpers
# ---------------------------------------------------------------------------

EXPERIENCE_MAP = {
    "EN": "Entry-level",
    "MI": "Mid-level",
    "SE": "Senior",
    "EX": "Executive",
}

COMPANY_SIZE_MAP = {
    "S": "Small",
    "M": "Medium",
    "L": "Large",
}


def load_salaries(path: str = "data/salaries.csv") -> pd.DataFrame:
    """Load and return the raw salaries CSV."""
    return pd.read_csv(path)


def clean_salaries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the salaries dataset.

    Steps
    -----
    1. Drop duplicates
    2. Drop rows with null salary
    3. Ensure salary_in_usd is numeric
    4. Decode experience_level and company_size codes
    5. Normalise job_title casing
    6. Add remote_label column

    Parameters
    ----------
    df : pd.DataFrame
        Raw salaries dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df = df.copy()

    # 1. Duplicates
    df.drop_duplicates(inplace=True)

    # 2. Drop rows missing the target salary column
    df.dropna(subset=["salary_in_usd"], inplace=True)

    # 3. Numeric salary
    df["salary_in_usd"] = pd.to_numeric(df["salary_in_usd"], errors="coerce")
    df.dropna(subset=["salary_in_usd"], inplace=True)

    # 4. Decode codes
    df["experience_label"] = df["experience_level"].map(EXPERIENCE_MAP).fillna(df["experience_level"])
    df["company_size_label"] = df["company_size"].map(COMPANY_SIZE_MAP).fillna(df["company_size"])

    # 5. Normalise job_title
    df["job_title"] = df["job_title"].str.strip().str.title()

    # 6. Remote label
    remote_map = {0: "On-site", 50: "Hybrid", 100: "Remote"}
    df["remote_label"] = df["remote_ratio"].map(remote_map).fillna("Unknown")

    # Reset index
    df.reset_index(drop=True, inplace=True)
    return df


# ---------------------------------------------------------------------------
# Job postings dataset helpers
# ---------------------------------------------------------------------------

def load_postings(path: str = "data/postings.csv") -> pd.DataFrame:
    """Load and return the raw job postings CSV."""
    # LinkedIn postings can be large; load with low_memory=False
    try:
        return pd.read_csv(path, encoding='utf-8', low_memory=False)
    except UnicodeDecodeError:
        try:
            return pd.read_csv(path, encoding='latin1', low_memory=False)
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding='cp1252', low_memory=False)


def clean_postings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the LinkedIn job postings dataset.

    Steps
    -----
    1. Keep only relevant columns if they exist
    2. Drop duplicates
    3. Drop rows without a description
    4. Normalise title casing
    5. Clean description text

    Parameters
    ----------
    df : pd.DataFrame
        Raw postings dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df = df.copy()

    # 1. Standardise column names (LinkedIn CSV may vary)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Map common column name variants
    rename_map = {
        "title": "job_title",
        "name": "job_title",
        "description": "description",
        "job_description": "description",
        "company_name": "company",
        "company": "company",
        "location": "location",
        "job_location": "location",
    }
    for old, new in rename_map.items():
        if old in df.columns and new not in df.columns:
            df.rename(columns={old: new}, inplace=True)

    keep = [c for c in ["job_title", "description", "company", "location"] if c in df.columns]
    df = df[keep].copy()

    # 2. Duplicates
    df.drop_duplicates(inplace=True)

    # 3. Need description
    if "description" in df.columns:
        df.dropna(subset=["description"], inplace=True)
        df = df[df["description"].str.strip().str.len() > 20]

    # 4. Normalise job_title
    if "job_title" in df.columns:
        df["job_title"] = df["job_title"].str.strip().str.title()

    # 5. Clean description
    if "description" in df.columns:
        df["description_clean"] = df["description"].apply(clean_text)

    df.reset_index(drop=True, inplace=True)
    return df


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Lowercase, remove HTML/punctuation, tokenise, remove stop-words,
    and lemmatise a string.

    Parameters
    ----------
    text : str
        Raw text (e.g. job description).

    Returns
    -------
    str
        Cleaned, lemmatised text.
    """
    if not isinstance(text, str):
        return ""

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Lower
    text = text.lower()
    # Keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenise, remove stopwords, lemmatise
    tokens = word_tokenize(text)
    tokens = [
        _lemmatizer.lemmatize(t)
        for t in tokens
        if t not in _stop_words and len(t) > 2
    ]
    return " ".join(tokens)


def normalize_job_title(title: str) -> str:
    """
    Lightly normalise a job title string.

    Parameters
    ----------
    title : str
        Raw job title.

    Returns
    -------
    str
        Title-cased, stripped job title.
    """
    if not isinstance(title, str):
        return ""
    return title.strip().title()
