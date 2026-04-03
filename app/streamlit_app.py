"""
app/streamlit_app.py
--------------------
Streamlit dashboard for the AI Job Market Intelligence System.

Pages
-----
1. 📊 Dashboard        – overview charts
2. 🔍 Job Explorer     – browse/filter job postings
3. 💰 Salary Insights  – salary deep-dive
4. 🎯 Skill Recommender – personalised skill gap analysis
"""

import os
import sys
import json
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Allow imports from project root when running locally
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── Try to import processing modules (may not be available without data) ───
try:
    from processing.merge_data import build_master_df, salary_insights
    from processing.skill_extraction import (
        get_top_skills,
        recommend_skills,
        parse_user_skills,
    )
    from processing.skill_recommendation import recommender, recommend_skills_enhanced
    HAS_LOCAL = True
except ImportError:
    HAS_LOCAL = False

# ── Optionally call the API instead ───────────────────────────────────────
API_BASE = os.getenv("API_BASE", "http://localhost:8000")

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Job Market Intelligence",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card .label { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.1em; }
    .metric-card .value { color: #38bdf8; font-size: 1.8rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }

    .section-header {
        color: #f1f5f9;
        font-size: 1.4rem;
        font-weight: 700;
        border-left: 4px solid #38bdf8;
        padding-left: 0.75rem;
        margin: 1.5rem 0 1rem;
    }

    .skill-badge {
        display: inline-block;
        background: #1e40af22;
        border: 1px solid #3b82f6;
        border-radius: 9999px;
        padding: 0.2rem 0.75rem;
        margin: 0.2rem;
        color: #93c5fd;
        font-size: 0.8rem;
    }

    .stSidebar { background: #0f172a; }
    .stSidebar [data-testid="stMarkdownContainer"] { color: #cbd5e1; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Data loading ──────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading data… this may take a minute the first time.")
def load_data():
    """Load and cache all data."""
    if HAS_LOCAL:
        try:
            sal, post, merged = build_master_df()
            return sal, post, merged
        except FileNotFoundError:
            pass
    # Return empty frames so the UI still renders
    return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()


sal_df, post_df, merged_df = load_data()
DATA_AVAILABLE = not sal_df.empty


# ── Sidebar navigation ────────────────────────────────────────────────────

st.sidebar.image(
    "https://img.icons8.com/fluency/96/000000/artificial-intelligence.png",
    width=60,
)
st.sidebar.title("🤖 AI Job Intel")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["📊 Dashboard", "🔍 Job Explorer", "💰 Salary Insights", "🎯 Skill Recommender"],
)

if not DATA_AVAILABLE:
    st.sidebar.warning(
        "⚠️ Datasets not found.\n\n"
        "Place `salaries.csv` and `postings.csv` in the `data/` folder, then restart."
    )

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<small>Data: ai-jobs.net + LinkedIn 2023–2024<br>Built with FastAPI + Streamlit</small>",
    unsafe_allow_html=True,
)

# ── Helper: no-data placeholder ───────────────────────────────────────────

def no_data_msg():
    st.info(
        "📂 No data available. Add `salaries.csv` and `postings.csv` to the `data/` folder.",
        icon="ℹ️",
    )


# ── PLOTLY theme ──────────────────────────────────────────────────────────

PLOTLY_TEMPLATE = "plotly_dark"
PRIMARY = "#38bdf8"
ACCENT = "#818cf8"
POSITIVE = "#34d399"

# ==========================================================================
# PAGE 1 – Dashboard
# ==========================================================================

if page == "📊 Dashboard":
    st.title("📊 AI Job Market Intelligence Dashboard")
    st.markdown("Real-time insights from 12 000+ salary records and 33 000+ job postings.")

    if not DATA_AVAILABLE:
        no_data_msg()
        st.stop()

    # ── KPI row ──────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    metrics = [
        ("Total Job Postings", f"{len(post_df):,}", col1),
        ("Unique Roles", f"{post_df['job_title'].nunique():,}" if "job_title" in post_df.columns else "N/A", col2),
        ("Salary Records", f"{len(sal_df):,}", col3),
        (
            "Median Salary",
            f"${sal_df['salary_in_usd'].median():,.0f}" if not sal_df.empty else "N/A",
            col4,
        ),
    ]
    for label, value, col in metrics:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="label">{label}</div>'
                f'<div class="value">{value}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")

    # ── Top job roles ─────────────────────────────────────────────────────
    left, right = st.columns(2)

    with left:
        st.markdown('<div class="section-header">Top 15 Job Roles</div>', unsafe_allow_html=True)
        if "job_title" in post_df.columns:
            top_roles = post_df["job_title"].value_counts().nlargest(15).reset_index()
            top_roles.columns = ["Job Title", "Count"]
            fig = px.bar(
                top_roles,
                x="Count",
                y="Job Title",
                orientation="h",
                template=PLOTLY_TEMPLATE,
                color="Count",
                color_continuous_scale="Blues",
            )
            fig.update_layout(
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=0, r=0, t=10, b=0),
                yaxis=dict(autorange="reversed"),
                height=420,
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Top skills ────────────────────────────────────────────────────────
    with right:
        st.markdown('<div class="section-header">Top 15 In-Demand Skills</div>', unsafe_allow_html=True)
        if "skills" in post_df.columns:
            top_skills = get_top_skills(post_df["skills"], top_n=15)
            fig2 = px.bar(
                top_skills,
                x="count",
                y="skill",
                orientation="h",
                template=PLOTLY_TEMPLATE,
                color="count",
                color_continuous_scale="Purples",
            )
            fig2.update_layout(
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=0, r=0, t=10, b=0),
                yaxis=dict(autorange="reversed"),
                height=420,
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── Salary distribution ───────────────────────────────────────────────
    st.markdown('<div class="section-header">Salary Distribution (USD)</div>', unsafe_allow_html=True)
    if not sal_df.empty:
        fig3 = px.histogram(
            sal_df,
            x="salary_in_usd",
            nbins=50,
            template=PLOTLY_TEMPLATE,
            color_discrete_sequence=[PRIMARY],
            labels={"salary_in_usd": "Annual Salary (USD)"},
        )
        fig3.update_layout(margin=dict(t=10), height=300)
        st.plotly_chart(fig3, use_container_width=True)


# ==========================================================================
# PAGE 2 – Job Explorer
# ==========================================================================

elif page == "🔍 Job Explorer":
    st.title("🔍 Job Explorer")
    st.markdown("Browse and filter job postings from the LinkedIn 2023–2024 dataset.")

    if not DATA_AVAILABLE:
        no_data_msg()
        st.stop()

    # ── Filters ───────────────────────────────────────────────────────────
    fcol1, fcol2, fcol3 = st.columns(3)

    with fcol1:
        roles = ["All"] + sorted(post_df["job_title"].dropna().unique().tolist()[:200]) if "job_title" in post_df.columns else ["All"]
        selected_role = st.selectbox("Job Role", roles)

    with fcol2:
        if "location" in post_df.columns:
            locs = ["All"] + sorted(post_df["location"].dropna().unique().tolist()[:200])
            selected_loc = st.selectbox("Location", locs)
        else:
            selected_loc = "All"

    with fcol3:
        search_term = st.text_input("🔍 Keyword search (description)", "")

    # ── Filter dataframe ──────────────────────────────────────────────────
    view = post_df.copy()
    if selected_role != "All":
        view = view[view["job_title"] == selected_role]
    if selected_loc != "All" and "location" in view.columns:
        view = view[view["location"] == selected_loc]
    if search_term:
        view = view[view["description"].str.contains(search_term, case=False, na=False)]

    st.markdown(f"**{len(view):,} postings matched**")

    # ── Table ─────────────────────────────────────────────────────────────
    display_cols = [c for c in ["job_title", "company", "location", "avg_salary_usd"] if c in view.columns]
    st.dataframe(view[display_cols].head(200), use_container_width=True, height=400)

    # ── Location map heatmap ──────────────────────────────────────────────
    if "location" in view.columns:
        st.markdown('<div class="section-header">Job Demand by Location</div>', unsafe_allow_html=True)
        loc_counts = view["location"].value_counts().nlargest(20).reset_index()
        loc_counts.columns = ["Location", "Count"]
        fig = px.bar(
            loc_counts,
            x="Location",
            y="Count",
            template=PLOTLY_TEMPLATE,
            color="Count",
            color_continuous_scale="Teal",
        )
        fig.update_layout(coloraxis_showscale=False, margin=dict(t=10), height=350)
        st.plotly_chart(fig, use_container_width=True)


# ==========================================================================
# PAGE 3 – Salary Insights
# ==========================================================================

elif page == "💰 Salary Insights":
    st.title("💰 Salary Insights")
    st.markdown("Deep-dive into compensation trends across roles, experience levels, and work modes.")

    if not DATA_AVAILABLE:
        no_data_msg()
        st.stop()

    # ── Filters ───────────────────────────────────────────────────────────
    exp_levels = ["All"] + sorted(sal_df["experience_label"].dropna().unique().tolist()) if "experience_label" in sal_df.columns else ["All"]
    sel_exp = st.sidebar.selectbox("Experience Level", exp_levels)
    remote_opts = ["All"] + sorted(sal_df["remote_label"].dropna().unique().tolist()) if "remote_label" in sal_df.columns else ["All"]
    sel_remote = st.sidebar.selectbox("Work Mode", remote_opts)

    filtered_sal = sal_df.copy()
    if sel_exp != "All":
        filtered_sal = filtered_sal[filtered_sal["experience_label"] == sel_exp]
    if sel_remote != "All":
        filtered_sal = filtered_sal[filtered_sal["remote_label"] == sel_remote]

    # ── KPIs ──────────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    for col, label, val in [
        (c1, "Median Salary", f"${filtered_sal['salary_in_usd'].median():,.0f}"),
        (c2, "Mean Salary", f"${filtered_sal['salary_in_usd'].mean():,.0f}"),
        (c3, "Records", f"{len(filtered_sal):,}"),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="label">{label}</div>'
                f'<div class="value">{val}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")

    r1c1, r1c2 = st.columns(2)

    # Salary by experience
    with r1c1:
        st.markdown('<div class="section-header">Salary by Experience Level</div>', unsafe_allow_html=True)
        if "experience_label" in filtered_sal.columns:
            exp_order = ["Entry-level", "Mid-level", "Senior", "Executive"]
            fig = px.box(
                filtered_sal,
                x="experience_label",
                y="salary_in_usd",
                category_orders={"experience_label": exp_order},
                template=PLOTLY_TEMPLATE,
                color="experience_label",
                labels={"salary_in_usd": "Salary (USD)", "experience_label": "Experience"},
            )
            fig.update_layout(showlegend=False, height=380, margin=dict(t=10))
            st.plotly_chart(fig, use_container_width=True)

    # Salary by remote ratio
    with r1c2:
        st.markdown('<div class="section-header">Salary by Work Mode</div>', unsafe_allow_html=True)
        if "remote_label" in filtered_sal.columns:
            fig2 = px.violin(
                filtered_sal,
                x="remote_label",
                y="salary_in_usd",
                template=PLOTLY_TEMPLATE,
                color="remote_label",
                box=True,
                labels={"salary_in_usd": "Salary (USD)", "remote_label": "Work Mode"},
            )
            fig2.update_layout(showlegend=False, height=380, margin=dict(t=10))
            st.plotly_chart(fig2, use_container_width=True)

    # Top paying roles
    st.markdown('<div class="section-header">Top 20 Paying Job Roles (Median)</div>', unsafe_allow_html=True)
    top_pay = (
        filtered_sal.groupby("job_title")["salary_in_usd"]
        .median()
        .nlargest(20)
        .reset_index()
        .rename(columns={"salary_in_usd": "Median Salary"})
    )
    fig3 = px.bar(
        top_pay,
        x="Median Salary",
        y="job_title",
        orientation="h",
        template=PLOTLY_TEMPLATE,
        color="Median Salary",
        color_continuous_scale="Viridis",
        labels={"job_title": "Job Title"},
    )
    fig3.update_layout(
        yaxis=dict(autorange="reversed"),
        coloraxis_showscale=False,
        height=500,
        margin=dict(t=10),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Salary trend by year (if work_year column exists)
    if "work_year" in filtered_sal.columns:
        st.markdown('<div class="section-header">Median Salary Trend by Year</div>', unsafe_allow_html=True)
        trend = (
            filtered_sal.groupby("work_year")["salary_in_usd"]
            .median()
            .reset_index()
            .rename(columns={"salary_in_usd": "Median Salary"})
        )
        fig4 = px.line(
            trend,
            x="work_year",
            y="Median Salary",
            template=PLOTLY_TEMPLATE,
            markers=True,
            color_discrete_sequence=[POSITIVE],
        )
        fig4.update_layout(height=300, margin=dict(t=10))
        st.plotly_chart(fig4, use_container_width=True)


# ==========================================================================
# PAGE 4 – Skill Recommender
# ==========================================================================

elif page == "🎯 Skill Recommender":
    st.title("🎯 Skill Recommender")
    st.markdown(
        "Enter the skills you currently have and we'll surface the highest-demand skills "
        "you should add to your profile."
    )

    user_input = st.text_area(
        "Your current skills (comma-separated)",
        placeholder="e.g. python, sql, pandas, communication",
        height=100,
    )

    top_n = st.slider("How many recommendations?", min_value=3, max_value=20, value=10)
    btn = st.button("🚀 Get Recommendations", type="primary")

    if btn:
        if not DATA_AVAILABLE:
            no_data_msg()
            st.stop()

        if not user_input.strip():
            st.warning("Please enter at least one skill.")
            st.stop()

        user_skills = parse_user_skills(user_input)

        # Use enhanced recommender data (includes predicted job and missing skills)
        enhanced = recommend_skills_enhanced(user_skills, user_input, post_df, sal_df, top_n=top_n)
        recs = [i["skill"] for i in enhanced.get("recommendations", [])]

        # Job recommendations based on provided skills
        job_recs = recommender.get_jobs_for_skills(user_skills, post_df, top_n=10)

        st.markdown("---")
        lcol, rcol = st.columns(2)

        with lcol:
            st.markdown("#### ✅ Your Skills")
            badges = " ".join(f'<span class="skill-badge">{s}</span>' for s in user_skills)
            st.markdown(badges, unsafe_allow_html=True)

            st.markdown("#### 🎯 Predicted Best-Fit Job")
            st.write(f"**{enhanced.get('predicted_job','Unknown')}** (confidence {enhanced.get('prediction_confidence',0):.2f})")

        with rcol:
            st.markdown("#### 🔥 Recommended Skills to Learn")
            if recs:
                badges2 = " ".join(f'<span class="skill-badge" style="border-color:#f59e0b;color:#fcd34d;">{s}</span>' for s in recs)
                st.markdown(badges2, unsafe_allow_html=True)
            else:
                st.success("🎉 Great — you already have all the top market skills!")

        # Job recommendations panel
        st.markdown("---")
        st.markdown("#### 🧩 Recommended Jobs for Your Skills")
        if job_recs:
            job_table = pd.DataFrame(job_recs)
            st.dataframe(job_table.rename(columns={"job_title": "Job Title", "postings_count": "Job Postings with Skill Match", "total_skill_matches": "Total Matched Skills", "match_score": "Match Score"}), height=280)
        else:
            st.info("No job roles found that match your current skill set. Try broader skills or add related skills.")

        # Bar chart of recommendations ranked by market demand
        if recs and "skills" in post_df.columns:
            st.markdown('<div class="section-header">Market Demand for Recommended Skills</div>', unsafe_allow_html=True)
            all_top = get_top_skills(post_df["skills"], top_n=50)
            rec_demand = all_top[all_top["skill"].isin(recs)].head(top_n)

            if not rec_demand.empty:
                fig = px.bar(
                    rec_demand,
                    x="skill",
                    y="count",
                    template=PLOTLY_TEMPLATE,
                    color="count",
                    color_continuous_scale="Oranges",
                    labels={"skill": "Skill", "count": "Job Postings Mentioning Skill"},
                )
                fig.update_layout(coloraxis_showscale=False, height=350, margin=dict(t=10))
                st.plotly_chart(fig, use_container_width=True)

        # Skill gap summary
        st.markdown("---")
        market_top = all_top["skill"].tolist() if "all_top" in locals() else (get_top_skills(post_df["skills"], top_n=50)["skill"].tolist() if "skills" in post_df.columns else [])
        total_market = len(market_top)
        user_coverage = len([s for s in user_skills if s in market_top])
        pct = round(user_coverage / total_market * 100, 1) if total_market else 0

        st.markdown(
            f"**Skill market coverage:** You have **{user_coverage}** of the top **{total_market}** "
            f"in-demand skills — that's **{pct}%**. Focus on the recommended skills above to increase your marketability."
        )

        # Gauge chart
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=pct,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Market Skill Coverage %", "font": {"color": "#94a3b8"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#334155"},
                    "bar": {"color": PRIMARY},
                    "bgcolor": "#1e293b",
                    "steps": [
                        {"range": [0, 33], "color": "#7f1d1d"},
                        {"range": [33, 66], "color": "#78350f"},
                        {"range": [66, 100], "color": "#14532d"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(
            template=PLOTLY_TEMPLATE,
            height=280,
            margin=dict(t=30, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
