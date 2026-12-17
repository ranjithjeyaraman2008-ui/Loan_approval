"""
app.py
------
Streamlit dashboard for the AI-Based Loan Approval Prediction System.

Pages (chosen from the sidebar):
    1. Home                    - title, introduction, objective, dataset overview
    2. Dataset Analysis        - dataset preview, missing values, cleaning, statistics
    3. Machine Learning Models - KNN, Naive Bayes, FP-Growth, Linear Regression results
    4. Loan Prediction         - applicant form + predictions + model comparison
    5. Analytics Dashboard     - approval statistics, income analysis, evaluation charts

Run with:
    streamlit run app.py
"""

import textwrap

import matplotlib
matplotlib.use("Agg")  # render charts to images; works without a display

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import streamlit as st

from data_preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    clean_data,
    create_applicant_dataframe,
    filter_applicants,
    get_fill_values,
    load_data,
    prepare_display_data,
    sort_applicants,
    split_data,
)
from fp_growth import (
    build_applicant_items,
    build_recommendations,
    friendly_item,
    get_relevant_rules,
    get_top_rules,
    mine_rules_from_training_data,
)
from knn import load_knn_model, predict_knn
from linear_regression import (
    get_linear_terms,
    load_linear_regression_model,
    predict_linear_regression,
)
from model_comparison import (
    CLASSIFICATION_MODEL_NAMES,
    KNN_DISPLAY_NAME,
    NAIVE_BAYES_VARIANTS,
    evaluate_saved_models,
    models_available,
)
from naive_bayes import load_naive_bayes_bundle, predict_naive_bayes


# ---------------------------------------------------------------------------
# 1. Page setup and visual theme
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="LoanIQ | Loan Approval Prediction System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Consistent colors used by charts and HTML cards.
NAVY = "#0B2545"
BLUE = "#13315C"
TEAL = "#0F766E"
GREEN = "#2A9D8F"
GOLD = "#D98E04"
CORAL = "#E76F51"
SLATE = "#64748B"
GRID = "#DCE5EF"

APPROVED_COLOR = GREEN
REJECTED_COLOR = CORAL

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelsize": 10,
        "axes.labelcolor": "#334155",
        "text.color": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "axes.edgecolor": "#CBD5E1",
        "figure.facecolor": "white",
        "axes.unicode_minus": False,
    }
)


def inject_custom_css():
    """Apply the dashboard's custom styling."""
    st.markdown(
        """
<style>
:root {
  --navy: #0B2545;
  --teal: #0F766E;
  --green: #2A9D8F;
  --gold: #D98E04;
  --coral: #E76F51;
  --ink: #1E293B;
  --muted: #64748B;
  --line: #E2E8F0;
}
html, body, [class*="css"] {
  font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
}
.stApp {
  background:
    radial-gradient(circle at 8% 0%, rgba(42, 157, 143, 0.10) 0%, transparent 30%),
    linear-gradient(180deg, #F7FAFC 0%, #EEF3F8 100%);
}
.block-container {
  padding-top: 1.9rem;
  padding-bottom: 2.2rem;
  max-width: 1420px;
}
[data-testid="stHeader"] {
  background: rgba(247, 250, 252, 0.72);
  backdrop-filter: blur(6px);
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #071A33 0%, #0B2545 55%, #0D3B46 100%);
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"] > div:first-child {
  padding: 1.15rem 0.95rem 1.5rem;
}
.sidebar-brand {
  display: flex; align-items: center; gap: 12px; padding: 4px 4px 16px;
}
.brand-mark {
  width: 44px; height: 44px; border-radius: 12px; flex-shrink: 0;
  background: linear-gradient(135deg, #2A9D8F, #99F6E4);
  display: flex; align-items: center; justify-content: center;
  color: #06202A; font-weight: 800; font-size: 13px; letter-spacing: .5px;
}
.brand-name { color: #F8FAFC; font-size: 1.3rem; font-weight: 750; line-height: 1.05; }
.brand-tag {
  color: #94A3B8; font-size: .67rem; letter-spacing: .11em;
  text-transform: uppercase; margin-top: 4px;
}
.nav-label {
  color: #7DD3FC; font-size: .67rem; font-weight: 700;
  letter-spacing: .15em; margin: 12px 6px 9px;
}
[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] { gap: 6px; }
[data-testid="stSidebar"] .stRadio label {
  background: rgba(255, 255, 255, 0.045);
  border: 1px solid rgba(255, 255, 255, 0.075);
  border-radius: 10px; padding: 9px 11px; margin: 0; width: 100%;
  transition: background .15s ease, border-color .15s ease;
}
[data-testid="stSidebar"] .stRadio label:hover {
  background: rgba(255, 255, 255, 0.10);
  border-color: rgba(255, 255, 255, 0.18);
}
[data-testid="stSidebar"] .stRadio label p {
  color: #E2E8F0; font-weight: 500; font-size: .92rem;
}
[data-testid="stSidebar"] .stRadio label:has(input:checked) {
  background: linear-gradient(90deg, rgba(42, 157, 143, 0.36), rgba(19, 49, 92, 0.42));
  border-color: rgba(94, 234, 212, 0.58);
  box-shadow: inset 3px 0 0 #5EEAD4;
}
[data-testid="stSidebar"] .stRadio label:has(input:checked) p {
  color: #FFFFFF; font-weight: 650;
}
.sidebar-note {
  background: rgba(255, 255, 255, 0.055);
  border: 1px solid rgba(255, 255, 255, 0.095);
  border-radius: 12px; padding: 12px 13px; margin-top: 8px;
}
.sidebar-note .note-title {
  color: #99F6E4; font-size: .7rem; letter-spacing: .11em;
  font-weight: 700; text-transform: uppercase; margin-bottom: 6px;
}
.sidebar-note .note-text { color: #CBD5E1; font-size: .81rem; line-height: 1.55; }
.sidebar-foot {
  color: #94A3B8; font-size: .73rem; line-height: 1.55;
  margin-top: 14px; padding: 0 4px;
}
[data-testid="stSidebar"] hr {
  border-color: rgba(255, 255, 255, 0.10); margin: 16px 0;
}

/* Hero banner (Home page) */
.hero {
  position: relative; overflow: hidden; border-radius: 22px;
  padding: 2.5rem 2.7rem 2.3rem;
  background:
    radial-gradient(circle at 88% 14%, rgba(94, 234, 212, 0.28), transparent 34%),
    radial-gradient(circle at 78% 96%, rgba(217, 142, 4, 0.22), transparent 36%),
    linear-gradient(125deg, #081C36 0%, #0B2545 48%, #0F5F63 100%);
  box-shadow: 0 18px 44px rgba(8, 28, 54, 0.24);
  margin-bottom: 1.35rem;
}
.hero-eyebrow {
  color: #99F6E4; letter-spacing: .16em; font-size: .73rem;
  font-weight: 700; margin-bottom: 12px;
}
.hero-title {
  color: #FFFFFF; font-size: 2.7rem; line-height: 1.08;
  font-weight: 800; letter-spacing: -.02em; margin: 0 0 14px;
}
.hero-title span { color: #99F6E4; }
.hero-sub {
  color: #D7E3F0; font-size: 1.01rem; line-height: 1.65;
  max-width: 880px; margin: 0 0 20px;
}
.pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
  display: inline-block; padding: 6px 12px; border-radius: 999px;
  border: 1px solid rgba(153, 246, 228, 0.28);
  background: rgba(255, 255, 255, 0.075);
  color: #E6FFFA; font-size: .79rem; font-weight: 600;
}

/* Page headers */
.page-head { display: flex; align-items: center; gap: 16px; margin: 2px 0 20px; }
.page-icon {
  width: 52px; height: 52px; border-radius: 14px; flex-shrink: 0;
  background: linear-gradient(135deg, #0B2545, #0F766E); color: #fff;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.45rem; box-shadow: 0 8px 18px rgba(11, 37, 69, 0.20);
}
.page-title {
  font-size: 2rem; font-weight: 800; color: #0B2545;
  margin: 0; line-height: 1.15; letter-spacing: -.02em;
}
.page-sub { color: #64748B; font-size: .95rem; margin: 5px 0 0; line-height: 1.5; }

/* Section headings */
.section-heading { display: flex; align-items: center; gap: 10px; margin: 26px 0 6px; }
.section-bar {
  width: 5px; height: 24px; border-radius: 99px;
  background: linear-gradient(180deg, #2A9D8F, #0F766E);
}
.section-title {
  font-size: 1.27rem; font-weight: 750; color: #0B2545;
  margin: 0; letter-spacing: -.01em;
}
.section-sub {
  color: #64748B; font-size: .89rem; line-height: 1.55;
  margin: 1px 0 12px 15px;
}

/* Generic cards */
.info-card {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px;
  padding: 1.2rem 1.3rem; box-shadow: 0 6px 18px rgba(15, 23, 42, 0.045);
  height: 100%;
}
.info-card h3 { color: #0B2545; font-size: 1.02rem; margin: 0 0 8px; font-weight: 750; }
.info-card p, .info-card li { color: #475569; font-size: .91rem; line-height: 1.65; }
.info-card p:last-child { margin-bottom: 0; }
.info-card ul { margin: 6px 0 0; padding-left: 1.15rem; }
.info-card li { margin-bottom: 5px; }
.kicker {
  color: #0F766E; font-weight: 750; font-size: .7rem;
  letter-spacing: .12em; text-transform: uppercase; margin-bottom: 8px;
}
.accent-teal { border-top: 4px solid #2A9D8F; }
.accent-gold { border-top: 4px solid #D98E04; }
.accent-navy { border-top: 4px solid #13315C; }
.accent-coral { border-top: 4px solid #E76F51; }

.data-list { display: flex; flex-direction: column; margin-top: 4px; }
.data-row {
  display: flex; justify-content: space-between; gap: 14px;
  padding: 8px 0; border-bottom: 1px dashed #E2E8F0; font-size: .87rem;
}
.data-row:last-child { border-bottom: none; }
.data-key { color: #64748B; font-weight: 500; }
.data-val { color: #0B2545; font-weight: 650; text-align: right; }

.algo-card {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 4px solid #2A9D8F;
  border-radius: 16px; padding: 1.05rem 1.1rem;
  box-shadow: 0 6px 18px rgba(15, 23, 42, 0.045); height: 100%;
}
.algo-tag {
  display: inline-block; padding: 3px 8px; border-radius: 6px;
  font-size: .65rem; font-weight: 750; letter-spacing: .09em;
  text-transform: uppercase; margin-bottom: 9px;
  background: #EAF6F4; color: #0F5F58;
}
.algo-title { color: #0B2545; font-weight: 750; font-size: 1.02rem; margin-bottom: 7px; }
.algo-text { color: #475569; font-size: .86rem; line-height: 1.62; }
.algo-foot {
  color: #0F766E; font-size: .76rem; font-weight: 700;
  margin-top: 10px; padding-top: 9px; border-top: 1px dashed #DCE5EF;
}

.steps-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 12px; margin-top: 8px;
}
.step-card {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
  padding: 15px 15px 14px; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.035);
}
.step-num {
  width: 28px; height: 28px; border-radius: 8px; background: #E6F4F1;
  color: #0F766E; display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: .8rem; margin-bottom: 10px;
}
.step-title { color: #0B2545; font-weight: 750; font-size: .9rem; margin-bottom: 5px; }
.step-text { color: #64748B; font-size: .81rem; line-height: 1.55; }

/* Callouts */
.callout {
  background: #F0F9F7; border: 1px solid #C7E9E3; border-left: 5px solid #2A9D8F;
  border-radius: 12px; padding: 12px 15px; color: #284B47;
  font-size: .9rem; line-height: 1.6; margin: 8px 0 12px;
}
.callout.warn {
  background: #FFF8EC; border-color: #F5D9A8; border-left-color: #D98E04; color: #6B4A11;
}
.callout.info {
  background: #F3F7FC; border-color: #D6E3F1; border-left-color: #13315C; color: #29425F;
}
.callout.danger {
  background: #FFF3EF; border-color: #F6CFC3; border-left-color: #E76F51; color: #7C2D1A;
}

/* Prediction result cards */
.result-card {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 6px solid #94A3B8;
  border-radius: 16px; padding: 1.12rem 1.22rem;
  box-shadow: 0 8px 22px rgba(15, 23, 42, 0.055); height: 100%;
}
.result-card.approved {
  border-left-color: #2A9D8F;
  background: linear-gradient(135deg, #FFFFFF 0%, #F0FAF7 100%);
}
.result-card.rejected {
  border-left-color: #E76F51;
  background: linear-gradient(135deg, #FFFFFF 0%, #FFF5F1 100%);
}
.result-card.neutral {
  border-left-color: #0F766E;
  background: linear-gradient(135deg, #FFFFFF 0%, #F3F8FC 100%);
}
.result-card.is-selected {
  box-shadow: 0 0 0 2px rgba(217, 142, 4, 0.55), 0 8px 22px rgba(15, 23, 42, 0.06);
}
.result-top {
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 10px; margin-bottom: 10px;
}
.result-kicker {
  color: #64748B; font-size: .69rem; font-weight: 750;
  letter-spacing: .1em; text-transform: uppercase;
}
.result-model { color: #0B2545; font-size: 1.03rem; font-weight: 750; margin-top: 2px; }
.badge {
  display: inline-block; padding: 5px 11px; border-radius: 999px;
  font-size: .76rem; font-weight: 750; white-space: nowrap;
}
.badge-green { background: #D9F5EE; color: #0B5F54; }
.badge-red { background: #FDE6DF; color: #9B341F; }
.badge-gold { background: #FDF1D7; color: #8A5A00; }
.badge-blue { background: #E3ECF7; color: #13315C; }
.prob-number {
  font-size: 1.95rem; font-weight: 800; color: #0B2545;
  line-height: 1.1; letter-spacing: -.03em;
}
.prob-number small {
  font-size: .78rem; font-weight: 600; color: #64748B;
  letter-spacing: 0; margin-left: 6px;
}
.prob-label { color: #64748B; font-size: .81rem; margin: 4px 0 10px; }
.prob-track {
  background: #E8EEF5; border-radius: 999px; height: 9px;
  overflow: hidden; margin-bottom: 10px;
}
.prob-fill { height: 100%; border-radius: 999px; }
.fill-green { background: linear-gradient(90deg, #2A9D8F, #5EEAD4); }
.fill-red { background: linear-gradient(90deg, #E76F51, #F4A28C); }
.fill-blue { background: linear-gradient(90deg, #13315C, #2A9D8F); }
.result-note { color: #64748B; font-size: .82rem; line-height: 1.55; }
.chip-selected {
  display: inline-block; background: linear-gradient(135deg, #FDF1D7, #FCE7B2);
  color: #7A4F00; font-weight: 750; font-size: .66rem; padding: 3px 8px;
  border-radius: 999px; letter-spacing: .04em; text-transform: uppercase;
  margin-left: 7px; vertical-align: middle;
}
.lr-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
  margin: 10px 0 8px;
}
.lr-cell {
  background: rgba(255, 255, 255, 0.78); border: 1px solid #E2E8F0;
  border-radius: 10px; padding: 10px 12px;
}
.lr-label {
  color: #64748B; font-size: .7rem; font-weight: 650;
  letter-spacing: .06em; text-transform: uppercase; margin-bottom: 4px;
}
.lr-value { color: #0B2545; font-size: 1.15rem; font-weight: 800; letter-spacing: -.02em; }
.lr-sub { color: #64748B; font-size: .75rem; margin-top: 2px; }

/* Confusion matrices */
.cm-card {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
  padding: 14px 14px 12px; box-shadow: 0 5px 14px rgba(15, 23, 42, 0.04);
  height: 100%;
}
.cm-title { color: #0B2545; font-weight: 750; font-size: .95rem; }
.cm-sub { color: #64748B; font-size: .75rem; margin: 2px 0 9px; }
.cm-table { width: 100%; border-collapse: separate; border-spacing: 5px; font-size: .8rem; }
.cm-table th {
  color: #64748B; font-weight: 600; font-size: .7rem;
  text-align: center; padding: 2px;
}
.cm-table tbody th { text-align: right; white-space: nowrap; padding-right: 6px; }
.cm-table td {
  text-align: center; font-weight: 800; font-size: 1.05rem;
  padding: 9px 4px; border-radius: 8px; color: #0B2545;
}
.cm-tp { background: #D9F5EE; color: #0B5F54 !important; }
.cm-tn { background: #E7EEF6; }
.cm-fp { background: #FFF0CC; color: #7A4F00 !important; }
.cm-fn { background: #FDE6DF; color: #9B341F !important; }
.cm-foot { color: #64748B; font-size: .73rem; margin-top: 7px; line-height: 1.45; }

/* Misc */
.equation-box {
  background: #0B2545; color: #E2F7F2; border-radius: 12px;
  padding: 14px 16px; font-family: Consolas, "Courier New", monospace;
  font-size: .8rem; line-height: 1.7; overflow-wrap: anywhere; margin: 8px 0 4px;
}
.basket-row { display: flex; flex-wrap: wrap; gap: 7px; margin: 6px 0 12px; }
.basket-chip {
  background: #EAF6F4; color: #0F5F58; border: 1px solid #C7E9E3;
  border-radius: 999px; padding: 5px 10px; font-size: .78rem; font-weight: 600;
}
.mini-insight {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
  padding: 12px 14px; height: 100%; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.035);
}
.mini-insight .insight-title {
  color: #0F766E; font-size: .7rem; font-weight: 750;
  letter-spacing: .1em; text-transform: uppercase; margin-bottom: 5px;
}
.mini-insight .insight-text { color: #334155; font-size: .88rem; line-height: 1.58; }

/* Streamlit widgets */
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
  padding: 15px 17px; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"] p { color: #64748B; font-weight: 600; font-size: .82rem; }
[data-testid="stMetricValue"] { color: #0B2545; font-weight: 800; }
div[data-testid="stForm"] {
  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px;
  padding: 1.35rem 1.35rem 0.9rem;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.055);
}
.stTabs [data-baseweb="tab-list"] {
  gap: 0.35rem; background: #EAF0F6; padding: 0.32rem; border-radius: 12px;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 9px; height: 40px; padding: 0 14px;
  color: #475569; font-weight: 600;
}
.stTabs [aria-selected="true"] {
  background: #FFFFFF !important; color: #0B2545 !important;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
}
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button {
  background: linear-gradient(135deg, #0F766E, #0B2545) !important;
  color: #FFFFFF !important; border: none !important;
  border-radius: 10px !important; font-weight: 700 !important;
  padding: 0.62rem 1.1rem !important;
  box-shadow: 0 6px 16px rgba(15, 118, 110, 0.24) !important;
}
.stButton button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button:hover {
  filter: brightness(1.08);
}
.app-footer {
  margin-top: 34px; padding: 16px 18px; border-top: 1px solid #DCE5EF;
  color: #64748B; font-size: .79rem; text-align: center; line-height: 1.65;
}
@media (max-width: 760px) {
  .hero { padding: 1.7rem 1.4rem; }
  .hero-title { font-size: 2rem; }
  .lr-grid { grid-template-columns: 1fr; }
  .page-title { font-size: 1.55rem; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_css()


# ---------------------------------------------------------------------------
# 2. Cached data and model loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_raw_data():
    """Raw CSV data."""
    return load_data()


@st.cache_data(show_spinner=False)
def get_cleaned_data():
    """Cleaned data (duplicates removed, text cleaned, no missing values filled)."""
    return clean_data(get_raw_data())


@st.cache_data(show_spinner=False)
def get_analysis_data():
    """Data filled with overall medians/modes for descriptive charts only."""
    return prepare_display_data(get_cleaned_data())


@st.cache_data(show_spinner=False)
def get_split_summary():
    """Train/test split information learned from the cleaned data."""
    X_train, X_test, y_train, y_test = split_data(get_cleaned_data())
    return {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_approval_rate": float(y_train.mean()),
        "test_approval_rate": float(y_test.mean()),
    }


@st.cache_data(show_spinner=False)
def get_fill_values_preview():
    """Fill values learned from the training split (for display)."""
    X_train, X_test, _, _ = split_data(get_cleaned_data())
    return get_fill_values(X_train)


@st.cache_data(show_spinner=False)
def get_fp_result():
    """FP-Growth itemsets and rules mined from the training split only."""
    return mine_rules_from_training_data()


@st.cache_data(show_spinner=False)
def get_evaluation_results():
    """Evaluate the saved models on the held-out test set."""
    return evaluate_saved_models()


@st.cache_resource(show_spinner=False)
def get_models():
    """Load the three saved model files once per app session."""
    return {
        "knn": load_knn_model(),
        "naive_bayes": load_naive_bayes_bundle(),
        "linear_regression": load_linear_regression_model(),
    }


# ---------------------------------------------------------------------------
# 3. Matplotlib chart builders
# ---------------------------------------------------------------------------

def new_figure(width=6.6, height=4.2):
    """Create a white figure with a soft plot background."""
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FCFDFE")
    return fig, ax


def style_axis(ax, grid_axis="y"):
    """Remove heavy borders and add a light grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def fig_loan_status_bar(data):
    """Chart 1: Approved vs Rejected loan applications (bar chart)."""
    status = data["Loan_Status"].map({"Y": "Approved", "N": "Rejected"})
    counts = status.value_counts().reindex(["Approved", "Rejected"]).fillna(0)
    total = counts.sum()

    fig, ax = new_figure(6.4, 4.1)
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[APPROVED_COLOR, REJECTED_COLOR],
        width=0.52,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )
    for bar, value in zip(bars, counts.values):
        percent = (value / total * 100) if total else 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(total * 0.015, 0.3),
            f"{int(value):,}\n({percent:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_title("Approved vs Rejected Loan Applications", pad=12)
    ax.set_xlabel("Loan Status")
    ax.set_ylabel("Number of Applications")
    ax.set_ylim(0, max(counts.values) * 1.26 if total else 1)
    handles = [
        Patch(facecolor=APPROVED_COLOR, label="Approved"),
        Patch(facecolor=REJECTED_COLOR, label="Rejected"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8.8)
    style_axis(ax, "y")
    return fig


def fig_income_loan_scatter(data):
    """Chart 2: Total monthly income vs loan amount (scatter plot)."""
    plot_data = data.dropna(
        subset=["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]
    ).copy()
    plot_data["TotalIncome"] = plot_data["ApplicantIncome"] + plot_data["CoapplicantIncome"]

    fig, ax = new_figure(6.8, 4.2)
    for code, label, color in [
        ("Y", "Approved", APPROVED_COLOR),
        ("N", "Rejected", REJECTED_COLOR),
    ]:
        subset = plot_data[plot_data["Loan_Status"] == code]
        ax.scatter(
            subset["TotalIncome"],
            subset["LoanAmount"],
            s=42,
            alpha=0.72,
            color=color,
            edgecolors="white",
            linewidths=0.55,
            label=f"{label} (n={len(subset)})",
            zorder=3,
        )

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_title("Income vs Loan Amount", pad=12)
    ax.set_xlabel("Total Monthly Income (log scale)")
    ax.set_ylabel("Loan Amount (thousands)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)
    style_axis(ax, "both")
    return fig


def fig_education_pie(data):
    """Chart 3: Education profile of approved applicants (pie/donut chart)."""
    approved = data[data["Loan_Status"] == "Y"]
    counts = (
        approved["Education"]
        .value_counts()
        .reindex(["Graduate", "Not Graduate"])
        .fillna(0)
    )
    counts = counts[counts > 0]

    fig, ax = plt.subplots(figsize=(6.6, 4.2), layout="constrained")
    fig.patch.set_facecolor("white")

    if counts.empty:
        ax.text(0.5, 0.5, "No approved applications", ha="center", va="center")
        ax.axis("off")
        return fig

    colors = [TEAL, GOLD, BLUE][: len(counts)]
    wedges, _ = ax.pie(
        counts.values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2.5),
    )
    total = int(counts.sum())
    for wedge, value in zip(wedges, counts.values):
        angle = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        x_pos, y_pos = np.cos(angle) * 0.79, np.sin(angle) * 0.79
        ax.text(
            x_pos,
            y_pos,
            f"{value / total * 100:.1f}%",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="white",
        )

    ax.text(0, 0.08, f"{total:,}", ha="center", va="center", fontsize=23, fontweight="bold", color=NAVY)
    ax.text(0, -0.14, "Approved", ha="center", va="center", fontsize=9.5, color=SLATE)
    legend_labels = [f"{label} ({int(value)})" for label, value in counts.items()]
    ax.legend(
        wedges,
        legend_labels,
        title="Education",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=9,
        title_fontsize=9,
    )
    ax.set_title("Education-wise Loan Approval (Approved Cases)", pad=12)
    ax.set_aspect("equal")
    return fig


def fig_credit_history_bar(data):
    """Chart 4: Credit history vs loan approval (grouped bar chart)."""
    credit_values = [1.0, 0.0]
    labels = ["Good (1)", "Bad (0)"]
    approved_counts, rejected_counts = [], []
    for value in credit_values:
        subset = data[data["Credit_History"] == value]
        approved_counts.append(int((subset["Loan_Status"] == "Y").sum()))
        rejected_counts.append(int((subset["Loan_Status"] == "N").sum()))

    x_positions = np.arange(len(labels))
    width = 0.34
    fig, ax = new_figure(6.4, 4.1)
    bars_approved = ax.bar(
        x_positions - width / 2, approved_counts, width,
        color=APPROVED_COLOR, label="Approved", edgecolor="white", zorder=3,
    )
    bars_rejected = ax.bar(
        x_positions + width / 2, rejected_counts, width,
        color=REJECTED_COLOR, label="Rejected", edgecolor="white", zorder=3,
    )
    max_value = max(approved_counts + rejected_counts) or 1
    for bars in (bars_approved, bars_rejected):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max_value * 0.015,
                f"{int(value)}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=NAVY,
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_title("Credit History vs Loan Approval", pad=12)
    ax.set_xlabel("Credit History")
    ax.set_ylabel("Number of Applications")
    ax.set_ylim(0, max_value * 1.20)
    ax.legend(frameon=False, loc="upper right", fontsize=8.8)
    style_axis(ax, "y")
    return fig


def fig_missing_values(data):
    """Extra chart: missing values by column before filling."""
    counts = data.isna().sum()
    counts = counts[counts > 0].sort_values(ascending=True)

    fig, ax = new_figure(6.2, 3.9)
    colors = [CORAL if value >= 30 else GOLD for value in counts.values]
    bars = ax.barh(
        counts.index, counts.values, color=colors, height=0.62,
        edgecolor="white", zorder=3,
    )
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_width() + counts.max() * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{int(value)}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_title("Missing Values by Column (Before Filling)", pad=12)
    ax.set_xlabel("Number of Missing Cells")
    ax.set_ylabel("Column")
    ax.set_xlim(0, counts.max() * 1.22)
    handles = [
        Patch(facecolor=GOLD, label="1-29 missing cells"),
        Patch(facecolor=CORAL, label="30+ missing cells"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=8.4)
    style_axis(ax, "x")
    return fig


def fig_model_accuracy(classification, selected_name=None):
    """Chart 5: Model accuracy comparison on the test set (bar chart)."""
    models = [
        (KNN_DISPLAY_NAME, "KNN\n(k=5)", NAVY),
        ("GaussianNB", "GaussianNB", TEAL),
        ("CategoricalNB", "CategoricalNB", GOLD),
    ]
    values = [classification[name]["accuracy"] * 100 for name, _, _ in models]

    fig, ax = new_figure(6.4, 4.1)
    for index, ((name, _, color), value) in enumerate(zip(models, values)):
        is_selected = name == selected_name
        ax.bar(
            index,
            value,
            width=0.56,
            color=color,
            edgecolor=NAVY if is_selected else "white",
            linewidth=2.4 if is_selected else 1.2,
            zorder=3,
        )
        ax.text(
            index, value + 1.2, f"{value:.1f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color=NAVY,
        )
        if is_selected:
            ax.text(
                index, value + 5.6, "best F1",
                ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=GOLD,
            )

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([short for _, short, _ in models])
    ax.set_title("Model Accuracy Comparison (Test Set)", pad=14)
    ax.set_xlabel("Classification Model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 118)
    handles = [Patch(facecolor=color, label=label) for _, label, color in models]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
        ncol=3, frameon=False, fontsize=8.3, columnspacing=1.1, handlelength=1.2,
    )
    style_axis(ax, "y")
    return fig


def fig_metric_comparison(classification):
    """Extra model-evaluation chart: Accuracy, Precision, Recall and F1 together."""
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
    ]
    models = [
        (KNN_DISPLAY_NAME, "KNN (k=5)", NAVY),
        ("GaussianNB", "GaussianNB", TEAL),
        ("CategoricalNB", "CategoricalNB", GOLD),
    ]

    x_positions = np.arange(len(metrics))
    width = 0.25
    fig, ax = new_figure(6.7, 4.2)
    for model_index, (name, short_name, color) in enumerate(models):
        values = [classification[name][key] * 100 for key, _ in metrics]
        offsets = x_positions + (model_index - 1) * width
        bars = ax.bar(
            offsets, values, width=width * 0.92, color=color,
            label=short_name, edgecolor="white", linewidth=0.8, zorder=3,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.0,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=NAVY,
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_title("Precision, Recall & F1 Comparison (Test Set)", pad=14)
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 118)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3,
        frameon=False, fontsize=8.3, columnspacing=1.0, handlelength=1.2,
    )
    style_axis(ax, "y")
    return fig


def fig_loan_amount_histogram(data):
    """Chart 6: Loan amount distribution (histogram)."""
    approved = data.loc[data["Loan_Status"] == "Y", "LoanAmount"].dropna()
    rejected = data.loc[data["Loan_Status"] == "N", "LoanAmount"].dropna()
    combined = data["LoanAmount"].dropna()
    upper = max(float(combined.max()) * 1.03, 10.0)
    bins = np.linspace(0, upper, 22)

    fig, ax = new_figure(6.5, 4.1)
    ax.hist(
        approved, bins=bins, color=APPROVED_COLOR, alpha=0.72,
        edgecolor="white", linewidth=0.8,
        label=f"Approved (n={len(approved)})", zorder=3,
    )
    ax.hist(
        rejected, bins=bins, color=REJECTED_COLOR, alpha=0.72,
        edgecolor="white", linewidth=0.8,
        label=f"Rejected (n={len(rejected)})", zorder=3,
    )
    mean_value = float(combined.mean())
    ax.axvline(
        mean_value, color=NAVY, linestyle="--", linewidth=1.5,
        label=f"Overall mean: {mean_value:.1f} thousand", zorder=4,
    )
    ax.set_title("Loan Amount Distribution", pad=12)
    ax.set_xlabel("Loan Amount (thousands)")
    ax.set_ylabel("Number of Applications")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    style_axis(ax, "y")
    return fig


def fig_actual_vs_predicted(y_true, y_pred):
    """Extra chart: actual vs predicted loan amount for Linear Regression."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    fig, ax = new_figure(6.6, 4.2)
    ax.scatter(
        actual, predicted, s=46, alpha=0.74, color=TEAL,
        edgecolors="white", linewidths=0.6, label="Test applicants", zorder=3,
    )
    low = min(float(actual.min()), float(predicted.min())) * 0.95
    high = max(float(actual.max()), float(predicted.max())) * 1.05
    ax.plot(
        [low, high], [low, high], linestyle="--", color=CORAL,
        linewidth=1.6, label="Perfect prediction (y = x)", zorder=2,
    )
    ax.set_title("Linear Regression: Actual vs Predicted Loan Amount", pad=12)
    ax.set_xlabel("Actual Loan Amount (thousands)")
    ax.set_ylabel("Predicted Loan Amount (thousands)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.6)
    style_axis(ax, "both")
    return fig


def fig_income_by_status(data):
    """Extra chart for income analysis: average total income by loan status."""
    group_labels, means, counts = [], [], []
    for code, label in [("Y", "Approved"), ("N", "Rejected")]:
        subset = data[data["Loan_Status"] == code]
        total_income = subset["ApplicantIncome"] + subset["CoapplicantIncome"]
        group_labels.append(f"{label}\n(n={len(subset)})")
        means.append(float(total_income.mean()) if len(subset) else 0.0)
        counts.append(len(subset))

    fig, ax = new_figure(6.2, 3.9)
    bars = ax.bar(
        group_labels, means, color=[APPROVED_COLOR, REJECTED_COLOR],
        width=0.5, edgecolor="white", zorder=3,
    )
    for bar, value in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(means) * 0.02,
            f"{value:,.0f}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=NAVY,
        )
    ax.set_title("Average Total Monthly Income by Loan Status", pad=12)
    ax.set_xlabel("Loan Status")
    ax.set_ylabel("Average Total Monthly Income")
    ax.set_ylim(0, max(means) * 1.20 if max(means) else 1)
    handles = [
        Patch(facecolor=APPROVED_COLOR, label="Approved"),
        Patch(facecolor=REJECTED_COLOR, label="Rejected"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8.6)
    style_axis(ax, "y")
    return fig


def fig_fp_rules(top_rules):
    """Chart 7: visual representation of the strongest FP-Growth rules."""
    plot_df = (
        top_rules.sort_values(["consequent", "confidence"], ascending=[False, True])
        .reset_index(drop=True)
    )
    labels = [textwrap.fill(rule, width=46) for rule in plot_df["rule_text"]]
    colors = [
        APPROVED_COLOR if outcome == "Approved" else REJECTED_COLOR
        for outcome in plot_df["consequent"]
    ]

    height = max(5.2, 0.55 * len(plot_df) + 1.9)
    fig, ax = plt.subplots(figsize=(11.2, height), layout="constrained")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FCFDFE")

    bars = ax.barh(
        range(len(plot_df)),
        plot_df["confidence"] * 100,
        color=colors,
        height=0.62,
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )
    for bar, row in zip(bars, plot_df.itertuples()):
        ax.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{row.confidence * 100:.1f}%  |  lift {row.lift:.2f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )

    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlim(0, 128)
    ax.set_xlabel("Confidence (%) - how often the outcome follows the conditions")
    ax.set_ylabel("Association rule")
    ax.set_title("FP-Growth Association Rules: Top Approval & Rejection Patterns", pad=12)
    handles = [
        Patch(facecolor=APPROVED_COLOR, label="Rule predicts Approved"),
        Patch(facecolor=REJECTED_COLOR, label="Rule predicts Rejected"),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
        ncol=2, frameon=False, fontsize=8.8,
    )
    style_axis(ax, "x")
    return fig


# ---------------------------------------------------------------------------
# 4. Small HTML and formatting helpers
# ---------------------------------------------------------------------------

def page_header(icon, title, subtitle):
    """Render the icon + title + subtitle used at the top of each page."""
    st.markdown(
        f'<div class="page-head">'
        f'<div class="page-icon">{icon}</div>'
        f'<div><div class="page-title">{title}</div>'
        f'<div class="page-sub">{subtitle}</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section(title, subtitle=None):
    """Render a styled section heading."""
    html = (
        f'<div class="section-heading"><div class="section-bar"></div>'
        f'<div class="section-title">{title}</div></div>'
    )
    if subtitle:
        html += f'<div class="section-sub">{subtitle}</div>'
    st.markdown(html, unsafe_allow_html=True)


def callout(text_html, kind="info"):
    """Render a coloured callout box. text_html is trusted internal markup."""
    st.markdown(f'<div class="callout {kind}">{text_html}</div>', unsafe_allow_html=True)


def classification_table(results):
    """Format classification metrics as percentages for Streamlit tables/charts."""
    rows = []
    for name in CLASSIFICATION_MODEL_NAMES:
        metrics = results["classification"][name]
        rows.append(
            {
                "Model": name,
                "Accuracy (%)": round(metrics["accuracy"] * 100, 2),
                "Precision (%)": round(metrics["precision"] * 100, 2),
                "Recall (%)": round(metrics["recall"] * 100, 2),
                "F1-score (%)": round(metrics["f1"] * 100, 2),
            }
        )
    return pd.DataFrame(rows)


METRIC_COLUMN_CONFIG = {
    column: st.column_config.NumberColumn(column, format="%.2f")
    for column in ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1-score (%)"]
}


def rules_display_table(rules_df, total_transactions):
    """Format FP-Growth rules into a friendly table."""
    rows = []
    for _, rule in rules_df.iterrows():
        rows.append(
            {
                "Association rule": rule["rule_text"],
                "Outcome": rule["consequent"],
                "Support (%)": round(float(rule["support"]) * 100, 1),
                "Confidence (%)": round(float(rule["confidence"]) * 100, 1),
                "Lift": round(float(rule["lift"]), 2),
                "Matches": int(round(float(rule["support"]) * total_transactions)),
            }
        )
    return pd.DataFrame(rows)


def render_confusion_matrix(name, metrics):
    """Render a labelled confusion matrix card."""
    matrix = metrics["confusion_matrix"]
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    sub = "K = 5 nearest neighbors" if name == KNN_DISPLAY_NAME else "Naive Bayes variant"
    subtitle = f"{sub} · positive class = Approved"
    st.markdown(
        f'<div class="cm-card">'
        f'<div class="cm-title">{name}</div>'
        f'<div class="cm-sub">{subtitle}</div>'
        f'<table class="cm-table">'
        f'<thead><tr><th></th><th>Predicted Rejected</th><th>Predicted Approved</th></tr></thead>'
        f'<tbody>'
        f'<tr><th>Actual Rejected</th><td class="cm-tn">{tn}</td><td class="cm-fp">{fp}</td></tr>'
        f'<tr><th>Actual Approved</th><td class="cm-fn">{fn}</td><td class="cm-tp">{tp}</td></tr>'
        f'</tbody></table>'
        f'<div class="cm-foot">TN = {tn} · FP = {fp} · FN = {fn} · TP = {tp}. '
        f'Rows are actual test labels; columns are model predictions.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 5. Page 1 - Home
# ---------------------------------------------------------------------------

def page_home():
    analysis = get_analysis_data()
    total = len(analysis)
    approved = int((analysis["Loan_Status"] == "Y").sum())
    rejected = total - approved
    approval_rate = approved / total * 100 if total else 0
    split = get_split_summary()

    # Hero banner
    st.markdown(
        '<div class="hero">'
        '<div class="hero-eyebrow">MACHINE LEARNING MINI PROJECT · DAY 1-9 TOOLKIT</div>'
        '<div class="hero-title">AI-Based <span>Loan Approval</span><br>Prediction System</div>'
        '<div class="hero-sub">A complete, beginner-friendly machine learning dashboard that studies '
        'historical loan applications, compares four algorithms, and turns applicant details into '
        'clear predictions, probabilities, numerical estimates and discoverable patterns.</div>'
        '<div class="pill-row">'
        '<span class="pill">KNN Classifier</span>'
        '<span class="pill">Naive Bayes</span>'
        '<span class="pill">FP-Growth Rules</span>'
        '<span class="pill">Linear Regression</span>'
        '<span class="pill">Streamlit + Matplotlib</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Quick numbers
    metric_columns = st.columns(4)
    metric_columns[0].metric("Loan applications", f"{total:,}", border=True)
    metric_columns[1].metric("Approval rate", f"{approval_rate:.1f}%", border=True)
    metric_columns[2].metric("Rejected applications", f"{rejected:,}", border=True)
    metric_columns[3].metric("ML algorithms", "4", border=True)

    # Introduction, objective and dataset overview
    left, right = st.columns([1.32, 1], gap="large")

    with left:
        section("Project introduction")
        st.markdown(
            '<div class="info-card accent-teal">'
            '<div class="kicker">From raw data to a working prediction</div>'
            '<p>This project uses a real, publicly available loan prediction dataset containing '
            f'{total} applications and 13 columns. Every application records an applicant profile, '
            'the requested loan and the historical outcome: <b>Y = Approved</b> or <b>N = Rejected</b>.</p>'
            '<p>The project follows a complete machine learning workflow: inspect and clean the data '
            'with pandas, split it safely, train four algorithms, measure real test performance, and '
            'present the results through this interactive dashboard. Nothing is hard-coded: every '
            'metric, chart and prediction is calculated from the data and the saved models.</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        section("Objective")
        st.markdown(
            '<div class="info-card accent-navy">'
            '<ul>'
            '<li><b>Prepare data properly:</b> find missing values, remove duplicates, filter and '
            'sort records, encode categories and prevent data leakage.</li>'
            '<li><b>Classify applications:</b> train KNN (k = 5) and Naive Bayes (GaussianNB and '
            'CategoricalNB) to predict Approved or Rejected, with approval probabilities.</li>'
            '<li><b>Discover patterns:</b> use FP-Growth to mine association rules measured by '
            'support, confidence and lift.</li>'
            '<li><b>Predict a number separately:</b> use Linear Regression (Y = mx + c) to estimate '
            'the expected loan amount in thousands.</li>'
            '<li><b>Evaluate honestly:</b> compare models using accuracy, precision, recall, F1, '
            'confusion matrices, R-squared, MAE and RMSE on unseen test data.</li>'
            '<li><b>Explain clearly:</b> show applicant-level predictions, matching FP-Growth rules '
            'and an analytics dashboard.</li>'
            '</ul>'
            '</div>',
            unsafe_allow_html=True,
        )

    with right:
        section("Dataset overview")
        st.markdown(
            '<div class="info-card accent-gold">'
            '<div class="kicker">Public Loan Prediction dataset</div>'
            '<div class="data-list">'
            '<div class="data-row"><span class="data-key">Source</span>'
            '<span class="data-val">Kaggle Loan Prediction (public)</span></div>'
            '<div class="data-row"><span class="data-key">File</span>'
            '<span class="data-val">dataset/loan_data.csv</span></div>'
            f'<div class="data-row"><span class="data-key">Records</span>'
            f'<span class="data-val">{total:,} rows × 13 columns</span></div>'
            '<div class="data-row"><span class="data-key">Target</span>'
            '<span class="data-val">Loan_Status: Y = Approved, N = Rejected</span></div>'
            '<div class="data-row"><span class="data-key">Model features</span>'
            '<span class="data-val">10 applicant details</span></div>'
            f'<div class="data-row"><span class="data-key">Train / test split</span>'
            f'<span class="data-val">{split["train_rows"]} train / {split["test_rows"]} test '
            f'(80/20, stratified)</span></div>'
            '<div class="data-row"><span class="data-key">Algorithms</span>'
            '<span class="data-val">2 classifiers, 1 regressor, 1 rule miner</span></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="callout info" style="margin-top:14px;">'
            '<b>Features used:</b> ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, '
            'Credit_History, Married, Dependents, Education, Self_Employed and Property_Area. '
            'Loan_ID is only an identifier, and Gender is not collected by the project form, so both '
            'are excluded from the models.'
            '</div>',
            unsafe_allow_html=True,
        )

    # Four algorithm cards
    section(
        "Four algorithms, four distinct jobs",
        "Two algorithms classify approval, one finds association patterns, and one predicts a numerical amount.",
    )
    algo_columns = st.columns(4, gap="medium")
    algorithms = [
        (
            NAVY, "#E3ECF7", "#13315C", "Classification", "K-Nearest Neighbors",
            "Normalizes the ten inputs, finds the 5 most similar training applicants (k = 5) "
            "and lets their historical outcomes vote: Approved or Rejected. The approval "
            "probability is the share of neighbors who were approved.",
            "Output: Approved / Rejected + probability",
        ),
        (
            TEAL, "#EAF6F4", "#0F5F58", "Classification", "Naive Bayes",
            "Applies Bayes' theorem in two forms: GaussianNB on scaled numerical and one-hot "
            "encoded features, and CategoricalNB on binned numerical and encoded categorical "
            "features. The variant with the better test F1-score is selected.",
            "Output: Approved / Rejected + probability",
        ),
        (
            GOLD, "#FDF1D7", "#8A5A00", "Association rules", "FP-Growth",
            "Treats each application as a basket of items (credit history, income band, loan "
            "band, education, area and more) and mines frequent patterns as rules measured "
            "with support, confidence and lift. It is not a classifier.",
            "Output: human-readable patterns",
        ),
        (
            CORAL, "#FDE6DF", "#9B341F", "Regression", "Linear Regression",
            "Fits the line Y = m1·x1 + ... + c to predict LoanAmount (in thousands) from "
            "income, term, credit history and applicant profile. It answers a numerical "
            "question and is kept separate from approval decisions.",
            "Output: expected loan amount",
        ),
    ]
    for column, (border, tag_bg, tag_fg, tag, title, text, foot) in zip(algo_columns, algorithms):
        with column:
            st.markdown(
                f'<div class="algo-card" style="border-top-color:{border};">'
                f'<span class="algo-tag" style="background:{tag_bg};color:{tag_fg};">{tag}</span>'
                f'<div class="algo-title">{title}</div>'
                f'<div class="algo-text">{text}</div>'
                f'<div class="algo-foot">{foot}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Workflow
    section("How the system works")
    steps = [
        ("01", "Clean and inspect", f"Load the CSV with pandas, inspect all 13 columns, check isnull() and prepare {total:,} clean rows."),
        ("02", "Split safely", "Use a stratified 80/20 train_test_split. Imputers, encoders and scalers are fitted on training data only."),
        ("03", "Train four algorithms", "KNN, GaussianNB, CategoricalNB and Linear Regression are trained in pipelines. FP-Growth mines rules from the training split."),
        ("04", "Evaluate honestly", "Score on the unseen test set: accuracy, precision, recall, F1 and confusion matrices; R-squared, MAE and RMSE for regression."),
        ("05", "Predict and explain", "Enter ten applicant details to see both classifiers' votes, expected loan amount, matching patterns and model comparison."),
    ]
    steps_html = '<div class="steps-grid">'
    for number, title, text in steps:
        steps_html += (
            f'<div class="step-card"><div class="step-num">{number}</div>'
            f'<div class="step-title">{title}</div><div class="step-text">{text}</div></div>'
        )
    steps_html += "</div>"
    st.markdown(steps_html, unsafe_allow_html=True)

    st.markdown(
        '<div class="callout" style="margin-top:18px;">'
        '<b>How to explore:</b> open <b>Dataset Analysis</b> to see the pandas cleaning steps, '
        '<b>Machine Learning Models</b> for real test metrics and association rules, '
        '<b>Loan Prediction</b> to try an applicant, and <b>Analytics Dashboard</b> for charts.'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 6. Page 2 - Dataset Analysis
# ---------------------------------------------------------------------------

def page_dataset_analysis():
    raw_data = get_raw_data()
    cleaned_data = get_cleaned_data()
    display_data = prepare_display_data(cleaned_data)
    fill_values = get_fill_values_preview()
    split = get_split_summary()

    missing_total = int(raw_data.isna().sum().sum())
    duplicate_count = int(raw_data.duplicated().sum())
    feature_columns = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    feature_missing = int(raw_data[feature_columns].isna().sum().sum())

    page_header(
        "📊",
        "Dataset Analysis",
        "Inspect the raw data, understand every missing value, and see how pandas prepares the project.",
    )
    caption_cols = st.columns(4)
    caption_cols[0].metric("Raw records", f"{len(raw_data):,}", border=True)
    caption_cols[1].metric("Columns", f"{raw_data.shape[1]}", border=True)
    caption_cols[2].metric("Missing cells (raw)", f"{missing_total:,}", border=True)
    caption_cols[3].metric("Clean records ready", f"{len(cleaned_data):,}", border=True)

    tab_preview, tab_missing, tab_stats, tab_filter = st.tabs(
        ["📋 Dataset Preview", "🧹 Missing Values & Cleaning", "📈 Basic Statistics", "🔎 Filter & Sort"]
    )

    # ---- Tab 1: dataset preview ----
    with tab_preview:
        section(
            "Raw dataset loaded with pd.read_csv()",
            "Missing cells appear as blank/None. Use the filter to preview approved or rejected applications.",
        )
        filter_value = st.selectbox(
            "Preview filter",
            options=["All applications", "Approved (Y)", "Rejected (N)"],
            key="dataset_preview_status",
        )
        preview_data = raw_data.copy()
        if filter_value == "Approved (Y)":
            preview_data = preview_data[preview_data["Loan_Status"] == "Y"]
        elif filter_value == "Rejected (N)":
            preview_data = preview_data[preview_data["Loan_Status"] == "N"]

        st.dataframe(preview_data, hide_index=True, height=390, width="stretch")
        info_col, download_col = st.columns([2.3, 1])
        with info_col:
            st.caption(
                f"Showing {len(preview_data):,} of {len(raw_data):,} raw rows and "
                f"{raw_data.shape[1]} columns. Loan_Status is the target: Y = Approved, N = Rejected."
            )
        with download_col:
            st.download_button(
                "Download cleaned CSV",
                data=cleaned_data.to_csv(index=False).encode("utf-8"),
                file_name="loan_data_cleaned.csv",
                mime="text/csv",
                width="stretch",
            )

    # ---- Tab 2: missing values and cleaning ----
    with tab_missing:
        section(
            "Missing values found with isnull()",
            "Fill values are learned from the training split only, so test data never influences training.",
        )
        missing_rows = []
        for column in raw_data.columns:
            count = int(raw_data[column].isna().sum())
            if column in NUMERICAL_FEATURES:
                handling = "Median, learned from training set"
                fill_value = fill_values.get(column)
            elif column in CATEGORICAL_FEATURES:
                handling = "Mode, learned from training set"
                fill_value = fill_values.get(column)
            elif column == "Gender":
                handling = "Not used as a model feature"
                fill_value = "-"
            elif column == "Loan_ID":
                handling = "Identifier - not a model feature"
                fill_value = "-"
            else:
                handling = "Target - already complete"
                fill_value = "-"
            # Keep this column as text only: mixing numbers and "-" in one
            # object column makes Arrow conversion unreliable in st.dataframe.
            if fill_value is None:
                fill_text = "-"
            elif isinstance(fill_value, (int, float, np.integer, np.floating)):
                fill_text = f"{float(fill_value):,.2f}"
            else:
                fill_text = str(fill_value)
            missing_rows.append(
                {
                    "Column": column,
                    "Missing": count,
                    "Missing (%)": round(count / len(raw_data) * 100, 1),
                    "Handling": handling,
                    "Fill value (train)": fill_text,
                }
            )
        missing_table = pd.DataFrame(missing_rows)
        st.dataframe(
            missing_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Missing (%)": st.column_config.NumberColumn("Missing (%)", format="%.1f"),
            },
        )

        chart_col, summary_col = st.columns([1.05, 1], gap="large")
        with chart_col:
            st.pyplot(fig_missing_values(raw_data), width="stretch")
        with summary_col:
            section("Cleaning results")
            st.markdown(
                '<div class="info-card accent-teal">'
                '<ul>'
                f'<li><b>Loaded:</b> {len(raw_data):,} rows × {raw_data.shape[1]} columns with '
                '<code>pd.read_csv()</code>.</li>'
                f'<li><b>Duplicates removed:</b> {duplicate_count} rows with '
                '<code>drop_duplicates()</code>.</li>'
                '<li><b>Text cleaned:</b> extra spaces stripped; Loan_Status normalized to Y / N.</li>'
                f'<li><b>Missing feature cells:</b> {feature_missing} cells across the 10 model '
                'features. They are filled with <code>fillna()</code> using training medians '
                '(numerical) and modes (categorical).</li>'
                f'<li><b>Rows ready:</b> {len(cleaned_data):,}. The split gives '
                f'<b>{split["train_rows"]} training</b> and <b>{split["test_rows"]} testing</b> rows.</li>'
                '<li><b>Final missing values in model inputs:</b> 0.</li>'
                '</ul>'
                '</div>',
                unsafe_allow_html=True,
            )

        with st.expander("See the key pandas operations used in data_preprocessing.py"):
            st.code(
                "import pandas as pd\n"
                "from sklearn.model_selection import train_test_split\n\n"
                "data = pd.read_csv('dataset/loan_data.csv')   # 1. read CSV\n"
                "print(data.isnull().sum())                     # 2. find missing values\n"
                "data = data.drop_duplicates()                  # 3. remove duplicates\n"
                "X, y = separate_features_target(data)          # 4. separate X and y\n"
                "X_train, X_test, y_train, y_test = train_test_split(\n"
                "    X, y, test_size=0.20, random_state=42, stratify=y)\n"
                "fill_values = get_fill_values(X_train)         # learned from training only\n"
                "X_train = X_train.fillna(fill_values)          # 5. fill missing values\n"
                "X_test = X_test.fillna(fill_values)\n"
                "filtered = filter_applicants(data)             # 6. filter (for analysis)\n"
                "sorted_data = sort_applicants(data)            # 7. sort\n",
                language="python",
            )

    # ---- Tab 3: basic statistics ----
    with tab_stats:
        section(
            "Numerical summary",
            "Descriptive statistics with missing feature values filled for display only (these filled values are not used to train models).",
        )
        numeric_summary = display_data[NUMERICAL_FEATURES].describe().T
        numeric_summary = numeric_summary.rename(
            columns={
                "count": "Count", "mean": "Mean", "std": "Std", "min": "Min",
                "25%": "25%", "50%": "Median", "75%": "75%", "max": "Max",
            }
        ).round(2)
        numeric_summary.index.name = "Feature"
        st.dataframe(numeric_summary, width="stretch")

        stat_left, stat_right = st.columns([1.55, 1], gap="large")
        with stat_left:
            section(
                "Approval rate by category",
                "Counts and approval rates for the five categorical model features.",
            )
            categorical_rows = []
            for column in CATEGORICAL_FEATURES:
                for value in sorted(display_data[column].dropna().unique()):
                    subset = display_data[display_data[column] == value]
                    approved_count = int((subset["Loan_Status"] == "Y").sum())
                    rejected_count = int((subset["Loan_Status"] == "N").sum())
                    rate = approved_count / len(subset) * 100 if len(subset) else 0
                    categorical_rows.append(
                        {
                            "Feature": column,
                            "Value": value,
                            "Applications": len(subset),
                            "Approved": approved_count,
                            "Rejected": rejected_count,
                            "Approval rate (%)": round(rate, 1),
                        }
                    )
            category_table = pd.DataFrame(categorical_rows)
            st.dataframe(
                category_table,
                hide_index=True,
                width="stretch",
                height=420,
                column_config={
                    "Approval rate (%)": st.column_config.NumberColumn("Approval rate (%)", format="%.1f"),
                },
            )
        with stat_right:
            section("Train / test split")
            st.markdown(
                '<div class="info-card accent-navy">'
                '<div class="data-list">'
                f'<div class="data-row"><span class="data-key">Cleaned rows</span>'
                f'<span class="data-val">{len(cleaned_data):,}</span></div>'
                f'<div class="data-row"><span class="data-key">Training rows (80%)</span>'
                f'<span class="data-val">{split["train_rows"]}</span></div>'
                f'<div class="data-row"><span class="data-key">Testing rows (20%)</span>'
                f'<span class="data-val">{split["test_rows"]}</span></div>'
                f'<div class="data-row"><span class="data-key">Training approval rate</span>'
                f'<span class="data-val">{split["train_approval_rate"]:.1%}</span></div>'
                f'<div class="data-row"><span class="data-key">Testing approval rate</span>'
                f'<span class="data-val">{split["test_approval_rate"]:.1%}</span></div>'
                '<div class="data-row"><span class="data-key">Random state</span>'
                '<span class="data-val">42 (stratified)</span></div>'
                '</div>'
                '<p style="margin-top:10px;">Stratification keeps the Approved/Rejected balance '
                'almost identical in both parts, so the test score is fair.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="callout warn" style="margin-top:12px;">'
                '<b>Why is R² low for Linear Regression?</b> Loan amounts vary widely for similar '
                'incomes, and a straight line cannot capture all of that variation. The project '
                'reports the real test R² honestly instead of claiming a high score.'
                '</div>',
                unsafe_allow_html=True,
            )

    # ---- Tab 4: filter and sort ----
    with tab_filter:
        section(
            "Filter applicants by income and credit history",
            "This demonstrates pandas filtering for exploration only. The models still train on all cleaned rows (after splitting), so rejected and low-income examples are not removed.",
        )
        control_left, control_right = st.columns(2)
        with control_left:
            minimum_income = st.slider(
                "Minimum total monthly income (Applicant + Co-applicant)",
                min_value=0, max_value=30000, value=3000, step=500,
                key="dataset_filter_income",
            )
        with control_right:
            credit_choice = st.selectbox(
                "Credit history",
                options=["Good (1)", "Poor (0)", "Any"],
                key="dataset_filter_credit",
            )

        if credit_choice == "Any":
            total_income = cleaned_data["ApplicantIncome"] + cleaned_data["CoapplicantIncome"]
            filtered_data = cleaned_data[total_income >= minimum_income].copy()
        else:
            credit_value = 1 if credit_choice.startswith("Good") else 0
            filtered_data = filter_applicants(
                cleaned_data, min_total_income=minimum_income, credit_history=credit_value
            )

        st.markdown(
            f'<div class="callout"><b>{len(filtered_data):,}</b> applications match the current '
            f'filter (minimum total income = {minimum_income:,}'
            + ("" if credit_choice == "Any" else f", credit history = {credit_choice}")
            + '). Missing credit history values are not included in this exploration filter.</div>',
            unsafe_allow_html=True,
        )
        display_columns = [
            "Loan_ID", "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Loan_Amount_Term", "Credit_History", "Property_Area", "Loan_Status",
        ]
        st.dataframe(
            filtered_data[display_columns].head(60),
            hide_index=True,
            width="stretch",
            height=300,
        )
        st.caption("Showing up to 60 filtered rows. Credit_History: 1 = good, 0 = poor.")

        section(
            "Sort applicants by income (highest first)",
            "Sorted with sort_values(by=['ApplicantIncome', 'LoanAmount'], ascending=False).",
        )
        sorted_data = sort_applicants(cleaned_data, ascending=False)
        st.dataframe(
            sorted_data[
                ["Loan_ID", "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Credit_History", "Property_Area", "Loan_Status"]
            ].head(10),
            hide_index=True,
            width="stretch",
        )


# ---------------------------------------------------------------------------
# 7. Page 3 - Machine Learning Models
# ---------------------------------------------------------------------------

def page_models():
    page_header(
        "🤖",
        "Machine Learning Models",
        "Actual results on the untouched 123-row test set. Two classifiers, one numerical regressor and one association-rule miner.",
    )

    if not models_available():
        callout(
            "<b>Saved models were not found.</b> Train and save all models first by running "
            "<code>python model_comparison.py</code> in the project folder, then reload this page.",
            "danger",
        )
        st.code("python model_comparison.py", language="powershell")
        return

    results = get_evaluation_results()
    fp_result = get_fp_result()
    classification = results["classification"]
    split = results["split"]
    winner = results["selected_classifier"]
    winner_metrics = classification[winner]

    # Top summary
    top_metrics = st.columns(4)
    top_metrics[0].metric("Selected classifier", winner, border=True)
    top_metrics[1].metric("Test accuracy", f"{winner_metrics['accuracy'] * 100:.2f}%", border=True)
    top_metrics[2].metric("Test F1-score", f"{winner_metrics['f1']:.4f}", border=True)
    top_metrics[3].metric(
        "Train / test rows", f"{split['train_rows']} / {split['test_rows']}", border=True
    )

    callout(
        f"<b>Selected classifier: {winner}</b> - it achieved the best actual test F1-score "
        f"({winner_metrics['f1']:.4f}) and accuracy ({winner_metrics['accuracy'] * 100:.2f}%). "
        f"Selection rule: highest F1-score, then accuracy, then recall. The selected Naive Bayes "
        f"variant is <b>{results['selected_nb_variant']}</b> (chosen over the other variant using "
        f"the same rule and saved in <code>naive_bayes_model.pkl</code>).",
        "info",
    )

    # ------------------------------------------------------------------
    # 1. Classification results: KNN + Naive Bayes
    # ------------------------------------------------------------------
    section(
        "1 · Classification results: KNN and Naive Bayes",
        "Positive class = Approved. Metrics are calculated only on the test split that training never saw.",
    )
    table_col, chart_col = st.columns([1.05, 1], gap="large")
    with table_col:
        table = classification_table(results)
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config=METRIC_COLUMN_CONFIG,
            height=185,
        )
        st.caption(
            "Precision = of applications predicted Approved, how many were truly approved. "
            "Recall = of truly approved applications, how many were caught. "
            "F1-score balances precision and recall. Naive Bayes uses its better test variant "
            f"({results['selected_nb_variant']})."
        )
        st.markdown(
            '<div class="callout warn" style="margin-top:6px;">'
            '<b>Reading the results:</b> all three models catch almost every approved applicant '
            '(high recall), but they also approve some applicants who were historically rejected. '
            'The confusion matrices below show exactly where the mistakes happen.'
            '</div>',
            unsafe_allow_html=True,
        )
    with chart_col:
        st.pyplot(fig_model_accuracy(classification, selected_name=winner), width="stretch")

    matrix_columns = st.columns(3, gap="medium")
    for column, model_name in zip(matrix_columns, CLASSIFICATION_MODEL_NAMES):
        with column:
            render_confusion_matrix(model_name, classification[model_name])

    with st.expander("Beginner notes: how KNN and Naive Bayes make a prediction"):
        st.markdown(
            "- **KNN (k = 5):** stores the training rows. For a new applicant it computes distance "
            "to all training applicants after `StandardScaler` normalization and `OneHotEncoder` "
            "encoding, picks the 5 closest ones, and takes a majority vote. The approval probability "
            "is simply the fraction of those 5 neighbors who were approved.\n"
            "- **GaussianNB:** applies Bayes' theorem assuming each scaled numerical feature and "
            "each one-hot category column follows a Gaussian distribution within each class.\n"
            "- **CategoricalNB:** converts each numerical feature into 5 equal-width bins learned "
            "on the training data, encodes categories as integers, and estimates probabilities "
            "from category counts. It won the Naive Bayes comparison on test F1-score.\n"
            "- Preprocessing lives inside each `Pipeline`, so medians, modes, scaler values, bin "
            "edges and category encodings are learned from the training data only."
        )

    # ------------------------------------------------------------------
    # 2. Linear Regression results
    # ------------------------------------------------------------------
    section(
        "2 · Linear Regression: numerical prediction (not an approval classifier)",
        "Target: LoanAmount in thousands. Inputs: income, term, credit history and applicant profile. LoanAmount itself is never used as an input.",
    )
    regression = results["regression"]
    reg_metrics = st.columns(4)
    reg_metrics[0].metric("R-squared (R²)", f"{regression['r2']:.4f}", border=True)
    reg_metrics[1].metric("MAE", f"{regression['mae']:.2f} thousand", border=True)
    reg_metrics[2].metric("RMSE", f"{regression['rmse']:.2f} thousand", border=True)
    reg_metrics[3].metric(
        "Rows used (train / test)", f"{regression['n_train']} / {regression['n_test']}", border=True
    )
    callout(
        "<b>Honest interpretation:</b> R² = "
        f"{regression['r2']:.3f} means the linear model explains only about "
        f"{max(regression['r2'], 0) * 100:.0f}% of the variation in test loan amounts. The average "
        f"absolute error is about {regression['mae']:.1f} thousand. This model is a rough numerical "
        "estimator only and is never used to approve or reject an application. Rows with a missing "
        "LoanAmount are excluded from regression training rather than inventing the target.",
        "warn",
    )

    reg_chart_col, reg_info_col = st.columns([1.08, 1], gap="large")
    with reg_chart_col:
        st.pyplot(
            fig_actual_vs_predicted(
                results["raw_test"]["lr_actual"], results["raw_test"]["lr_pred"]
            ),
            width="stretch",
        )
        st.caption(
            "Each dot is a test applicant with a known LoanAmount. Dots near the dashed y = x line "
            "are accurate predictions; large vertical gaps show where the straight line misses."
        )
    with reg_info_col:
        st.markdown("**Learned equation (Y = mx + c):**")
        st.markdown(
            f'<div class="equation-box">{regression["equation"]}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Coefficients are in the original dataset units because Linear Regression does not scale "
            "its inputs. One category per categorical feature is dropped as the baseline: "
            "Married = No, Dependents = 0, Education = Graduate, Self_Employed = No, Property_Area = Rural."
        )
        linear_model = get_models()["linear_regression"]
        terms = get_linear_terms(linear_model)["terms"]
        terms_table = pd.DataFrame(terms)
        terms_table["Absolute impact"] = terms_table["coefficient"].abs()
        terms_table = (
            terms_table.sort_values("Absolute impact", ascending=False)
            .drop(columns="Absolute impact")
            .head(8)
            .round(4)
        )
        terms_table.columns = ["Feature", "Coefficient (thousand per unit)"]
        st.dataframe(
            terms_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Coefficient (thousand per unit)": st.column_config.NumberColumn(format="%.4f")
            },
        )
        st.caption("Top 8 coefficients by absolute size. Example: +0.0083 per extra unit of ApplicantIncome.")

    # ------------------------------------------------------------------
    # 3. FP-Growth association rules
    # ------------------------------------------------------------------
    section(
        "3 · FP-Growth: association rules (not a classifier)",
        "Mined from the 491 training applications only. Rules describe co-occurring patterns, not accuracy and not causation.",
    )
    fp_metrics = st.columns(4)
    fp_metrics[0].metric("Transactions mined", f"{fp_result['transaction_count']}", border=True)
    fp_metrics[1].metric("Frequent itemsets", f"{fp_result['frequent_count']:,}", border=True)
    fp_metrics[2].metric("Outcome rules", f"{fp_result['outcome_rule_count']:,}", border=True)
    fp_metrics[3].metric(
        "Short rules (≤ 3 conditions)", f"{len(fp_result['rules']):,}", border=True
    )
    callout(
        f"<b>Settings:</b> minimum support {fp_result['min_support']:.0%}, minimum confidence "
        f"{fp_result['min_confidence']:.0%}, lift &gt; 1.0, and at most "
        f"{fp_result['max_antecedent_items']} conditions per displayed rule. Support tells us how "
        "common the pattern is; confidence tells us how often the outcome follows; lift above 1 "
        "means the combination predicts the outcome better than the base rate.",
        "info",
    )

    top_for_chart = get_top_rules(fp_result["rules"], n_per_outcome=5)
    st.pyplot(fig_fp_rules(top_for_chart), width="stretch")
    st.caption(
        "Top 5 approval rules and top 5 rejection rules, ranked by lift and confidence. "
        "The bars show confidence; the label after the bar shows lift."
    )

    top_table_rules = get_top_rules(fp_result["rules"], n_per_outcome=6)
    fp_table = rules_display_table(top_table_rules, fp_result["transaction_count"])
    st.dataframe(
        fp_table,
        hide_index=True,
        width="stretch",
        height=460,
        column_config={
            "Support (%)": st.column_config.NumberColumn("Support (%)", format="%.1f"),
            "Confidence (%)": st.column_config.NumberColumn("Confidence (%)", format="%.1f"),
            "Lift": st.column_config.NumberColumn("Lift", format="%.2f"),
        },
    )

    section("What the patterns suggest")
    recommendations = build_recommendations(fp_result["rules"], max_per_outcome=2)
    rec_html = '<div class="steps-grid" style="grid-template-columns:repeat(auto-fit,minmax(310px,1fr));">'
    for recommendation in recommendations:
        rec_html += (
            f'<div class="mini-insight">'
            f'<div class="insight-title">{recommendation["outcome"]} pattern</div>'
            f'<div class="insight-text">{recommendation["text"]}</div>'
            f'</div>'
        )
    rec_html += "</div>"
    st.markdown(rec_html, unsafe_allow_html=True)
    st.caption(
        "These observations come from associations in 491 training records. They are not proof "
        "that a characteristic causes approval or rejection, and FP-Growth is not scored with "
        "classification accuracy."
    )

    # ------------------------------------------------------------------
    # 4. Roles of the four algorithms
    # ------------------------------------------------------------------
    section("4 · Classification vs regression vs association-rule mining")
    roles = pd.DataFrame(
        [
            {
                "Algorithm": "K-Nearest Neighbors (k = 5)",
                "Type": "Supervised classification",
                "What it produces": "Approved / Rejected + approval probability",
                "How it is evaluated": "Accuracy, precision, recall, F1, confusion matrix",
            },
            {
                "Algorithm": "Naive Bayes (GaussianNB & CategoricalNB)",
                "Type": "Supervised classification",
                "What it produces": "Approved / Rejected + approval probability",
                "How it is evaluated": "Accuracy, precision, recall, F1, confusion matrix",
            },
            {
                "Algorithm": "FP-Growth",
                "Type": "Association-rule mining (unsupervised)",
                "What it produces": "Frequent itemsets and rules (X → Approved / Rejected)",
                "How it is evaluated": "Support, confidence and lift (not accuracy)",
            },
            {
                "Algorithm": "Linear Regression",
                "Type": "Supervised regression",
                "What it produces": "Expected LoanAmount (a number in thousands)",
                "How it is evaluated": "R-squared, MAE, RMSE",
            },
        ]
    )
    st.dataframe(roles, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 8. Page 4 - Loan Prediction
# ---------------------------------------------------------------------------

def classifier_result_card_html(kicker, model_name, result, is_selected, note):
    """Build the HTML card shown for KNN or Naive Bayes."""
    label = result["label"]
    is_approved = label == "Approved"
    card_class = "approved" if is_approved else "rejected"
    badge_class = "badge-green" if is_approved else "badge-red"
    fill_class = "fill-green" if is_approved else "fill-red"
    approval_pct = result["approval_probability"] * 100
    selected_chip = '<span class="chip-selected">Selected model</span>' if is_selected else ""
    selected_class = " is-selected" if is_selected else ""

    return (
        f'<div class="result-card {card_class}{selected_class}">'
        f'<div class="result-top">'
        f'<div><div class="result-kicker">{kicker}</div>'
        f'<div class="result-model">{model_name}{selected_chip}</div></div>'
        f'<span class="badge {badge_class}">{label}</span>'
        f'</div>'
        f'<div class="prob-number">{approval_pct:.1f}%<small>approval probability</small></div>'
        f'<div class="prob-label">Model-estimated probability that this application is approved</div>'
        f'<div class="prob-track"><div class="prob-fill {fill_class}" '
        f'style="width:{approval_pct:.1f}%;"></div></div>'
        f'<div class="result-note">{note}</div>'
        f'</div>'
    )


def linear_result_card_html(requested_amount, predicted_amount, r2):
    """Build the HTML card for the separate Linear Regression estimate."""
    difference = predicted_amount - requested_amount
    if abs(difference) < 0.005:
        difference_text = "0.00 thousand"
        comparison_text = "Same as the requested amount"
    else:
        direction = "above" if difference > 0 else "below"
        difference_text = f"{difference:+,.2f} thousand"
        comparison_text = f"Predicted is {abs(difference):,.2f} thousand {direction} the request"

    return (
        '<div class="result-card neutral">'
        '<div class="result-top">'
        '<div><div class="result-kicker">Regression · separate numerical estimate</div>'
        '<div class="result-model">Linear Regression · Y = mx + c</div></div>'
        '<span class="badge badge-gold">Not an approval vote</span>'
        '</div>'
        '<div class="lr-grid">'
        '<div class="lr-cell"><div class="lr-label">Requested amount</div>'
        f'<div class="lr-value">{requested_amount:,.1f} thousand</div>'
        '<div class="lr-sub">LoanAmount entered in the form</div></div>'
        '<div class="lr-cell"><div class="lr-label">Expected loan amount</div>'
        f'<div class="lr-value">{predicted_amount:,.2f} thousand</div>'
        f'<div class="lr-sub">≈ {predicted_amount * 1000:,.0f} in dataset units</div></div>'
        '<div class="lr-cell"><div class="lr-label">Difference</div>'
        f'<div class="lr-value">{difference_text}</div>'
        f'<div class="lr-sub">{comparison_text}</div></div>'
        '</div>'
        '<div class="result-note">This number answers a different question from the classifiers: '
        'how large a loan would a straight-line model expect for this profile? It does not vote on '
        f'approval and is only a rough estimate (test R² = {r2:.2f}).</div>'
        '</div>'
    )


def render_prediction_result(prediction, results, fp_result):
    """Display all outputs for one prediction stored in session state."""
    knn_result = prediction["knn"]
    nb_result = prediction["nb"]
    matched = prediction["matched"]
    predicted_loan = prediction["predicted_loan"]
    requested_loan = prediction["requested_loan"]
    applicant_items = prediction["applicant_items"]

    classification = results["classification"]
    winner = results["selected_classifier"]
    winner_metrics = classification[winner]
    if winner == KNN_DISPLAY_NAME:
        selected_result = knn_result
        selected_label = f"KNN (k = {knn_result['neighbors']})"
    else:
        selected_result = nb_result
        selected_label = f"Naive Bayes ({nb_result['variant']})"

    section(
        "Prediction result",
        "Generated by the saved pipelines using the same preprocessing that was fitted on the training data.",
    )

    # Agreement banner
    agree = knn_result["label"] == nb_result["label"]
    if agree:
        verdict = knn_result["label"]
        banner = (
            f"<b>Both classifiers agree: {verdict}.</b> The selected model, "
            f"{selected_label} (best test F1 = {winner_metrics['f1']:.4f}), predicts "
            f"<b>{selected_result['label']}</b> with an estimated approval probability of "
            f"<b>{selected_result['approval_probability'] * 100:.1f}%</b>."
        )
        banner_kind = "info" if verdict == "Approved" else "warn"
    else:
        banner = (
            f"<b>The classifiers disagree.</b> KNN predicts <b>{knn_result['label']}</b> while "
            f"Naive Bayes ({nb_result['variant']}) predicts <b>{nb_result['label']}</b>. "
            f"The selected model, {selected_label} (best test F1 = {winner_metrics['f1']:.4f}), "
            f"leans <b>{selected_result['label']}</b>. Disagreement is a signal to review the "
            "application manually rather than trust either single output."
        )
        banner_kind = "warn"
    callout(banner, banner_kind)

    # Two classifier cards
    knn_approved_votes = int(round(knn_result["approval_probability"] * knn_result["neighbors"]))
    knn_rejected_votes = knn_result["neighbors"] - knn_approved_votes
    knn_note = (
        f"{knn_approved_votes} of the {knn_result['neighbors']} nearest training applicants were "
        f"approved and {knn_rejected_votes} were rejected. Estimated rejection probability: "
        f"{knn_result['rejection_probability'] * 100:.1f}%."
    )
    nb_note = (
        f"{nb_result['variant']} estimated the probabilities from category frequencies using "
        f"Bayes' theorem. Estimated rejection probability: "
        f"{nb_result['rejection_probability'] * 100:.1f}%."
    )

    card_columns = st.columns(2, gap="large")
    with card_columns[0]:
        st.markdown(
            classifier_result_card_html(
                "Classifier 1 · K-nearest neighbors",
                f"KNN (k = {knn_result['neighbors']})",
                knn_result,
                is_selected=(winner == KNN_DISPLAY_NAME),
                note=knn_note,
            ),
            unsafe_allow_html=True,
        )
    with card_columns[1]:
        st.markdown(
            classifier_result_card_html(
                f"Classifier 2 · Naive Bayes ({nb_result['variant']})",
                f"Naive Bayes · {nb_result['variant']}",
                nb_result,
                is_selected=(winner != KNN_DISPLAY_NAME),
                note=nb_note,
            ),
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:14px;"></div>', unsafe_allow_html=True)
    st.markdown(
        linear_result_card_html(requested_loan, predicted_loan, results["regression"]["r2"]),
        unsafe_allow_html=True,
    )

    # FP-Growth patterns relevant to this applicant
    section(
        "FP-Growth patterns relevant to this applicant",
        "Exact matches: every condition in the rule appears in this applicant's basket of items.",
    )
    basket_html = '<div class="basket-row">'
    for item in applicant_items:
        basket_html += f'<span class="basket-chip">{friendly_item(item)}</span>'
    basket_html += "</div>"
    st.markdown(basket_html, unsafe_allow_html=True)

    if matched.empty:
        st.info(
            "No exact FP-Growth rule matched all conditions in this applicant's basket. "
            "Here are two of the strongest general patterns from the training data instead."
        )
        fallback = get_top_rules(fp_result["rules"], n_per_outcome=2)
        st.dataframe(
            rules_display_table(fallback, fp_result["transaction_count"]),
            hide_index=True,
            width="stretch",
        )
    else:
        matched_table = rules_display_table(matched, fp_result["transaction_count"])
        st.dataframe(
            matched_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Support (%)": st.column_config.NumberColumn("Support (%)", format="%.1f"),
                "Confidence (%)": st.column_config.NumberColumn("Confidence (%)", format="%.1f"),
                "Lift": st.column_config.NumberColumn("Lift", format="%.2f"),
            },
        )
        st.caption(
            f"These rules were mined from {fp_result['transaction_count']} training applications. "
            "Confidence is the share of matching training cases with the stated outcome; lift above 1 "
            "means the pattern predicts the outcome better than the base rate. Association is not causation."
        )

    # Side-by-side comparison
    section(
        "How the classification models compare",
        "Test-set metrics for every classification model. The prediction page always shows KNN and the selected Naive Bayes variant.",
    )
    compare_col, note_col = st.columns([1.15, 1], gap="large")
    with compare_col:
        st.dataframe(
            classification_table(results),
            hide_index=True,
            width="stretch",
            column_config=METRIC_COLUMN_CONFIG,
        )
    with note_col:
        st.markdown(
            f'<div class="callout info" style="margin-top:0;">'
            f'<b>Model verdict:</b> {selected_label} predicts '
            f'<b>{selected_result["label"]}</b> for this applicant. It was selected because it has '
            f'the best test F1-score ({winner_metrics["f1"]:.4f}) across KNN, GaussianNB and '
            f'CategoricalNB. Test accuracy: {winner_metrics["accuracy"] * 100:.2f}%; test recall: '
            f'{winner_metrics["recall"] * 100:.2f}%.</div>',
            unsafe_allow_html=True,
        )

    callout(
        "<b>Important disclaimer:</b> this is an educational prediction based on patterns in 614 "
        "historical records. It is not a bank approval, a credit score or financial advice. Real "
        "lenders verify income, documents, existing debts, collateral and many other factors. Never "
        "treat a model output as a guaranteed loan decision.",
        "danger",
    )


def page_prediction():
    page_header(
        "🧾",
        "Loan Prediction",
        "Enter ten applicant details to compare KNN and Naive Bayes, see a separate Linear Regression estimate, and view relevant FP-Growth patterns.",
    )

    if not models_available():
        callout(
            "<b>Saved models were not found.</b> Run <code>python model_comparison.py</code> "
            "in the project folder to train and save the models, then reload this page.",
            "danger",
        )
        st.code("python model_comparison.py", language="powershell")
        return

    models = get_models()
    results = get_evaluation_results()
    fp_result = get_fp_result()

    callout(
        "<b>How your input is processed:</b> the ten values are placed into a one-row DataFrame "
        "and passed through each saved <code>Pipeline</code>. Imputation, scaling, binning, encoding "
        "and the trained model happen in the same order as during training, so there is no mismatch. "
        "Credit History is the only field not in the classic 0/1 numeric format on the form, so the "
        "dropdown maps Good → 1 and Poor → 0.",
        "info",
    )

    with st.expander("Sample profiles to try (inputs only - submit the form to see predictions)"):
        profiles = pd.DataFrame(
            [
                {
                    "Profile": "Salaried graduate, good credit",
                    "ApplicantIncome": 5000, "CoapplicantIncome": 1500, "LoanAmount": 120,
                    "LoanAmountTerm": 360, "CreditHistory": "Good (1)", "Education": "Graduate",
                    "Employment": "Salaried", "MaritalStatus": "Married", "Dependents": "1",
                    "PropertyArea": "Semiurban",
                },
                {
                    "Profile": "Same profile, poor credit history",
                    "ApplicantIncome": 5000, "CoapplicantIncome": 1500, "LoanAmount": 120,
                    "LoanAmountTerm": 360, "CreditHistory": "Poor (0)", "Education": "Graduate",
                    "Employment": "Salaried", "MaritalStatus": "Married", "Dependents": "1",
                    "PropertyArea": "Semiurban",
                },
                {
                    "Profile": "Low-income self-employed applicant",
                    "ApplicantIncome": 1800, "CoapplicantIncome": 0, "LoanAmount": 90,
                    "LoanAmountTerm": 360, "CreditHistory": "Good (1)", "Education": "Not Graduate",
                    "Employment": "Self-Employed", "MaritalStatus": "Unmarried", "Dependents": "0",
                    "PropertyArea": "Rural",
                },
                {
                    "Profile": "High-income family, large loan",
                    "ApplicantIncome": 12000, "CoapplicantIncome": 3000, "LoanAmount": 250,
                    "LoanAmountTerm": 360, "CreditHistory": "Good (1)", "Education": "Graduate",
                    "Employment": "Salaried", "MaritalStatus": "Married", "Dependents": "2",
                    "PropertyArea": "Urban",
                },
            ]
        )
        st.dataframe(profiles, hide_index=True, width="stretch")
        st.caption(
            "LoanAmount and LoanAmountTerm are in the dataset units: LoanAmount in thousands "
            "(120 = 120,000) and term in months (360 = 30 years)."
        )

    # ---- Applicant input form ----
    with st.form("loan_prediction_form"):
        left_col, right_col = st.columns(2, gap="large")

        with left_col:
            st.markdown("**Income and loan details**")
            applicant_income = st.number_input(
                "1. Applicant Income (monthly)",
                min_value=100, max_value=1000000, value=5000, step=500,
                help="Monthly income of the primary applicant. Dataset training range: 150 to 81,000.",
                key="form_applicant_income",
            )
            coapplicant_income = st.number_input(
                "2. Co-applicant Income (monthly)",
                min_value=0, max_value=1000000, value=1500, step=500,
                help="Monthly income of the co-applicant. Use 0 if there is no co-applicant.",
                key="form_coapplicant_income",
            )
            loan_amount = st.number_input(
                "3. Loan Amount (thousands)",
                min_value=1, max_value=5000, value=120, step=5,
                help="Requested loan amount in thousands. Enter 120 for 120,000. Dataset training range: 9 to 700.",
                key="form_loan_amount",
            )
            loan_amount_term = st.number_input(
                "4. Loan Amount Term (months)",
                min_value=12, max_value=600, value=360, step=12,
                help="Repayment period in months. 360 months = 30 years.",
                key="form_loan_amount_term",
            )
            credit_label = st.selectbox(
                "5. Credit History",
                options=["Good (1) - past loans repaid", "Poor (0) - past repayment issues"],
                index=0,
                help="Credit history 1 means a good repayment record; 0 means poor or no record.",
                key="form_credit_history",
            )
            credit_history = 1 if credit_label.startswith("Good") else 0

        with right_col:
            st.markdown("**Applicant profile**")
            education = st.selectbox(
                "6. Education",
                options=["Graduate", "Not Graduate"],
                key="form_education",
            )
            employment_label = st.selectbox(
                "7. Employment Status",
                options=["Salaried", "Self-Employed"],
                help="Salaried maps to Self_Employed = No; Self-Employed maps to Self_Employed = Yes.",
                key="form_employment",
            )
            self_employed = "No" if employment_label == "Salaried" else "Yes"
            marital_label = st.selectbox(
                "8. Marital Status",
                options=["Married", "Unmarried"],
                key="form_marital_status",
            )
            married = "Yes" if marital_label == "Married" else "No"
            dependents = st.selectbox(
                "9. Number of Dependents",
                options=["0", "1", "2", "3+"],
                index=1,  # default "1" so the form matches the sample applicant
                key="form_dependents",
            )
            property_area = st.selectbox(
                "10. Property Area",
                options=["Semiurban", "Urban", "Rural"],
                key="form_property_area",
                help="Location type of the property: Semiurban, Urban or Rural.",
            )

        submitted = st.form_submit_button(
            "Predict Loan Application", type="primary", width="stretch"
        )

    if submitted:
        try:
            applicant_df = create_applicant_dataframe(
                applicant_income=applicant_income,
                coapplicant_income=coapplicant_income,
                loan_amount=loan_amount,
                loan_amount_term=loan_amount_term,
                credit_history=credit_history,
                education=education,
                self_employed=self_employed,
                married=married,
                dependents=dependents,
                property_area=property_area,
            )
        except ValueError as error:
            st.session_state.pop("loan_prediction_result", None)
            st.error(f"Invalid input: {error}")
        else:
            knn_result = predict_knn(models["knn"], applicant_df)
            nb_result = predict_naive_bayes(models["naive_bayes"], applicant_df)
            predicted_loan = predict_linear_regression(models["linear_regression"], applicant_df)
            applicant_items = build_applicant_items(applicant_df)
            matched_rules = get_relevant_rules(
                applicant_items, fp_result["rules"], top_n=6
            )
            st.session_state["loan_prediction_result"] = {
                "knn": knn_result,
                "nb": nb_result,
                "predicted_loan": predicted_loan,
                "requested_loan": float(loan_amount),
                "applicant_items": applicant_items,
                "matched": matched_rules,
            }

    saved_prediction = st.session_state.get("loan_prediction_result")
    if saved_prediction is not None:
        render_prediction_result(saved_prediction, results, fp_result)
    else:
        st.caption(
            "The form starts with a sample applicant so you can try the system immediately: "
            "income 5,000 + 1,500, loan 120 thousand for 360 months, good credit, graduate, "
            "salaried, married, 1 dependent, semiurban property. Change any field and press "
            "Predict Loan Application."
        )


# ---------------------------------------------------------------------------
# 9. Page 5 - Analytics Dashboard
# ---------------------------------------------------------------------------

def _approval_rate(subset):
    """Return approval rate as a percentage, or 0 for an empty subset."""
    if len(subset) == 0:
        return 0.0
    return float((subset["Loan_Status"] == "Y").mean() * 100)


def _mean_or_zero(series):
    """Return the mean of a numeric series, or 0 when empty."""
    cleaned = series.dropna()
    return float(cleaned.mean()) if len(cleaned) else 0.0


def page_analytics():
    page_header(
        "📈",
        "Analytics Dashboard",
        "Explore approval statistics, income patterns, applicant profiles and model evaluation charts from the project data.",
    )

    analysis = get_analysis_data()

    filter_col, spacer_col = st.columns([1, 2.6])
    with filter_col:
        area_choice = st.selectbox(
            "Property area filter",
            options=["All areas", "Urban", "Semiurban", "Rural"],
            key="analytics_area_filter",
        )
    filtered = (
        analysis
        if area_choice == "All areas"
        else analysis[analysis["Property_Area"] == area_choice].copy()
    )

    total = len(filtered)
    approved_total = int((filtered["Loan_Status"] == "Y").sum())
    rejected_total = total - approved_total
    approval_rate = approved_total / total * 100 if total else 0
    avg_loan = _mean_or_zero(filtered["LoanAmount"])
    avg_total_income = _mean_or_zero(filtered["ApplicantIncome"] + filtered["CoapplicantIncome"])

    # KPI cards
    kpi = st.columns(5)
    kpi[0].metric("Applications", f"{total:,}", border=True)
    kpi[1].metric("Approved", f"{approved_total:,}", border=True)
    kpi[2].metric("Rejected", f"{rejected_total:,}", border=True)
    kpi[3].metric("Approval rate", f"{approval_rate:.1f}%", border=True)
    kpi[4].metric("Avg. loan amount", f"{avg_loan:.1f} thousand", border=True)
    st.caption(
        f"View: {area_choice}. Average total monthly income: {avg_total_income:,.0f}. "
        "Charts use all cleaned applications with missing feature values filled for display only."
    )

    # Data-driven insight cards
    good_credit = filtered[filtered["Credit_History"] == 1]
    poor_credit = filtered[filtered["Credit_History"] == 0]
    graduates = filtered[filtered["Education"] == "Graduate"]
    non_graduates = filtered[filtered["Education"] == "Not Graduate"]
    approved_group = filtered[filtered["Loan_Status"] == "Y"]
    rejected_group = filtered[filtered["Loan_Status"] == "N"]

    income_approved = _mean_or_zero(
        approved_group["ApplicantIncome"] + approved_group["CoapplicantIncome"]
    )
    income_rejected = _mean_or_zero(
        rejected_group["ApplicantIncome"] + rejected_group["CoapplicantIncome"]
    )

    insight_columns = st.columns(3, gap="medium")
    insights = [
        (
            "Credit history",
            f"Applicants with good credit history were approved {_approval_rate(good_credit):.1f}% "
            f"of the time (n = {len(good_credit)}), compared with {_approval_rate(poor_credit):.1f}% "
            f"for poor credit history (n = {len(poor_credit)}).",
        ),
        (
            "Education",
            f"Graduates had an approval rate of {_approval_rate(graduates):.1f}% "
            f"(n = {len(graduates)}), compared with {_approval_rate(non_graduates):.1f}% for "
            f"not-graduate applicants (n = {len(non_graduates)}).",
        ),
        (
            "Income",
            f"Approved applicants had an average total monthly income of {income_approved:,.0f}, "
            f"compared with {income_rejected:,.0f} for rejected applicants in this view.",
        ),
    ]
    for column, (title, text) in zip(insight_columns, insights):
        with column:
            st.markdown(
                f'<div class="mini-insight"><div class="insight-title">{title}</div>'
                f'<div class="insight-text">{text}</div></div>',
                unsafe_allow_html=True,
            )
    st.caption("These are descriptive comparisons from historical data, not proof of cause and effect.")

    # Charts 1 and 4
    section("Approval statistics and credit history")
    row1_left, row1_right = st.columns(2, gap="large")
    with row1_left:
        st.pyplot(fig_loan_status_bar(filtered), width="stretch")
        st.caption("Chart 1 · Counts and percentages of Approved vs Rejected applications.")
    with row1_right:
        st.pyplot(fig_credit_history_bar(filtered), width="stretch")
        st.caption("Chart 4 · Grouped counts of Approved and Rejected applications by credit history.")

    # Charts 2 and 3
    section(
        "Income and education analysis",
        "How income and education relate to requested loan amounts and approval outcomes.",
    )
    row2_left, row2_right = st.columns([1.12, 0.88], gap="large")
    with row2_left:
        st.pyplot(fig_income_loan_scatter(filtered), width="stretch")
        st.caption(
            "Chart 2 · Total monthly income (Applicant + Co-applicant) vs LoanAmount. "
            "The x-axis uses a log scale so both typical and high incomes are visible."
        )
    with row2_right:
        st.pyplot(fig_education_pie(filtered), width="stretch")
        st.caption(
            "Chart 3 · Share of Graduate vs Not Graduate applicants among approved cases. "
            "The centre shows the number of approved applications in this view."
        )

    # Chart 6, income chart and income table
    section("Loan amount distribution and income summary")
    row3_left, row3_right = st.columns(2, gap="large")
    with row3_left:
        st.pyplot(fig_loan_amount_histogram(filtered), width="stretch")
        st.caption(
            "Chart 6 · Histogram of LoanAmount with overlapping Approved and Rejected groups; "
            "the dashed line marks the overall mean."
        )
    with row3_right:
        st.pyplot(fig_income_by_status(filtered), width="stretch")
        st.caption("Average total monthly income (Applicant + Co-applicant) for each loan outcome.")

    income_rows = []
    for label, code in [("Approved", "Y"), ("Rejected", "N")]:
        subset = filtered[filtered["Loan_Status"] == code]
        total_income = subset["ApplicantIncome"] + subset["CoapplicantIncome"]
        income_rows.append(
            {
                "Group": label,
                "Applications": int(len(subset)),
                "Avg. Applicant Income": round(_mean_or_zero(subset["ApplicantIncome"]), 0),
                "Avg. Co-applicant Income": round(_mean_or_zero(subset["CoapplicantIncome"]), 0),
                "Avg. Total Income": round(_mean_or_zero(total_income), 0),
                "Median Total Income": round(float(total_income.median()) if len(total_income) else 0, 0),
            }
        )
    income_table = pd.DataFrame(income_rows)
    st.dataframe(
        income_table,
        hide_index=True,
        width="stretch",
        column_config={
            "Applications": st.column_config.NumberColumn("Applications", format="%d"),
            "Avg. Applicant Income": st.column_config.NumberColumn(format="%.0f"),
            "Avg. Co-applicant Income": st.column_config.NumberColumn(format="%.0f"),
            "Avg. Total Income": st.column_config.NumberColumn(format="%.0f"),
            "Median Total Income": st.column_config.NumberColumn(format="%.0f"),
        },
    )

    # Model evaluation charts
    section(
        "Model evaluation charts",
        "These metrics always use the held-out 123-row test set and do not change with the property-area filter above.",
    )
    if not models_available():
        callout(
            "<b>Model charts are unavailable.</b> Run <code>python model_comparison.py</code> "
            "to train and save the models first.",
            "warn",
        )
    else:
        results = get_evaluation_results()
        eval_left, eval_right = st.columns(2, gap="large")
        with eval_left:
            st.pyplot(
                fig_model_accuracy(
                    results["classification"], selected_name=results["selected_classifier"]
                ),
                width="stretch",
            )
            st.caption(
                "Chart 5 · Test accuracy of KNN (k = 5), GaussianNB and CategoricalNB. "
                f"Selected classifier: {results['selected_classifier']}."
            )
        with eval_right:
            st.pyplot(fig_metric_comparison(results["classification"]), width="stretch")
            st.caption(
                "Precision, recall and F1-score side by side. High recall with lower precision means "
                "the models miss few approved applicants but approve some who were actually rejected."
            )

        table_col, note_col = st.columns([1.2, 1], gap="large")
        with table_col:
            st.dataframe(
                classification_table(results),
                hide_index=True,
                width="stretch",
                column_config=METRIC_COLUMN_CONFIG,
            )
        with note_col:
            best = results["selected_classifier"]
            best_metrics = results["classification"][best]
            callout(
                f"<b>Best test performance:</b> {best} with accuracy "
                f"{best_metrics['accuracy'] * 100:.2f}%, precision "
                f"{best_metrics['precision'] * 100:.2f}%, recall "
                f"{best_metrics['recall'] * 100:.2f}% and F1-score {best_metrics['f1']:.4f}. "
                f"Linear Regression is evaluated separately (R² = {results['regression']['r2']:.3f}) "
                "and FP-Growth rules are shown on the Machine Learning Models page.",
                "info",
            )

    st.caption(
        "Looking for the FP-Growth association-rule chart? Open Machine Learning Models → "
        "FP-Growth association rules."
    )


# ---------------------------------------------------------------------------
# 10. Sidebar navigation and app entry point
# ---------------------------------------------------------------------------

PAGE_OPTIONS = [
    ("home", "🏠  Home"),
    ("dataset", "📊  Dataset Analysis"),
    ("models", "🤖  Machine Learning Models"),
    ("predict", "🧾  Loan Prediction"),
    ("analytics", "📈  Analytics Dashboard"),
]


def render_sidebar():
    """Draw the custom sidebar and return the selected page key."""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">'
            '<div class="brand-mark">LIQ</div>'
            '<div><div class="brand-name">LoanIQ</div>'
            '<div class="brand-tag">ML Loan Approval Lab</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="nav-label">WORKSPACE</div>', unsafe_allow_html=True)

        labels = [label for _, label in PAGE_OPTIONS]
        label_to_key = {label: key for key, label in PAGE_OPTIONS}
        selected_label = st.radio(
            "Navigation",
            options=labels,
            label_visibility="collapsed",
            key="main_navigation",
            width="stretch",
        )
        page_key = label_to_key[selected_label]

        st.markdown(
            '<hr style="border:none;border-top:1px solid rgba(255,255,255,0.10);margin:16px 0;">',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sidebar-note">'
            '<div class="note-title">Project pipeline</div>'
            '<div class="note-text">'
            'Clean with pandas → safe 80/20 split → pipeline training → test-set evaluation → '
            'interactive prediction. FP-Growth patterns are mined from training data only.'
            '</div></div>'
            '<div class="sidebar-foot">'
            'Educational machine learning project.<br>'
            'Predictions are statistical estimates and never guarantee bank approval.'
            '</div>',
            unsafe_allow_html=True,
        )
        return page_key


def render_footer():
    """Small footer shown at the bottom of every page."""
    st.markdown(
        '<div class="app-footer">'
        '<b>LoanIQ · AI-Based Loan Approval Prediction System</b> &nbsp;|&nbsp; '
        'Python · pandas · NumPy · Matplotlib · scikit-learn · mlxtend · Streamlit<br>'
        'Built for learning. Model outputs do not guarantee a real loan approval and are not financial advice.'
        '</div>',
        unsafe_allow_html=True,
    )


def main():
    page = render_sidebar()
    if page == "home":
        page_home()
    elif page == "dataset":
        page_dataset_analysis()
    elif page == "models":
        page_models()
    elif page == "predict":
        page_prediction()
    elif page == "analytics":
        page_analytics()
    render_footer()


if __name__ == "__main__":
    main()

