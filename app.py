# =============================================================================
# MedAssist AI — Clinical Decision Support Platform
# Production-grade Streamlit UI  |  YOLOv8 Blood Cell Detection Integrated
#
# Architecture:
#   - BloodAnalyzer (from analyze_blood.py) is cached as a Streamlit resource
#   - Real model outputs replace all stubs in the Blood Analysis page
#   - Session state drives all conditional rendering
#   - All other pages (CBC, X-Ray, History, Settings) preserved unchanged
#
# Requirements:
#   pip install streamlit ultralytics pillow pandas numpy
#
# Run:
#   streamlit run app.py
#   streamlit run app.py -- --model weights/best.pt   # custom weights path
# =============================================================================

from __future__ import annotations

import io
import logging
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Resolve model path from CLI args (streamlit passes args after "--")
# Default: weights/best.pt relative to this file
# ---------------------------------------------------------------------------
_DEFAULT_MODEL = Path(__file__).parent / "weights" / "best.pt"
try:
    _idx = sys.argv.index("--")
    _MODEL_PATH = Path(sys.argv[_idx + 1]) if _idx + 1 < len(sys.argv) else _DEFAULT_MODEL
except ValueError:
    _MODEL_PATH = _DEFAULT_MODEL

# =============================================================================
# CONFIGURATION
# =============================================================================

APP_TITLE    = "MedAssist AI"
APP_SUBTITLE = "AI-assisted analysis of pathology reports and medical imaging."

NAV_PAGES = [
    {"id": "dashboard",       "label": "Dashboard"},
    {"id": "blood_analysis",  "label": "Blood Analysis"},
    {"id": "cbc_reports",     "label": "CBC Reports"},
    {"id": "chest_xray",      "label": "Chest X-Ray"},
    {"id": "patient_history", "label": "Patient History"},
    {"id": "settings",        "label": "Settings"},
]

TOKENS = {
    "bg":             "#F8FAFC",
    "surface":        "#FFFFFF",
    "primary":        "#2563EB",
    "primary_light":  "#EFF6FF",
    "success":        "#16A34A",
    "success_light":  "#F0FDF4",
    "warning":        "#D97706",
    "warning_light":  "#FFFBEB",
    "critical":       "#DC2626",
    "critical_light": "#FEF2F2",
    "border":         "#E2E8F0",
    "text":           "#0F172A",
    "text_secondary": "#64748B",
    "sidebar_bg":     "#0F172A",
}

# Clinical reference ranges for automated flagging of YOLO counts
# Values represent cells visible in a standard high-power field (40x)
CELL_REFERENCE = {
    "rbc":      {"label": "RBC",      "unit": "cells / HPF", "low": 200, "high": 600},
    "wbc":      {"label": "WBC",      "unit": "cells / HPF", "low": 4,   "high": 11},
    "platelet": {"label": "Platelet", "unit": "cells / HPF", "low": 15,  "high": 50},
}

# =============================================================================
# PAGE SETUP
# =============================================================================

st.set_page_config(
    page_title=f"{APP_TITLE} — Clinical Decision Support",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# YOLO MODEL — cached so weights load only once per session
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_blood_analyzer(model_path: str):
    """
    Load BloodAnalyzer once and cache it for the lifetime of the Streamlit
    process.  Returns (analyzer, error_message).
    """
    try:
        from analyze_blood import BloodAnalyzer, ModelLoadError
        analyzer = BloodAnalyzer(model_path=model_path, confidence_threshold=0.25)
        return analyzer, None
    except ImportError:
        return None, "analyze_blood.py not found. Place it in the same directory as app.py."
    except Exception as exc:
        return None, str(exc)


def get_analyzer():
    """Return cached analyzer or (None, error_str)."""
    return load_blood_analyzer(str(_MODEL_PATH))


# =============================================================================
# GLOBAL CSS
# =============================================================================

def inject_global_css() -> None:
    t = TOKENS
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
    color: {t['text']};
    background-color: {t['bg']};
}}

#MainMenu, footer, header {{ visibility: hidden; height: 0; }}
.stDeployButton {{ display: none; }}
div[data-testid="stDecoration"] {{ display: none; }}

.main .block-container {{
    padding: 0 2.5rem 3rem 2.5rem;
    max-width: 1440px;
}}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background-color: {t['sidebar_bg']};
    border-right: 1px solid #1E293B;
}}
section[data-testid="stSidebar"] > div:first-child {{ padding-top: 0; }}
section[data-testid="stSidebar"] * {{ color: #CBD5E1 !important; }}
section[data-testid="stSidebar"] .stRadio > label {{ display: none; }}
section[data-testid="stSidebar"] .stRadio > div {{ gap: 2px; flex-direction: column; }}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {{
    display: flex !important; align-items: center;
    padding: 9px 16px; border-radius: 6px;
    font-size: 13.5px; font-weight: 500;
    cursor: pointer; transition: background 0.15s; border: none;
}}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {{
    background: rgba(255,255,255,0.06) !important;
}}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label[data-checked="true"] {{
    background: rgba(37,99,235,0.18) !important;
}}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label[data-checked="true"] p {{
    color: #93C5FD !important;
}}
section[data-testid="stSidebar"] hr {{ border-color: #1E293B !important; margin: 12px 0; }}

/* ── File uploader ── */
[data-testid="stFileUploader"] {{
    background: {t['surface']};
    border: 1.5px dashed {t['border']};
    border-radius: 8px;
    transition: border-color 0.2s;
}}
[data-testid="stFileUploader"]:hover {{ border-color: {t['primary']}; }}
[data-testid="stFileUploader"] section {{ padding: 20px 16px; }}
[data-testid="stFileUploader"] label {{
    font-size: 13px !important; color: {t['text_secondary']} !important;
}}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {{
    border: 1px solid {t['border']}; border-radius: 8px; overflow: hidden;
}}
[data-testid="stDataFrame"] thead tr th {{
    background: {t['bg']} !important;
    font-size: 11px !important; font-weight: 600 !important;
    text-transform: uppercase; letter-spacing: 0.06em;
    color: {t['text_secondary']} !important;
    padding: 10px 14px !important; border-bottom: 1px solid {t['border']} !important;
}}
[data-testid="stDataFrame"] tbody tr td {{
    font-size: 13.5px !important; color: {t['text']} !important;
    padding: 10px 14px !important; border-bottom: 1px solid #F1F5F9 !important;
}}
[data-testid="stDataFrame"] tbody tr:hover td {{ background: {t['bg']} !important; }}

/* ── Form inputs ── */
div[data-baseweb="select"] > div {{
    border-color: {t['border']} !important;
    background: {t['surface']} !important;
    border-radius: 6px !important; font-size: 14px !important;
}}
.stTextInput input, .stTextArea textarea {{
    border-color: {t['border']} !important;
    border-radius: 6px !important; font-size: 14px !important;
}}
.stTextInput input:focus, .stTextArea textarea:focus {{
    border-color: {t['primary']} !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.12) !important;
}}
.stButton > button {{
    background: {t['primary']}; color: #fff;
    border: none; border-radius: 6px;
    font-size: 13.5px; font-weight: 500; padding: 8px 18px;
    transition: background 0.15s;
}}
.stButton > button:hover {{ background: #1D4ED8; color: #fff; }}

/* ── Progress / spinner ── */
.stProgress > div > div > div {{ background-color: {t['primary']} !important; }}

/* ── Design tokens ── */
.ma-card {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 10px; padding: 24px; margin-bottom: 20px;
}}
.ma-section-header {{
    font-size: 14px; font-weight: 600; color: {t['text']};
    letter-spacing: -0.01em; margin: 0 0 18px 0;
    padding-bottom: 14px; border-bottom: 1px solid {t['border']};
    display: flex; align-items: center; gap: 8px;
}}
.ma-section-header .label-chip {{
    font-size: 10px; font-weight: 600; letter-spacing: 0.07em;
    text-transform: uppercase; color: {t['primary']};
    background: {t['primary_light']}; padding: 2px 8px; border-radius: 20px;
}}

/* ── KPI cards ── */
.kpi-card {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 10px; padding: 20px 22px;
}}
.kpi-label {{
    font-size: 11.5px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.07em; color: {t['text_secondary']}; margin-bottom: 10px;
}}
.kpi-value {{
    font-size: 30px; font-weight: 700; color: {t['text']};
    letter-spacing: -0.02em; line-height: 1;
}}
.kpi-value.placeholder {{ color: {t['border']}; }}
.kpi-sub {{ font-size: 12px; color: {t['text_secondary']}; margin-top: 8px; }}

/* ── Cell count KPI (larger, coloured accent) ── */
.cell-kpi {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 10px; padding: 22px 20px 18px 20px;
    position: relative; overflow: hidden;
}}
.cell-kpi .ck-accent {{
    position: absolute; top: 0; left: 0; right: 0; height: 3px; border-radius: 10px 10px 0 0;
}}
.cell-kpi .ck-label {{
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; color: {t['text_secondary']}; margin-bottom: 12px;
}}
.cell-kpi .ck-value {{
    font-size: 36px; font-weight: 700; letter-spacing: -0.03em; line-height: 1;
    color: {t['text']};
}}
.cell-kpi .ck-unit {{
    font-size: 12px; font-weight: 500; color: {t['text_secondary']};
    margin-top: 6px;
}}
.cell-kpi .ck-status {{
    margin-top: 10px;
}}

/* ── Badges ── */
.badge {{
    display: inline-block; font-size: 11px; font-weight: 600;
    padding: 3px 10px; border-radius: 20px; white-space: nowrap;
}}
.badge-normal   {{ background: {t['success_light']}; color: {t['success']}; }}
.badge-warning  {{ background: {t['warning_light']}; color: {t['warning']}; }}
.badge-critical {{ background: {t['critical_light']}; color: {t['critical']}; }}
.badge-pending  {{ background: {t['bg']}; color: {t['text_secondary']}; border: 1px solid {t['border']}; }}
.badge-info     {{ background: {t['primary_light']}; color: {t['primary']}; }}

/* ── Result rows ── */
.result-row {{
    display: grid; grid-template-columns: 160px 1fr 90px 90px;
    align-items: center; gap: 16px;
    padding: 11px 0; border-bottom: 1px solid #F1F5F9;
}}
.result-row:last-child {{ border-bottom: none; }}
.rr-label {{ font-size: 13.5px; font-weight: 500; color: {t['text']}; }}
.rr-bar-wrap {{ background: #F1F5F9; border-radius: 99px; height: 5px; overflow: hidden; }}
.rr-bar {{ height: 5px; border-radius: 99px; }}
.rr-val {{ font-size: 13px; color: {t['text']}; font-variant-numeric: tabular-nums; text-align: right; }}
.rr-ref {{ font-size: 11px; color: {t['text_secondary']}; }}

/* ── Confidence meter ── */
.conf-meter {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 10px; padding: 20px 22px;
}}
.conf-track {{
    background: #F1F5F9; border-radius: 99px; height: 8px;
    overflow: hidden; margin: 10px 0 6px 0;
}}
.conf-fill {{
    height: 8px; border-radius: 99px;
    background: linear-gradient(90deg, {t['primary']}, #60A5FA);
    transition: width 0.4s ease;
}}
.conf-labels {{
    display: flex; justify-content: space-between;
    font-size: 11px; color: {t['text_secondary']};
}}

/* ── Insight blocks ── */
.insight-block {{
    border-left: 3px solid {t['border']}; padding: 12px 16px;
    margin-bottom: 10px; border-radius: 0 6px 6px 0; background: {t['bg']};
}}
.insight-block.info     {{ border-left-color: {t['primary']};  background: {t['primary_light']}; }}
.insight-block.warning  {{ border-left-color: {t['warning']};  background: {t['warning_light']}; }}
.insight-block.critical {{ border-left-color: {t['critical']}; background: {t['critical_light']}; }}
.insight-block.success  {{ border-left-color: {t['success']};  background: {t['success_light']}; }}
.ib-title {{ font-size: 13px; font-weight: 600; color: {t['text']}; margin-bottom: 5px; }}
.ib-body  {{ font-size: 13px; color: {t['text_secondary']}; line-height: 1.6; }}

/* ── Empty state ── */
.empty-state {{ text-align: center; padding: 48px 32px; color: {t['text_secondary']}; }}
.es-title {{ font-size: 15px; font-weight: 600; color: {t['text']}; margin-bottom: 6px; }}
.es-body  {{ font-size: 13.5px; line-height: 1.6; }}

/* ── Upload card ── */
.upload-card {{
    background: {t['surface']}; border: 1px solid {t['border']};
    border-radius: 10px; padding: 20px 20px 0 20px;
}}
.uc-title {{ font-size: 13.5px; font-weight: 600; color: {t['text']}; margin-bottom: 4px; }}
.uc-desc  {{ font-size: 12.5px; color: {t['text_secondary']}; margin-bottom: 14px; line-height: 1.5; }}
.uc-meta  {{ font-size: 11px; color: {t['text_secondary']}; margin-top: 4px; padding-bottom: 14px; }}

/* ── Patient strip ── */
.pt-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 0; }}
.pt-field {{ padding: 14px 20px; border-right: 1px solid {t['border']}; }}
.pt-field:last-child {{ border-right: none; }}
.pt-key {{
    font-size: 11px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.07em; color: {t['text_secondary']}; margin-bottom: 5px;
}}
.pt-val {{ font-size: 14px; font-weight: 600; color: {t['text']}; }}

/* ── Top nav ── */
.topnav {{
    background: {t['surface']}; border-bottom: 1px solid {t['border']};
    padding: 18px 2.5rem 16px 2.5rem;
    margin-bottom: 28px; margin-left: -2.5rem; margin-right: -2.5rem;
}}
.topnav h1 {{
    font-size: 20px; font-weight: 700; color: {t['text']};
    letter-spacing: -0.02em; margin: 0; line-height: 1.2;
}}
.tn-sub  {{ font-size: 13px; color: {t['text_secondary']}; margin-top: 2px; }}
.tn-badge {{
    font-size: 11px; font-weight: 600; background: {t['primary_light']};
    color: {t['primary']}; padding: 3px 10px; border-radius: 20px;
}}
.ma-divider {{ border: none; border-top: 1px solid {t['border']}; margin: 20px 0; }}

/* ── Model status pill ── */
.model-pill {{
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11.5px; font-weight: 600;
    padding: 4px 12px; border-radius: 20px;
}}
.model-pill.ready  {{ background: {t['success_light']}; color: {t['success']}; }}
.model-pill.error  {{ background: {t['critical_light']}; color: {t['critical']}; }}
.model-pill.absent {{ background: {t['warning_light']}; color: {t['warning']}; }}
.model-dot {{
    width: 7px; height: 7px; border-radius: 50%; display: inline-block;
}}
.dot-ready  {{ background: {t['success']}; }}
.dot-error  {{ background: {t['critical']}; }}
.dot-absent {{ background: {t['warning']}; }}

/* ── Image comparison strip ── */
.img-label {{
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.07em; color: {t['text_secondary']};
    margin-bottom: 8px;
}}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# SVG ICONS
# =============================================================================

ICONS = {
    "microscope": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <path d="M6 18h12M9 2v8l2 2-5 5h10L11 12l2-2V2H9z"
            stroke="#2563EB" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>""",
    "document": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8l-6-6z"
            stroke="#2563EB" stroke-width="1.5" stroke-linejoin="round"/>
        <path d="M14 2v6h6M16 13H8M16 17H8M10 9H8"
            stroke="#2563EB" stroke-width="1.5" stroke-linecap="round"/>
        </svg>""",
    "lungs": """<svg width="20" height="20" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <path d="M12 4v8M8 8C5 9 3 12 3 15c0 2.2 1.8 4 4 4s3-1 4-3V8
                 M16 8c3 1 5 4 5 7c0 2.2-1.8 4-4 4s-3-1-4-3V8"
            stroke="#2563EB" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>""",
    "chart": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"
            stroke="#2563EB" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>""",
    "insight": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <circle cx="12" cy="12" r="10" stroke="#2563EB" stroke-width="1.5"/>
        <line x1="12" y1="8" x2="12" y2="12" stroke="#2563EB" stroke-width="2" stroke-linecap="round"/>
        <circle cx="12" cy="16" r="1" fill="#2563EB"/>
        </svg>""",
    "user": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"
            stroke="#2563EB" stroke-width="1.5" stroke-linecap="round"/>
        <circle cx="12" cy="7" r="4" stroke="#2563EB" stroke-width="1.5"/>
        </svg>""",
    "table": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <rect x="3" y="3" width="18" height="18" rx="2" stroke="#2563EB" stroke-width="1.5"/>
        <line x1="3" y1="9" x2="21" y2="9" stroke="#2563EB" stroke-width="1.5"/>
        <line x1="3" y1="15" x2="21" y2="15" stroke="#2563EB" stroke-width="1.5"/>
        <line x1="9" y1="9" x2="9" y2="21" stroke="#2563EB" stroke-width="1.5"/>
        </svg>""",
    "no_data": """<svg width="38" height="38" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <circle cx="12" cy="12" r="10" stroke="#CBD5E1" stroke-width="1.2"/>
        <line x1="8" y1="8" x2="16" y2="16" stroke="#CBD5E1" stroke-width="1.2" stroke-linecap="round"/>
        <line x1="16" y1="8" x2="8" y2="16" stroke="#CBD5E1" stroke-width="1.2" stroke-linecap="round"/>
        </svg>""",
    "upload": """<svg width="38" height="38" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <polyline points="16 16 12 12 8 16" stroke="#CBD5E1" stroke-width="1.2"
            stroke-linecap="round" stroke-linejoin="round"/>
        <line x1="12" y1="12" x2="12" y2="21" stroke="#CBD5E1" stroke-width="1.2" stroke-linecap="round"/>
        <path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"
            stroke="#CBD5E1" stroke-width="1.2" stroke-linecap="round"/>
        </svg>""",
    "logo": """<svg width="22" height="22" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <circle cx="12" cy="12" r="10" fill="#2563EB" fill-opacity="0.15"/>
        <path d="M13 7h-2v4H7v2h4v4h2v-4h4v-2h-4z" fill="#2563EB"/>
        </svg>""",
    "cell": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <circle cx="12" cy="12" r="9" stroke="#2563EB" stroke-width="1.5"/>
        <circle cx="12" cy="12" r="4" stroke="#2563EB" stroke-width="1.5" stroke-dasharray="2 2"/>
        </svg>""",
    "clock": """<svg width="16" height="16" viewBox="0 0 24 24" fill="none"
        xmlns="http://www.w3.org/2000/svg">
        <circle cx="12" cy="12" r="10" stroke="#64748B" stroke-width="1.5"/>
        <polyline points="12 6 12 12 16 14" stroke="#64748B" stroke-width="1.5" stroke-linecap="round"/>
        </svg>""",
}


# =============================================================================
# SESSION STATE
# =============================================================================

def init_session_state() -> None:
    defaults = {
        "patient_name":    "",
        "patient_id":      "",
        "patient_age":     "",
        "patient_gender":  "Select",
        # file objects
        "bs_file":         None,
        "cbc_file":        None,
        "xray_file":       None,
        # results — bs_results is now a BloodAnalysisResult.to_dict() dict
        "bs_results":      None,
        "bs_annotated_img": None,   # PIL Image with YOLO bounding boxes
        "cbc_results":     None,
        "xray_results":    None,
        # KPI counters
        "analyses_today":  0,
        "reports_total":   0,
        "blood_done":      0,
        "imaging_done":    0,
        # settings
        "bs_confidence":   0.25,
        "xray_confidence": 0.45,
        "ref_standard":    "ICMR (India)",
        "api_base_url":    "",
        "api_key":         "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# =============================================================================
# SHARED UI COMPONENTS
# =============================================================================

def top_nav_bar(page_title: str, breadcrumb: str = "") -> None:
    crumb_html = (
        f'<span style="font-size:12px;color:#94A3B8;margin-right:6px;">{breadcrumb} /</span>'
        if breadcrumb else ""
    )
    st.markdown(f"""
    <div class="topnav">
      <div style="display:flex;align-items:center;justify-content:space-between;">
        <div>
          <h1>{crumb_html}{page_title}</h1>
          <div class="tn-sub">{APP_SUBTITLE}</div>
        </div>
        <div style="text-align:right;">
          <div class="tn-badge">Clinical Mode</div>
          <div style="font-size:11.5px;color:#94A3B8;margin-top:4px;">
            {datetime.now().strftime("%B %d, %Y  %H:%M")}
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_kpi_card(label: str, value: Optional[str], sub: str) -> None:
    val_html = (
        '<div class="kpi-value placeholder">—</div>'
        if value is None else
        f'<div class="kpi-value">{value}</div>'
    )
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-label">{label}</div>
      {val_html}
      <div class="kpi-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def section_header(title: str, chip: str = "") -> None:
    chip_html = f'<span class="label-chip">{chip}</span>' if chip else ""
    st.markdown(
        f'<div class="ma-section-header">{title} {chip_html}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, body: str, icon_key: str = "no_data") -> None:
    icon_html = f'<div style="margin-bottom:12px;">{ICONS.get(icon_key,"")}</div>'
    st.markdown(f"""
    <div class="empty-state">
      {icon_html}
      <div class="es-title">{title}</div>
      <div class="es-body">{body}</div>
    </div>
    """, unsafe_allow_html=True)


def badge_html(text: str, variant: str = "pending") -> str:
    return f'<span class="badge badge-{variant}">{text}</span>'


def render_insight_block(title: str, body: str, variant: str = "info") -> None:
    st.markdown(f"""
    <div class="insight-block {variant}">
      <div class="ib-title">{title}</div>
      <div class="ib-body">{body}</div>
    </div>
    """, unsafe_allow_html=True)


def render_patient_strip() -> None:
    s = st.session_state
    g = s.patient_gender if s.patient_gender != "Select" else "—"
    st.markdown(f"""
    <div class="ma-card" style="padding:0;overflow:hidden;">
      <div class="pt-grid">
        <div class="pt-field">
          <div class="pt-key">Patient Name</div>
          <div class="pt-val">{s.patient_name or "—"}</div>
        </div>
        <div class="pt-field">
          <div class="pt-key">Patient ID</div>
          <div class="pt-val">{s.patient_id or "—"}</div>
        </div>
        <div class="pt-field">
          <div class="pt-key">Age</div>
          <div class="pt-val">{s.patient_age or "—"}</div>
        </div>
        <div class="pt-field">
          <div class="pt-key">Gender</div>
          <div class="pt-val">{g}</div>
        </div>
        <div class="pt-field">
          <div class="pt-key">Date</div>
          <div class="pt-val">{datetime.now().strftime("%b %d, %Y")}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_patient_form() -> None:
    st.markdown('<div class="ma-card">', unsafe_allow_html=True)
    section_header(f'{ICONS["user"]} Patient Information')
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.session_state.patient_name = st.text_input(
            "Patient Name", value=st.session_state.patient_name, placeholder="Full name"
        )
    with c2:
        st.session_state.patient_id = st.text_input(
            "Patient ID", value=st.session_state.patient_id, placeholder="e.g. PT-2024-001"
        )
    with c3:
        st.session_state.patient_age = st.text_input(
            "Age", value=st.session_state.patient_age, placeholder="Years"
        )
    with c4:
        opts = ["Select", "Male", "Female", "Other"]
        st.session_state.patient_gender = st.selectbox(
            "Gender", opts, index=opts.index(st.session_state.patient_gender)
        )
    st.markdown("</div>", unsafe_allow_html=True)


def render_result_row(label: str, value: str, ref: str, pct: int,
                      bar_color: str, status_text: str, badge_variant: str) -> None:
    st.markdown(f"""
    <div class="result-row">
      <span class="rr-label">{label}</span>
      <div class="rr-bar-wrap">
        <div class="rr-bar" style="width:{min(pct,100)}%;background:{bar_color};"></div>
      </div>
      <span class="rr-val">{value}<br><span class="rr-ref">{ref}</span></span>
      <span>{badge_html(status_text, badge_variant)}</span>
    </div>
    """, unsafe_allow_html=True)


def render_upload_card(title: str, description: str, supported: str,
                       uploader_key: str, file_types: list):
    st.markdown(f"""
    <div class="upload-card">
      <div class="uc-title">{title}</div>
      <div class="uc-desc">{description}</div>
    </div>
    """, unsafe_allow_html=True)
    uploaded = st.file_uploader(
        label=title, type=file_types,
        key=uploader_key, label_visibility="collapsed",
    )
    st.markdown(
        f'<div class="uc-meta">Accepted formats: {supported}</div>',
        unsafe_allow_html=True,
    )
    return uploaded


def patient_info_filled() -> bool:
    s = st.session_state
    return all([
        s.patient_name.strip(),
        s.patient_id.strip(),
        s.patient_age.strip(),
        s.patient_gender != "Select",
    ])


# =============================================================================
# BLOOD ANALYSIS — helpers specific to YOLO output
# =============================================================================

def _flag_count(key: str, count: int) -> tuple[str, str, str]:
    """
    Returns (status_label, badge_variant, bar_color) for a cell count.
    Compares against CELL_REFERENCE clinical thresholds.
    """
    ref   = CELL_REFERENCE[key]
    low   = ref["low"]
    high  = ref["high"]
    t     = TOKENS
    if count < low:
        return "Low",    "warning",  t["warning"]
    if count > high:
        return "High",   "critical", t["critical"]
    return "Normal", "normal",   t["success"]


def _count_pct(key: str, count: int) -> int:
    """Normalise count to 0-100 for the bar fill, capped at high * 1.5."""
    high = CELL_REFERENCE[key]["high"]
    return min(int(count / (high * 1.5) * 100), 100)


def render_cell_kpi(key: str, count: int, accent: str) -> None:
    """Full-width cell KPI card driven by real YOLO count."""
    ref    = CELL_REFERENCE[key]
    status, bv, _ = _flag_count(key, count)
    st.markdown(f"""
    <div class="cell-kpi">
      <div class="ck-accent" style="background:{accent};"></div>
      <div class="ck-label">{ref['label']}</div>
      <div class="ck-value">{count:,}</div>
      <div class="ck-unit">{ref['unit']}</div>
      <div class="ck-status">{badge_html(status, bv)}</div>
    </div>
    """, unsafe_allow_html=True)


def render_confidence_meter(value: float) -> None:
    pct = int(value * 100)
    color = (
        TOKENS["success"] if pct >= 75 else
        TOKENS["warning"] if pct >= 50 else
        TOKENS["critical"]
    )
    st.markdown(f"""
    <div class="conf-meter">
      <div class="kpi-label">Average Detection Confidence</div>
      <div class="conf-track">
        <div class="conf-fill" style="width:{pct}%;background:{color};"></div>
      </div>
      <div class="conf-labels">
        <span>0%</span>
        <span style="font-weight:700;font-size:13px;color:{color};">{pct}%</span>
        <span>100%</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_per_class_confidence(per_class: dict) -> None:
    """Compact per-class confidence breakdown."""
    rows_html = ""
    accents = {"RBC": "#DC2626", "WBC": "#2563EB", "Platelet": "#D97706"}
    for cls, conf in per_class.items():
        pct   = int(conf * 100)
        color = accents.get(cls, TOKENS["primary"])
        rows_html += f"""
        <div style="margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;
              font-size:12px;font-weight:600;color:{TOKENS['text']};margin-bottom:5px;">
            <span>{cls}</span>
            <span>{pct}%</span>
          </div>
          <div class="conf-track">
            <div class="conf-fill" style="width:{pct}%;background:{color};"></div>
          </div>
        </div>"""
    st.markdown(rows_html, unsafe_allow_html=True)


def generate_clinical_summary(r: dict) -> list[tuple[str, str, str]]:
    """
    Produce clinical insight text from real model output.
    Returns list of (title, body, variant).
    """
    insights = []
    rbc = r["rbc_count"]
    wbc = r["wbc_count"]
    plt = r["platelet_count"]

    rbc_ref = CELL_REFERENCE["rbc"]
    wbc_ref = CELL_REFERENCE["wbc"]
    plt_ref = CELL_REFERENCE["platelet"]

    # RBC
    if rbc < rbc_ref["low"]:
        insights.append((
            "RBC Count Below Reference Range",
            f"Detected {rbc:,} RBCs per HPF (reference {rbc_ref['low']}–{rbc_ref['high']}). "
            "Consider iron-deficiency, haemolysis, or bone marrow suppression as contributing causes. "
            "Correlate with haemoglobin, MCV, and serum ferritin.",
            "critical",
        ))
    elif rbc > rbc_ref["high"]:
        insights.append((
            "Elevated RBC Count",
            f"Detected {rbc:,} RBCs per HPF. Polycythaemia may indicate dehydration, "
            "chronic hypoxia, or a primary myeloproliferative disorder.",
            "warning",
        ))
    else:
        insights.append((
            "RBC Count Within Normal Range",
            f"Detected {rbc:,} RBCs per HPF — within the expected reference range "
            f"({rbc_ref['low']}–{rbc_ref['high']}).",
            "success",
        ))

    # WBC
    if wbc < wbc_ref["low"]:
        insights.append((
            "Leucopenia Detected",
            f"WBC count of {wbc:,} per HPF is below reference ({wbc_ref['low']}–{wbc_ref['high']}). "
            "Possible causes include viral infection, autoimmune disease, or drug-induced suppression.",
            "warning",
        ))
    elif wbc > wbc_ref["high"]:
        insights.append((
            "Leucocytosis Detected",
            f"Elevated WBC at {wbc:,} per HPF. Bacterial infection, inflammatory conditions, "
            "or leukaemia should be considered. A differential count is recommended.",
            "critical",
        ))
    else:
        insights.append((
            "WBC Count Within Normal Range",
            f"Detected {wbc:,} WBCs per HPF — no leucocytosis or leucopenia observed.",
            "success",
        ))

    # Platelets
    if plt < plt_ref["low"]:
        insights.append((
            "Thrombocytopenia",
            f"Platelet count of {plt:,} per HPF is below the lower reference of {plt_ref['low']}. "
            "Risk of bleeding is elevated. Review anticoagulant history and consider bone marrow evaluation.",
            "critical",
        ))
    elif plt > plt_ref["high"]:
        insights.append((
            "Thrombocytosis",
            f"Elevated platelet count ({plt:,} per HPF). May be reactive (infection, iron deficiency) "
            "or primary (essential thrombocythaemia). Clinical correlation required.",
            "warning",
        ))
    else:
        insights.append((
            "Platelet Count Within Normal Range",
            f"Detected {plt:,} platelets per HPF — adequate for normal haemostasis.",
            "success",
        ))

    # Confidence note
    conf = r["avg_confidence"]
    if conf < 0.50:
        insights.append((
            "Low Detection Confidence",
            f"Average model confidence is {conf:.0%}. Results should be interpreted with caution. "
            "Consider re-staining or re-imaging the smear for higher-quality input.",
            "warning",
        ))

    return insights


def extract_annotated_image(bs_file_bytes: bytes, analyzer) -> Optional[Image.Image]:
    """
    Run YOLO inference and return a PIL Image with bounding boxes drawn.
    Returns None if rendering fails.
    """
    try:
        import tempfile
        from pathlib import Path

        suffix = ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(bs_file_bytes)
            tmp_path = Path(tmp.name)

        results = analyzer._model.predict(
            source=str(tmp_path),
            conf=st.session_state.bs_confidence,
            iou=0.45,
            imgsz=640,
            verbose=False,
        )
        tmp_path.unlink(missing_ok=True)

        # results[0].plot() returns a numpy array (BGR)
        annotated_bgr = results[0].plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]   # BGR → RGB
        return Image.fromarray(annotated_rgb)
    except Exception as exc:
        logging.warning("Could not generate annotated image: %s", exc)
        return None


def render_model_status_pill(analyzer, error_msg: Optional[str]) -> None:
    """Show a small pill in the page header area indicating model state."""
    if analyzer is not None:
        mp  = Path(analyzer._model_path)
        tip = f"Loaded: {mp.name}"
        st.markdown(
            f'<div class="model-pill ready">'
            f'<span class="model-dot dot-ready"></span>{tip}</div>',
            unsafe_allow_html=True,
        )
    elif not _MODEL_PATH.exists():
        st.markdown(
            '<div class="model-pill absent">'
            '<span class="model-dot dot-absent"></span>Model weights not found</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="model-pill error">'
            f'<span class="model-dot dot-error"></span>Model error</div>',
            unsafe_allow_html=True,
        )


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(f"""
        <div style="padding:24px 20px 20px 20px;border-bottom:1px solid #1E293B;margin-bottom:8px;">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
            {ICONS["logo"]}
            <span style="font-size:15px;font-weight:700;color:#F1F5F9;letter-spacing:-0.01em;">
              MedAssist AI
            </span>
          </div>
          <div style="font-size:11px;color:#475569;letter-spacing:0.04em;text-transform:uppercase;">
            Clinical Decision Support
          </div>
        </div>
        """, unsafe_allow_html=True)

        page_labels = [p["label"] for p in NAV_PAGES]
        selected    = st.radio("Navigation", page_labels,
                               label_visibility="collapsed", key="nav_radio")

        st.markdown("""
        <div style="position:absolute;bottom:0;left:0;right:0;
            border-top:1px solid #1E293B;padding:16px 20px 24px 20px;">
          <div style="font-size:11.5px;color:#475569;line-height:1.7;">
            <div style="font-weight:600;color:#64748B;margin-bottom:4px;">Active Session</div>
            <div>Dr. Ananya Sharma</div>
            <div>Hematology &amp; Radiology</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    for p in NAV_PAGES:
        if p["label"] == selected:
            return p["id"]
    return "dashboard"


# =============================================================================
# STUB ANALYSIS (CBC + X-Ray — unchanged, awaiting their own backends)
# =============================================================================

def run_cbc_analysis(file_bytes: bytes) -> dict:
    """[INTEGRATION POINT — CBC Rule Engine]  POST /api/v1/cbc/analyze"""
    return {
        "parameters": [
            ("Hemoglobin",  "11.2", "g/dL", "12.0–17.5",  64, "#DC2626", "Low",    "warning"),
            ("Hematocrit",  "33.8", "%",     "36.0–50.0",  68, "#DC2626", "Low",    "warning"),
            ("RBC Count",   "3.9",  "M/µL",  "4.5–5.9",    66, "#D97706", "Low",    "warning"),
            ("WBC Count",   "7.4",  "K/µL",  "4.5–11.0",   72, "#16A34A", "Normal", "normal"),
            ("Platelets",   "142",  "K/µL",  "150–400",    36,  "#D97706", "Low",    "warning"),
            ("MCV",         "72",   "fL",    "80–100",      72, "#DC2626", "Low",    "critical"),
            ("MCH",         "24",   "pg",    "27.0–33.0",   73, "#D97706", "Low",    "warning"),
            ("MCHC",        "31.2", "g/dL",  "31.5–36.0",   87, "#16A34A", "Normal", "normal"),
            ("RDW",         "16.2", "%",      "11.5–14.5",  82,  "#D97706", "High",  "warning"),
            ("Neutrophils", "62",   "%",      "50–70",       88, "#16A34A", "Normal", "normal"),
            ("Lymphocytes", "28",   "%",      "20–40",       70, "#16A34A", "Normal", "normal"),
        ],
        "summary": (
            "Pattern consistent with microcytic hypochromic anemia. "
            "Recommend serum ferritin, TIBC, and peripheral smear correlation."
        ),
    }


def run_xray_analysis(image_bytes: bytes) -> dict:
    """[INTEGRATION POINT — Chest X-Ray Model]  POST /api/v1/xray/analyze"""
    return {
        "findings": {
            "Lung Fields":         ("Clear, no infiltrates detected",  "Normal", "normal"),
            "Cardiac Silhouette":  ("Normal size, CTR 0.48",           "Normal", "normal"),
            "Pleural Effusion":    ("None detected",                   "Clear",  "normal"),
            "Pneumothorax":        ("None detected",                   "Clear",  "normal"),
            "Mediastinum":         ("Not widened",                     "Normal", "normal"),
            "Diaphragm":           ("Normal contour bilaterally",      "Normal", "normal"),
            "Costophrenic Angles": ("Sharp, no blunting",              "Normal", "normal"),
            "Bony Structures":     ("No obvious fracture or lesion",   "Normal", "normal"),
            "Trachea":             ("Midline position",                "Normal", "normal"),
        },
        "impression": (
            "No significant cardiopulmonary pathology identified. "
            "Chest X-ray within normal limits."
        ),
    }


# =============================================================================
# PAGES
# =============================================================================

# ─── Dashboard ────────────────────────────────────────────────────────────────

def page_dashboard() -> None:
    top_nav_bar("Dashboard")

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (k1, "Patients Processed Today",  st.session_state.analyses_today, "Analyses initiated this session"),
        (k2, "Reports Analyzed",          st.session_state.reports_total,  "Across all modalities"),
        (k3, "Blood Analyses Completed",  st.session_state.blood_done,     "CBC and smear evaluations"),
        (k4, "Imaging Studies Reviewed",  st.session_state.imaging_done,   "Chest X-ray screenings"),
    ]
    for col, label, val, sub in kpis:
        with col:
            render_kpi_card(label, str(val) if val else None, sub)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Upload strip
    st.markdown('<div class="ma-card">', unsafe_allow_html=True)
    section_header(f'{ICONS["upload"]} Upload Patient Data')
    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        f = render_upload_card(
            "Blood Smear Analysis",
            "Upload microscopy images for automated blood-cell morphology analysis.",
            "JPG, PNG", "dash_bs", ["jpg","jpeg","png"],
        )
        if f: st.session_state.bs_file = f
    with col2:
        f = render_upload_card(
            "CBC Report Analysis",
            "Upload CBC laboratory reports for structured parameter interpretation.",
            "PDF, CSV, JPG, PNG", "dash_cbc", ["pdf","csv","jpg","jpeg","png"],
        )
        if f: st.session_state.cbc_file = f
    with col3:
        f = render_upload_card(
            "Chest X-Ray Analysis",
            "Upload radiology images for AI-assisted pulmonary screening.",
            "JPG, PNG", "dash_xray", ["jpg","jpeg","png"],
        )
        if f: st.session_state.xray_file = f
    st.markdown("</div>", unsafe_allow_html=True)

    # Results + Insights
    res_col, ins_col = st.columns([3, 2], gap="large")

    with res_col:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header(f'{ICONS["chart"]} Analysis Results')
        any_results = any([
            st.session_state.cbc_results,
            st.session_state.bs_results,
            st.session_state.xray_results,
        ])
        if not any_results:
            render_empty_state(
                "No analysis available",
                "Upload patient data above, then run an analysis from the relevant page.",
            )
        else:
            if st.session_state.bs_results:
                r = st.session_state.bs_results
                render_result_row(
                    "RBC Count", f"{r['rbc_count']:,} cells/HPF",
                    f"{CELL_REFERENCE['rbc']['low']}–{CELL_REFERENCE['rbc']['high']}",
                    _count_pct("rbc", r["rbc_count"]),
                    *[x for x in [_flag_count("rbc", r["rbc_count"])[2],
                                  _flag_count("rbc", r["rbc_count"])[0],
                                  _flag_count("rbc", r["rbc_count"])[1]]],
                )
                render_result_row(
                    "WBC Count", f"{r['wbc_count']:,} cells/HPF",
                    f"{CELL_REFERENCE['wbc']['low']}–{CELL_REFERENCE['wbc']['high']}",
                    _count_pct("wbc", r["wbc_count"]),
                    *[x for x in [_flag_count("wbc", r["wbc_count"])[2],
                                  _flag_count("wbc", r["wbc_count"])[0],
                                  _flag_count("wbc", r["wbc_count"])[1]]],
                )
                render_result_row(
                    "Platelet Count", f"{r['platelet_count']:,} cells/HPF",
                    f"{CELL_REFERENCE['platelet']['low']}–{CELL_REFERENCE['platelet']['high']}",
                    _count_pct("platelet", r["platelet_count"]),
                    *[x for x in [_flag_count("platelet", r["platelet_count"])[2],
                                  _flag_count("platelet", r["platelet_count"])[0],
                                  _flag_count("platelet", r["platelet_count"])[1]]],
                )
            if st.session_state.cbc_results:
                for row in st.session_state.cbc_results["parameters"]:
                    n, v, u, ref, pct, color, status, bv = row
                    render_result_row(n, f"{v} {u}", ref, pct, color, status, bv)
        st.markdown("</div>", unsafe_allow_html=True)

    with ins_col:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header(f'{ICONS["insight"]} Clinical Insights')
        has = any([st.session_state.cbc_results, st.session_state.bs_results])
        if not has:
            render_empty_state(
                "No findings generated yet",
                "Clinical insights will appear here once analysis is complete.",
            )
        else:
            if st.session_state.bs_results:
                for title, body, variant in generate_clinical_summary(st.session_state.bs_results):
                    render_insight_block(title, body, variant)
            elif st.session_state.cbc_results:
                render_insight_block(
                    "Microcytic Hypochromic Anemia Pattern",
                    "Low MCV and MCH with reduced haemoglobin indicate an iron-deficiency "
                    "aetiology. Recommend serum ferritin, TIBC, and peripheral smear confirmation.",
                    "critical",
                )
        st.markdown("</div>", unsafe_allow_html=True)

    # Recent analyses
    st.markdown('<div class="ma-card">', unsafe_allow_html=True)
    section_header(f'{ICONS["table"]} Recent Analyses')
    df = pd.DataFrame({
        "Patient ID":    ["PT-2024-007","PT-2024-006","PT-2024-005","PT-2024-004","PT-2024-003"],
        "Patient Name":  ["R. K. Patel","S. Mehta","A. Joshi","P. Desai","N. Kumar"],
        "Analysis Type": ["CBC + Smear","Chest X-Ray","CBC","CBC + Smear","Chest X-Ray"],
        "Date":          ["Jun 18, 2024","Jun 17, 2024","Jun 17, 2024","Jun 16, 2024","Jun 15, 2024"],
        "Physician":     ["Dr. Sharma","Dr. Mehta","Dr. Sharma","Dr. Kapoor","Dr. Mehta"],
        "Status":        ["Review Required","Normal","Completed","Completed","Normal"],
    })
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ─── Blood Analysis (YOLO integrated) ────────────────────────────────────────

def page_blood_analysis() -> None:
    top_nav_bar("Blood Smear Analysis", "Blood Analysis")

    # Model status
    analyzer, err = get_analyzer()
    render_model_status_pill(analyzer, err)
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Show hard error if weights missing
    if analyzer is None:
        st.error(
            f"**YOLOv8 model unavailable.**  {err}\n\n"
            f"Expected path: `{_MODEL_PATH}`\n\n"
            "Place your trained `best.pt` file there, or pass a custom path: "
            "`streamlit run app.py -- /path/to/best.pt`"
        )

    render_patient_form()

    # ── Upload + image viewer ──────────────────────────────────────────────
    up_col, orig_col, det_col = st.columns([1.1, 1, 1], gap="large")

    with up_col:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header(f'{ICONS["microscope"]} Upload Microscopy Image')
        f = render_upload_card(
            "Blood Smear Image",
            "Upload a peripheral blood smear microscopy image. "
            "The YOLOv8 model will detect and count RBC, WBC, and Platelet cells.",
            "JPG, PNG", "bs_page_upload", ["jpg","jpeg","png"],
        )
        if f:
            st.session_state.bs_file = f

        if st.session_state.bs_file:
            st.markdown("<hr class='ma-divider'>", unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:12px;color:{TOKENS["text_secondary"]};">'
                f'{st.session_state.bs_file.name} &nbsp;·&nbsp; '
                f'{st.session_state.bs_file.size/1024:.1f} KB</div>',
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

            # Confidence threshold override
            conf_val = st.slider(
                "Detection confidence threshold",
                min_value=0.10, max_value=0.90,
                value=float(st.session_state.bs_confidence),
                step=0.05, key="conf_slider",
                help="Lower values detect more cells but may include false positives.",
            )
            st.session_state.bs_confidence = conf_val

            can_run = patient_info_filled() and analyzer is not None
            if not patient_info_filled():
                st.info("Complete patient information above to run analysis.")
            elif analyzer is None:
                st.warning("Model is not loaded. Check the error above.")
            else:
                if st.button("Run Blood Cell Detection", key="run_bs"):
                    with st.spinner("Running YOLOv8 inference..."):
                        img_bytes = st.session_state.bs_file.getvalue()
                        try:
                            # --- REAL YOLO CALL ---
                            result = analyzer.analyze_bytes(
                                img_bytes,
                                filename=st.session_state.bs_file.name,
                            )
                            st.session_state.bs_results       = result.to_dict()
                            st.session_state.bs_annotated_img = extract_annotated_image(
                                img_bytes, analyzer
                            )
                            st.session_state.blood_done      += 1
                            st.session_state.analyses_today  += 1
                            st.session_state.reports_total   += 1
                        except Exception as exc:
                            st.error(f"Inference failed: {exc}")
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Original image ────────────────────────────────────────────────────
    with orig_col:
        st.markdown('<div class="ma-card" style="height:100%;">', unsafe_allow_html=True)
        section_header("Original Image")
        if st.session_state.bs_file:
            try:
                img = Image.open(st.session_state.bs_file)
                st.image(img, use_container_width=True)
                st.markdown(
                    f'<div style="font-size:11px;color:{TOKENS["text_secondary"]};margin-top:8px;">'
                    f'{img.width} x {img.height} px&nbsp;&nbsp;|&nbsp;&nbsp;'
                    f'{img.mode}</div>',
                    unsafe_allow_html=True,
                )
            except Exception:
                st.error("Unable to decode image.")
        else:
            render_empty_state("No image uploaded", "Upload a blood smear image to begin.", "upload")
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Annotated / detected image ────────────────────────────────────────
    with det_col:
        st.markdown('<div class="ma-card" style="height:100%;">', unsafe_allow_html=True)
        section_header("Detection Output", "YOLOv8")
        if st.session_state.bs_annotated_img is not None:
            st.image(st.session_state.bs_annotated_img, use_container_width=True)
            r = st.session_state.bs_results
            st.markdown(
                f'<div style="font-size:11px;color:{TOKENS["text_secondary"]};margin-top:8px;">'
                f'Total detections: {r["total_cells"]:,}&nbsp;&nbsp;|&nbsp;&nbsp;'
                f'{ICONS["clock"]} {r["inference_time_ms"]:.0f} ms</div>',
                unsafe_allow_html=True,
            )
        elif st.session_state.bs_results:
            # Results exist but annotated image rendering failed
            render_empty_state(
                "Annotated image unavailable",
                "Counts were computed but the overlay image could not be rendered.",
                "no_data",
            )
        else:
            render_empty_state(
                "Detection output",
                "Bounding-box overlay will appear here after running the model.",
                "upload",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Results section (only shown after analysis) ───────────────────────
    if not st.session_state.bs_results:
        return

    r = st.session_state.bs_results

    # Cell count KPI cards
    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="ma-card">', unsafe_allow_html=True)
    section_header(f'{ICONS["cell"]} Cell Count Results', "Live Model Output")

    c1, c2, c3, c4 = st.columns(4, gap="large")

    with c1:
        render_cell_kpi("rbc",      r["rbc_count"],      "#DC2626")
    with c2:
        render_cell_kpi("wbc",      r["wbc_count"],      "#2563EB")
    with c3:
        render_cell_kpi("platelet", r["platelet_count"], "#D97706")
    with c4:
        st.markdown(f"""
        <div class="cell-kpi">
          <div class="ck-accent" style="background:#64748B;"></div>
          <div class="ck-label">Total Detected Cells</div>
          <div class="ck-value">{r['total_cells']:,}</div>
          <div class="ck-unit">cells / HPF</div>
          <div class="ck-status">{badge_html("Complete", "info")}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    # Confidence + per-class breakdown + inference meta
    conf_col, class_col, meta_col = st.columns([2, 2, 1], gap="large")

    with conf_col:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header("Detection Confidence")
        render_confidence_meter(r["avg_confidence"])
        st.markdown("</div>", unsafe_allow_html=True)

    with class_col:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header("Per-Class Confidence")
        render_per_class_confidence(r["per_class_confidence"])
        st.markdown("</div>", unsafe_allow_html=True)

    with meta_col:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header("Inference Metadata")
        st.markdown(f"""
        <div style="display:flex;flex-direction:column;gap:14px;">
          <div>
            <div class="kpi-label">Inference Time</div>
            <div style="font-size:22px;font-weight:700;color:{TOKENS['text']};
                letter-spacing:-0.02em;">{r['inference_time_ms']:.0f}
              <span style="font-size:13px;font-weight:500;color:{TOKENS['text_secondary']};">ms</span>
            </div>
          </div>
          <div>
            <div class="kpi-label">Model</div>
            <div style="font-size:13px;font-weight:600;color:{TOKENS['text']};
                word-break:break-all;">{Path(r['model_path']).name}</div>
          </div>
          <div>
            <div class="kpi-label">Raw Detections</div>
            <div style="font-size:22px;font-weight:700;color:{TOKENS['text']};
                letter-spacing:-0.02em;">{r['raw_detections']:,}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Clinical Insights
    st.markdown('<div class="ma-card">', unsafe_allow_html=True)
    section_header(f'{ICONS["insight"]} Clinical Insights', "Auto-generated")
    ins_cols = st.columns(2, gap="large")
    insights = generate_clinical_summary(r)
    for i, (title, body, variant) in enumerate(insights):
        with ins_cols[i % 2]:
            render_insight_block(title, body, variant)
    st.markdown("</div>", unsafe_allow_html=True)

    # Analysis Summary table
    st.markdown('<div class="ma-card">', unsafe_allow_html=True)
    section_header(f'{ICONS["table"]} Analysis Summary')

    ref_rbc = CELL_REFERENCE["rbc"]
    ref_wbc = CELL_REFERENCE["wbc"]
    ref_plt = CELL_REFERENCE["platelet"]

    summary_df = pd.DataFrame({
        "Cell Type":   ["RBC", "WBC", "Platelet"],
        "Count (HPF)": [r["rbc_count"], r["wbc_count"], r["platelet_count"]],
        "Reference Range": [
            f'{ref_rbc["low"]}–{ref_rbc["high"]} {ref_rbc["unit"]}',
            f'{ref_wbc["low"]}–{ref_wbc["high"]} {ref_wbc["unit"]}',
            f'{ref_plt["low"]}–{ref_plt["high"]} {ref_plt["unit"]}',
        ],
        "Status": [
            _flag_count("rbc",      r["rbc_count"])[0],
            _flag_count("wbc",      r["wbc_count"])[0],
            _flag_count("platelet", r["platelet_count"])[0],
        ],
        "Confidence": [
            f'{r["per_class_confidence"].get("RBC", 0):.1%}',
            f'{r["per_class_confidence"].get("WBC", 0):.1%}',
            f'{r["per_class_confidence"].get("Platelet", 0):.1%}',
        ],
    })

    color_map = {"Normal": TOKENS["success"], "Low": TOKENS["warning"], "High": TOKENS["critical"]}

    def style_status_col(val):
        return f"color:{color_map.get(val, TOKENS['text_secondary'])};font-weight:600;"

    st.dataframe(
        summary_df.style.applymap(style_status_col, subset=["Status"]),
        use_container_width=True,
        hide_index=True,
    )

    # Timestamp footer
    ts = datetime.now().strftime("%B %d, %Y at %H:%M:%S")
    pt = st.session_state.patient_name or "Unknown"
    pid = st.session_state.patient_id or "—"
    st.markdown(
        f'<div style="font-size:11.5px;color:{TOKENS["text_secondary"]};margin-top:12px;">'
        f'Report generated: {ts}&nbsp;&nbsp;|&nbsp;&nbsp;Patient: {pt} ({pid})</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ─── CBC Reports ──────────────────────────────────────────────────────────────

def page_cbc_reports() -> None:
    top_nav_bar("CBC Report Analysis", "CBC Reports")
    render_patient_form()

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header(f'{ICONS["document"]} Upload CBC Report')
        f = render_upload_card(
            "CBC Laboratory Report",
            "Upload a complete blood count report for structured interpretation. "
            "Supported: scanned PDFs, exported CSVs, and report images.",
            "PDF, CSV, JPG, PNG", "cbc_page_upload", ["pdf","csv","jpg","jpeg","png"],
        )
        if f: st.session_state.cbc_file = f

        if st.session_state.cbc_file:
            st.markdown("<hr class='ma-divider'>", unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:13px;color:{TOKENS["text_secondary"]};">'
                f'File loaded: <strong>{st.session_state.cbc_file.name}</strong>'
                f'&nbsp; ({st.session_state.cbc_file.size:,} bytes)</div>',
                unsafe_allow_html=True,
            )
            if patient_info_filled():
                if st.button("Run CBC Analysis", key="run_cbc"):
                    with st.spinner("Processing through CBC rule engine..."):
                        st.session_state.cbc_results = run_cbc_analysis(
                            st.session_state.cbc_file.getvalue()
                        )
                        st.session_state.blood_done     += 1
                        st.session_state.analyses_today += 1
                        st.session_state.reports_total  += 1
                    st.rerun()
            else:
                st.info("Complete patient information above to run analysis.")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header(f'{ICONS["chart"]} Parameter Reference Comparison')
        if not st.session_state.cbc_results:
            render_empty_state("No report data",
                               "Upload and analyze a CBC report to view parameter comparisons.")
        else:
            for row in st.session_state.cbc_results["parameters"]:
                n, v, u, ref, pct, color, status, bv = row
                render_result_row(n, f"{v} {u}", ref, pct, color, status, bv)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header("Flagged Parameters")
        if not st.session_state.cbc_results:
            render_empty_state("No flags", "Abnormal parameters will appear here after analysis.")
        else:
            rows    = st.session_state.cbc_results["parameters"]
            flagged = [(n,v,u,ref,s) for n,v,u,ref,_,_,s,_ in rows if s != "Normal"]
            if not flagged:
                render_insight_block("All parameters within range",
                                     "No abnormal values detected.", "success")
            else:
                for name, val, unit, ref, status in flagged:
                    var = "critical" if status in ("Low","High") else "warning"
                    render_insight_block(f"{name}: {val} {unit}",
                                        f"Reference: {ref} — {status}", var)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header(f'{ICONS["insight"]} Clinical Summary')
        if not st.session_state.cbc_results:
            render_empty_state("", "Summary will appear after analysis.")
        else:
            st.markdown(
                f'<div style="font-size:13.5px;color:{TOKENS["text_secondary"]};line-height:1.7;">'
                f'{st.session_state.cbc_results["summary"]}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


# ─── Chest X-Ray ──────────────────────────────────────────────────────────────

def page_chest_xray() -> None:
    top_nav_bar("Chest X-Ray Analysis", "Chest X-Ray")
    render_patient_form()

    img_col, res_col = st.columns([1, 1], gap="large")

    with img_col:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header(f'{ICONS["lungs"]} Upload Radiology Image')
        f = render_upload_card(
            "Chest X-Ray (PA / AP)",
            "Upload a PA or AP chest radiograph for AI-assisted screening. "
            "The model evaluates lung fields, cardiac silhouette, pleural spaces, and mediastinum.",
            "JPG, PNG", "xray_page_upload", ["jpg","jpeg","png"],
        )
        if f: st.session_state.xray_file = f

        if st.session_state.xray_file:
            st.markdown("<hr class='ma-divider'>", unsafe_allow_html=True)
            try:
                img = Image.open(st.session_state.xray_file)
                st.image(img, use_container_width=True,
                         caption=st.session_state.xray_file.name)
            except Exception:
                st.error("Unable to render image.")
            if patient_info_filled():
                if st.button("Run X-Ray Analysis", key="run_xray"):
                    with st.spinner("Running radiological AI model..."):
                        st.session_state.xray_results = run_xray_analysis(
                            st.session_state.xray_file.getvalue()
                        )
                        st.session_state.imaging_done   += 1
                        st.session_state.analyses_today += 1
                        st.session_state.reports_total  += 1
                    st.rerun()
            else:
                st.info("Complete patient information above to run analysis.")
        st.markdown("</div>", unsafe_allow_html=True)

    with res_col:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header(f'{ICONS["chart"]} Radiological Findings', "AI")
        if not st.session_state.xray_results:
            render_empty_state("No radiological report",
                               "Upload a chest X-ray and run the analysis to view findings here.")
        else:
            r = st.session_state.xray_results
            for label, (desc, status, bv) in r["findings"].items():
                st.markdown(f"""
                <div class="result-row">
                  <span class="rr-label">{label}</span>
                  <span style="font-size:13px;color:{TOKENS['text_secondary']};flex:1;
                      margin:0 16px;">{desc}</span>
                  <span>{badge_html(status, bv)}</span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("<hr class='ma-divider'>", unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:13px;color:{TOKENS["text_secondary"]};line-height:1.7;">'
                f'<span style="font-weight:600;color:{TOKENS["text"]};">Impression — </span>'
                f'{r["impression"]}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


# ─── Patient History ──────────────────────────────────────────────────────────

def page_patient_history() -> None:
    top_nav_bar("Patient History", "Patient History")

    if patient_info_filled():
        render_patient_strip()

    st.markdown('<div class="ma-card">', unsafe_allow_html=True)
    section_header(f'{ICONS["table"]} Recent Analyses')
    df = pd.DataFrame({
        "Patient ID":    ["PT-2024-007","PT-2024-007","PT-2024-006","PT-2024-005",
                          "PT-2024-004","PT-2024-003","PT-2024-002"],
        "Analysis Type": ["CBC + Smear","Chest X-Ray","Chest X-Ray","CBC",
                          "CBC + Smear","Chest X-Ray","CBC + Smear"],
        "Date":          ["Jun 18, 2024","Jun 18, 2024","Jun 17, 2024","Jun 17, 2024",
                          "Jun 16, 2024","Jun 15, 2024","Jun 14, 2024"],
        "Physician":     ["Dr. A. Sharma","Dr. A. Sharma","Dr. P. Mehta","Dr. A. Sharma",
                          "Dr. R. Kapoor","Dr. P. Mehta","Dr. A. Sharma"],
        "Findings":      ["Microcytic anemia","No pathology","No pathology","Borderline low Hgb",
                          "IDA pattern","No pathology","Within normal limits"],
        "Status":        ["Review Required","Normal","Normal","Completed",
                          "Completed","Normal","Normal"],
    })

    def style_status(val):
        return {
            "Review Required": f"color:{TOKENS['critical']};font-weight:600;",
            "Normal":          f"color:{TOKENS['success']};font-weight:500;",
            "Completed":       f"color:{TOKENS['text_secondary']};",
        }.get(val, "")

    st.dataframe(
        df.style.applymap(style_status, subset=["Status"]),
        use_container_width=True, hide_index=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.cbc_results:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header("Haemoglobin Trend")
        trend_df = pd.DataFrame({
            "Month":       ["Oct '23","Dec '23","Feb '24","Apr '24","May '24","Jun '24"],
            "Hgb (g/dL)": [13.2, 12.8, 12.4, 11.9, 11.4, 11.2],
        }).set_index("Month")
        st.line_chart(trend_df, color=TOKENS["primary"], height=200)
        st.caption(
            "Haemoglobin values across six visits. "
            "Downward trend consistent with progressive iron-deficiency aetiology."
        )
        st.markdown("</div>", unsafe_allow_html=True)


# ─── Settings ─────────────────────────────────────────────────────────────────

def page_settings() -> None:
    top_nav_bar("Settings")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header("Backend Configuration")
        st.markdown(
            f'<div style="font-size:13px;color:{TOKENS["text_secondary"]};margin-bottom:16px;line-height:1.7;">'
            f'Configure FastAPI endpoints for CBC and X-Ray analysis. '
            f'The blood smear model runs locally via <code>analyze_blood.py</code>.</div>',
            unsafe_allow_html=True,
        )
        st.text_input("FastAPI Base URL",        placeholder="http://localhost:8000", key="api_base_url")
        st.text_input("CBC Analysis Endpoint",   placeholder="/api/v1/cbc/analyze",  key="cbc_endpoint")
        st.text_input("X-Ray Analysis Endpoint", placeholder="/api/v1/xray/analyze", key="xray_endpoint")
        st.text_input("API Key",                 placeholder="Bearer token",          key="api_key_input",
                      type="password")
        st.button("Save Configuration", key="save_config")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header("Blood Smear Model")
        analyzer, err = get_analyzer()
        st.markdown(
            f'<div style="font-size:13px;color:{TOKENS["text_secondary"]};margin-bottom:16px;line-height:1.7;">'
            f'YOLOv8 model path: <code>{_MODEL_PATH}</code></div>',
            unsafe_allow_html=True,
        )
        render_model_status_pill(analyzer, err)
        if err:
            st.error(err)
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.slider("Default Confidence Threshold", 0.10, 0.90, 0.25, 0.05, key="bs_confidence")
        st.selectbox("CBC Reference Range Standard",
                     ["ICMR (India)","WHO International","Custom"], key="ref_standard")
        st.button("Apply Settings", key="apply_settings")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="ma-card">', unsafe_allow_html=True)
        section_header("Session")
        st.markdown(
            f'<div style="font-size:13.5px;color:{TOKENS["text_secondary"]};line-height:1.7;margin-bottom:16px;">'
            f'Clear all session data, uploaded files, and analysis results.</div>',
            unsafe_allow_html=True,
        )
        if st.button("Clear Session Data", key="clear_session"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# ROUTER
# =============================================================================

def main() -> None:
    inject_global_css()
    init_session_state()
    active_page = render_sidebar()

    routes = {
        "dashboard":       page_dashboard,
        "blood_analysis":  page_blood_analysis,
        "cbc_reports":     page_cbc_reports,
        "chest_xray":      page_chest_xray,
        "patient_history": page_patient_history,
        "settings":        page_settings,
    }
    routes.get(active_page, page_dashboard)()


if __name__ == "__main__":
    main()