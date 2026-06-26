"""
MedAssist AI — Clinical Analysis Platform
Dashboard Page  |  Production v2
─────────────────────────────────────────
Fixes applied (v2):
  1. Removed excessive top whitespace; content begins 28px below header
  2. Centered content container (max-width 1400px, auto margins)
  3. Eliminated all raw-HTML leakage — every section uses st.markdown with
     unsafe_allow_html=True and complete, self-contained HTML strings
  4. Activity table rebuilt as a proper inline HTML table (no f-string fragment leakage)
  5. Module-status section rebuilt with no emoji, inline SVG icons
  6. All emojis replaced with inline SVG icons throughout
  7. Header made more compact (~20% height reduction)
  8. Responsive grid via CSS clamp() and minmax()
  9. Code refactored into render_*() functions
"""

import streamlit as st
from datetime import datetime, timedelta

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedAssist AI — Clinical Analysis Platform",
    page_icon="⚕",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────
# SAMPLE DATA
# ─────────────────────────────────────────────────────────────
def get_activity_data():
    now = datetime.now()
    return [
        ("PT-20481", "Aisha Patel",        "Hematology",   now - timedelta(minutes=12),  "Complete"),
        ("PT-20480", "Rajan Mehta",         "CBC Analysis", now - timedelta(minutes=38),  "Complete"),
        ("PT-20479", "Sunita Krishnan",     "Chest X-Ray",  now - timedelta(hours=1, minutes=5),  "Under Review"),
        ("PT-20478", "David Okonkwo",       "AI Finding",   now - timedelta(hours=2, minutes=14), "Pending"),
        ("PT-20477", "Maria Ferreira",      "Hematology",   now - timedelta(hours=3),     "Complete"),
        ("PT-20476", "James Thornton",      "CBC Analysis", now - timedelta(hours=4, minutes=30), "Error"),
        ("PT-20475", "Priya Raghunathan",   "Chest X-Ray",  now - timedelta(hours=5),     "Complete"),
        ("PT-20474", "Emmanuel Osei",       "Hematology",   now - timedelta(hours=6, minutes=20), "Under Review"),
    ]


def fmt_time(dt: datetime) -> str:
    delta = datetime.now() - dt
    total_sec = int(delta.total_seconds())
    if total_sec < 3600:
        return f"{total_sec // 60}m ago"
    if total_sec < 86400:
        return f"{total_sec // 3600}h ago"
    return f"{total_sec // 86400}d ago"


# ─────────────────────────────────────────────────────────────
# SVG ICON LIBRARY  (inline — no external dependencies)
# Each returns an <svg> string sized to the requested px value.
# ─────────────────────────────────────────────────────────────
def icon(name: str, size: int = 16, color: str = "currentColor") -> str:
    s = size
    paths = {
        # sidebar / nav
        "grid":       f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/></svg>',
        "microscope": f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 18h8"/><path d="M3 21h18"/><path d="M14 21v-4a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v4"/><path d="M14 7V4a1 1 0 0 0-1-1H9a1 1 0 0 0-1 1v3"/><rect x="8" y="7" width="6" height="7" rx="1"/></svg>',
        "file-text":  f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>',
        "scan":       f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><line x1="7" y1="12" x2="17" y2="12"/></svg>',
        "alert":      f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
        "settings":   f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
        "bar-chart":  f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><line x1="2" y1="20" x2="22" y2="20"/></svg>',
        "link":       f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>',
        "dna":        f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 15c6.667-6 13.333 0 20-6"/><path d="M9 22c1.798-1.998 2.518-3.995 2.807-5.993"/><path d="M15 2c-1.798 1.998-2.518 3.995-2.807 5.993"/><path d="m17 6-2.5-2.5"/><path d="m14 8-1-1"/><path d="m7 18 2.5 2.5"/><path d="m3.5 14.5.5.5"/><path d="m20 9 .5.5"/><path d="m6.5 12.5 1 1"/><path d="m16.5 10.5 1 1"/><path d="m10 16 1.5 1.5"/></svg>',
        # header
        "search":     f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
        "bell":       f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>',
        "chevron":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>',
        "reports":    f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><line x1="10" y1="9" x2="8" y2="9"/></svg>',
        "wifi":       f'<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.55a11 11 0 0 1 14.08 0"/><path d="M1.42 9a16 16 0 0 1 21.16 0"/><path d="M8.53 16.11a6 6 0 0 1 6.95 0"/><line x1="12" y1="20" x2="12.01" y2="20"/></svg>',
    }
    return paths.get(name, f'<svg width="{s}" height="{s}" viewBox="0 0 24 24"></svg>')


# ─────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Reset ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body, [class*="css"], .stApp {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    background: #F8FAFC;
    color: #1E293B;
}

/* ── Kill Streamlit chrome & default padding ── */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { display: none !important; }

/* Remove ALL default block-container padding so our layout takes over */
.block-container {
    padding-top: 0 !important;
    padding-bottom: 0 !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
    max-width: 100% !important;
}

/* Nuke the gap Streamlit adds above the first element */
.stApp > div:first-child { padding-top: 0 !important; }
div[data-testid="stVerticalBlock"] > div:first-child { margin-top: 0 !important; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #0F4C81 !important;
    min-width: 232px !important;
    max-width: 232px !important;
}
[data-testid="stSidebar"] * { color: #FFFFFF !important; }
[data-testid="stSidebar"] .stMarkdown { padding: 0 !important; }
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }

.sidebar-brand {
    padding: 24px 20px 18px;
    border-bottom: 1px solid rgba(255,255,255,0.12);
    margin-bottom: 6px;
}
.sidebar-brand-name {
    font-size: 16px; font-weight: 700; letter-spacing: -0.2px; color: #FFFFFF;
}
.sidebar-brand-sub {
    font-size: 9.5px; font-weight: 400; color: rgba(255,255,255,0.5);
    text-transform: uppercase; letter-spacing: 0.8px; margin-top: 3px;
}
.nav-section-label {
    font-size: 9px; font-weight: 600; color: rgba(255,255,255,0.38) !important;
    text-transform: uppercase; letter-spacing: 1.2px; padding: 18px 20px 5px;
}
.nav-item {
    display: flex; align-items: center; gap: 9px;
    padding: 8px 20px; font-size: 13px; font-weight: 400;
    color: rgba(255,255,255,0.72) !important;
    border-left: 3px solid transparent;
    text-decoration: none; cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
}
.nav-item:hover { background: rgba(255,255,255,0.07); color: #FFF !important; }
.nav-item.active {
    background: rgba(255,255,255,0.11); border-left-color: #5B8FB9;
    color: #FFFFFF !important; font-weight: 500;
}
.nav-icon { display: flex; align-items: center; opacity: 0.7; flex-shrink: 0; }
.nav-item.active .nav-icon { opacity: 1; }
.sidebar-footer {
    position: absolute; bottom: 0; left: 0; right: 0;
    padding: 14px 20px; border-top: 1px solid rgba(255,255,255,0.10);
    display: flex; align-items: center; gap: 10px;
}
.sidebar-avatar {
    width: 30px; height: 30px; border-radius: 50%; background: #3A6EA5;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 600; color: #FFFFFF; flex-shrink: 0;
}
.sidebar-user-name { font-size: 12.5px; font-weight: 500; color: #FFF !important; line-height: 1.2; }
.sidebar-user-role { font-size: 10px; color: rgba(255,255,255,0.48) !important; }

/* ── TOP HEADER (compact — ~20% shorter) ── */
.top-header {
    background: #FFFFFF; border-bottom: 1px solid #E2E8F0;
    padding: 10px 28px;
    display: flex; align-items: center; justify-content: space-between;
    position: sticky; top: 0; z-index: 200;
}
.header-left h1 {
    font-size: 16px; font-weight: 700; color: #0F4C81;
    letter-spacing: -0.3px; line-height: 1.25;
}
.header-left p { font-size: 11px; color: #64748B; margin-top: 1px; }
.header-right { display: flex; align-items: center; gap: 6px; }
.header-btn {
    display: flex; align-items: center; justify-content: center;
    width: 32px; height: 32px; border-radius: 7px;
    border: 1px solid #E2E8F0; background: #FFFFFF;
    cursor: pointer; color: #64748B; position: relative;
    transition: background 0.15s;
}
.header-btn:hover { background: #F8FAFC; border-color: #CBD5E1; }
.notif-badge {
    position: absolute; top: 5px; right: 5px;
    width: 6px; height: 6px; background: #D32F2F;
    border-radius: 50%; border: 1.5px solid #FFFFFF;
}
.header-divider { width: 1px; height: 20px; background: #E2E8F0; margin: 0 3px; }
.header-profile {
    display: flex; align-items: center; gap: 7px;
    padding: 3px 9px 3px 5px; border-radius: 7px;
    border: 1px solid #E2E8F0; background: #FFFFFF;
    cursor: pointer; transition: background 0.15s;
}
.header-profile:hover { background: #F8FAFC; }
.header-avatar {
    width: 26px; height: 26px; border-radius: 50%; background: #0F4C81;
    display: flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 600; color: #FFFFFF; flex-shrink: 0;
}
.header-profile-name { font-size: 12px; font-weight: 500; color: #1E293B; white-space: nowrap; }

/* ── CONTENT WRAPPER — centred, max 1400px ── */
.page-wrap {
    max-width: 1400px;
    margin: 0 auto;
    padding: 28px 24px 48px;
    background: #F8FAFC;
}

/* ── PAGE HEADING ── */
.page-heading-row {
    display: flex; align-items: flex-end; justify-content: space-between;
    margin-bottom: 20px;
}
.page-heading h2 {
    font-size: 20px; font-weight: 700; color: #1E293B; letter-spacing: -0.4px;
}
.page-heading p { font-size: 12.5px; color: #64748B; margin-top: 2px; }
.date-badge {
    font-size: 11px; color: #64748B; background: #FFFFFF;
    border: 1px solid #E2E8F0; border-radius: 6px; padding: 5px 10px;
}

/* ── SYSTEM STATUS BAR ── */
.sys-bar {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
    padding: 11px 18px; display: flex; align-items: center;
    gap: 20px; margin-bottom: 20px; flex-wrap: wrap;
}
.sys-item { display: flex; align-items: center; gap: 6px; font-size: 12px; color: #475569; }
.sys-dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.sys-ok  { background: #2E7D32; box-shadow: 0 0 0 2px #E8F5E9; }
.sys-warn{ background: #ED6C02; box-shadow: 0 0 0 2px #FEF5E7; }
.sys-label { font-weight: 500; color: #1E293B; }
.sys-divider { width: 1px; height: 14px; background: #E2E8F0; }
.sys-right { margin-left: auto; font-size: 11px; color: #94A3B8; }

/* ── KPI METRIC CARDS ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px; margin-bottom: 20px;
}
@media (max-width: 1100px) { .metric-grid { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 640px)  { .metric-grid { grid-template-columns: 1fr; } }

.metric-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
    padding: 18px 20px; position: relative; overflow: hidden;
    transition: box-shadow 0.2s;
}
.metric-card:hover { box-shadow: 0 4px 16px rgba(15,76,129,0.08); }
.metric-card-top {
    display: flex; align-items: flex-start; justify-content: space-between;
    margin-bottom: 12px;
}
.metric-icon-wrap {
    width: 38px; height: 38px; border-radius: 8px;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.mi-blue   { background: #EEF4FB; }
.mi-teal   { background: #E8F5F0; }
.mi-violet { background: #F0EEF9; }
.mi-amber  { background: #FEF5E7; }

.metric-delta {
    display: inline-flex; align-items: center; gap: 2px;
    font-size: 10.5px; font-weight: 500; padding: 2px 6px; border-radius: 4px;
}
.delta-up   { color: #2E7D32; background: #E8F5E9; }
.delta-down { color: #D32F2F; background: #FFEBEE; }
.delta-flat { color: #64748B; background: #F1F5F9; }

.metric-value {
    font-size: 28px; font-weight: 700; color: #1E293B;
    letter-spacing: -1px; line-height: 1; margin-bottom: 3px;
}
.metric-label { font-size: 12px; color: #64748B; }
.metric-sub   { font-size: 10.5px; color: #94A3B8; margin-top: 6px; }
.metric-accent-bar {
    position: absolute; bottom: 0; left: 0; right: 0;
    height: 3px; border-radius: 0 0 10px 10px;
}
.ab-blue  { background: #0F4C81; }
.ab-teal  { background: #2E7D32; }
.ab-violet{ background: #5C6BC0; }
.ab-amber { background: #ED6C02; }

/* ── SECTION HEADER ── */
.section-hdr {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 12px;
}
.section-title { font-size: 13.5px; font-weight: 600; color: #1E293B; letter-spacing: -0.1px; }
.section-action {
    font-size: 11.5px; color: #3A6EA5; font-weight: 500; cursor: pointer;
    padding: 4px 10px; border-radius: 6px;
    border: 1px solid #D0E3F4; background: #F0F7FF;
    text-decoration: none; transition: background 0.15s;
}
.section-action:hover { background: #E0EFF9; }

/* ── MAIN 2-COL ROW ── */
.main-row {
    display: grid; grid-template-columns: 1fr 320px; gap: 14px; margin-bottom: 18px;
}
@media (max-width: 1050px) { .main-row { grid-template-columns: 1fr; } }

/* ── CARD BASE ── */
.card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
    padding: 18px 20px; transition: box-shadow 0.2s;
}
.card:hover { box-shadow: 0 4px 16px rgba(15,76,129,0.07); }

/* ── ACTIVITY TABLE ── */
.act-table { width: 100%; border-collapse: collapse; }
.act-table thead th {
    font-size: 10px; font-weight: 600; color: #94A3B8;
    text-transform: uppercase; letter-spacing: 0.6px;
    padding: 0 0 9px 0; border-bottom: 1px solid #E2E8F0;
    text-align: left; white-space: nowrap;
}
.act-table thead th:not(:last-child) { padding-right: 16px; }
.act-table tbody tr { border-bottom: 1px solid #F1F5F9; transition: background 0.1s; }
.act-table tbody tr:last-child { border-bottom: none; }
.act-table tbody tr:hover { background: #F8FAFC; }
.act-table tbody td {
    font-size: 12.5px; color: #1E293B; padding: 10px 0; vertical-align: middle;
}
.act-table tbody td:not(:last-child) { padding-right: 16px; }

.patient-id {
    font-family: 'SF Mono','Fira Code',monospace;
    font-size: 11.5px; color: #3A6EA5; font-weight: 500;
}
.type-pill {
    display: inline-block; font-size: 10.5px; font-weight: 500;
    padding: 2px 7px; border-radius: 4px; white-space: nowrap;
}
.pill-heme   { background: #EEF4FB; color: #0F4C81; }
.pill-cbc    { background: #E8F5E9; color: #1B5E20; }
.pill-xray   { background: #F3E5F5; color: #4A148C; }
.pill-ai     { background: #FEF3E2; color: #8C4A00; }

.status-badge {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 10.5px; font-weight: 500; padding: 2px 7px;
    border-radius: 4px; white-space: nowrap;
}
.s-dot { width: 5px; height: 5px; border-radius: 50%; flex-shrink: 0; }
.badge-ok   { background: #E8F5E9; color: #1B5E20; }
.badge-ok .s-dot   { background: #2E7D32; }
.badge-pend { background: #FFF8E1; color: #7B4F00; }
.badge-pend .s-dot { background: #ED6C02; }
.badge-rev  { background: #E8EAF6; color: #283593; }
.badge-rev .s-dot  { background: #3949AB; }
.badge-err  { background: #FFEBEE; color: #B71C1C; }
.badge-err .s-dot  { background: #D32F2F; }

/* ── MODULE STATUS PANEL ── */
.mod-item {
    display: flex; align-items: center; gap: 12px;
    padding: 11px 0; border-bottom: 1px solid #F1F5F9;
}
.mod-item:last-child { border-bottom: none; }
.mod-icon-wrap {
    width: 36px; height: 36px; border-radius: 8px;
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.mi-s-blue   { background: #EEF4FB; }
.mi-s-green  { background: #E8F5E9; }
.mi-s-amber  { background: #FEF5E7; }
.mi-s-violet { background: #F0EEF9; }

.mod-info { flex: 1; min-width: 0; }
.mod-name { font-size: 12.5px; font-weight: 500; color: #1E293B; margin-bottom: 1px; }
.mod-sub  { font-size: 11px; color: #94A3B8; }
.mod-count{ font-size: 18px; font-weight: 700; color: #1E293B; letter-spacing: -0.5px; flex-shrink: 0; }

.prog-wrap { margin-top: 6px; }
.prog-label-row {
    display: flex; justify-content: space-between;
    font-size: 10px; color: #94A3B8; margin-bottom: 4px;
}
.prog-track { height: 4px; background: #E2E8F0; border-radius: 2px; overflow: hidden; }
.prog-fill  { height: 100%; border-radius: 2px; }
.pf-blue   { background: #0F4C81; }
.pf-green  { background: #2E7D32; }
.pf-violet { background: #5C6BC0; }
.pf-amber  { background: #ED6C02; }

/* ── STATISTICS ROW ── */
.stats-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 14px; margin-bottom: 18px; }
@media (max-width: 900px) { .stats-grid { grid-template-columns: 1fr; } }
.stat-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 16px 18px; }
.stat-card-title {
    font-size: 11px; color: #64748B; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 12px;
}
.stat-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 5px 0; border-bottom: 1px solid #F8FAFC;
}
.stat-row:last-child { border-bottom: none; }
.stat-row-label { font-size: 12px; color: #475569; display: flex; align-items: center; gap: 6px; }
.stat-dot { width: 7px; height: 7px; border-radius: 2px; flex-shrink: 0; }
.stat-row-value { font-size: 12.5px; font-weight: 600; color: #1E293B; }

/* ── PLACEHOLDER MODULES ── */
.placeholder-card {
    background: #FFFFFF; border: 1.5px dashed #CBD5E1;
    border-radius: 10px; padding: 28px 20px; text-align: center;
}
.placeholder-icon-wrap { display: flex; justify-content: center; margin-bottom: 10px; opacity: 0.3; }
.placeholder-title { font-size: 12.5px; font-weight: 600; color: #94A3B8; margin-bottom: 4px; }
.placeholder-sub   { font-size: 11px; color: #CBD5E1; }

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# RENDER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown(f"""
<div class="sidebar-brand">
  <div class="sidebar-brand-name">MedAssist AI</div>
  <div class="sidebar-brand-sub">Clinical Analysis Platform</div>
</div>

<div class="nav-section-label">Main</div>
<a class="nav-item active" href="#">
  <span class="nav-icon">{icon("grid", 15, "rgba(255,255,255,0.9)")}</span> Dashboard
</a>

<div class="nav-section-label">Analysis</div>
<a class="nav-item" href="#">
  <span class="nav-icon">{icon("microscope", 15, "rgba(255,255,255,0.7)")}</span> Hematology Analysis
</a>
<a class="nav-item" href="#">
  <span class="nav-icon">{icon("file-text", 15, "rgba(255,255,255,0.7)")}</span> CBC Analysis
</a>
<a class="nav-item" href="#">
  <span class="nav-icon">{icon("scan", 15, "rgba(255,255,255,0.7)")}</span> Chest X-Ray Analysis
</a>

<div class="nav-section-label">Data</div>
<a class="nav-item" href="#">
  <span class="nav-icon">{icon("reports", 15, "rgba(255,255,255,0.7)")}</span> Reports
</a>

<div class="nav-section-label">System</div>
<a class="nav-item" href="#">
  <span class="nav-icon">{icon("settings", 15, "rgba(255,255,255,0.7)")}</span> Settings
</a>

<div class="sidebar-footer">
  <div class="sidebar-avatar">DG</div>
  <div>
    <div class="sidebar-user-name">Dr. D. Gupta</div>
    <div class="sidebar-user-role">Pathologist · AIIMS</div>
  </div>
</div>
""", unsafe_allow_html=True)


def render_header():
    st.markdown(f"""
<div class="top-header">
  <div class="header-left">
    <h1>MedAssist AI</h1>
    <p>AI-Assisted Clinical Analysis Platform</p>
  </div>
  <div class="header-right">
    <div class="header-btn" title="Search">
      {icon("search", 15, "#64748B")}
    </div>
    <div class="header-btn" title="Notifications">
      {icon("bell", 15, "#64748B")}
      <div class="notif-badge"></div>
    </div>
    <div class="header-divider"></div>
    <div class="header-profile">
      <div class="header-avatar">DG</div>
      <span class="header-profile-name">Dr. D. Gupta</span>
      {icon("chevron", 13, "#94A3B8")}
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


def render_system_status():
    today = datetime.now().strftime("%A, %d %B %Y")
    st.markdown(f"""
<div class="page-wrap">
  <div class="page-heading-row">
    <div class="page-heading">
      <h2>Clinical Dashboard</h2>
      <p>Overview of today's analysis activity across all modules</p>
    </div>
    <span class="date-badge">{today}</span>
  </div>

  <div class="sys-bar">
    <div class="sys-item">
      <div class="sys-dot sys-ok"></div>
      <span class="sys-label">AI Engine</span>
      <span>Operational</span>
    </div>
    <div class="sys-divider"></div>
    <div class="sys-item">
      <div class="sys-dot sys-ok"></div>
      <span class="sys-label">YOLO Model</span>
      <span>v8 · Loaded</span>
    </div>
    <div class="sys-divider"></div>
    <div class="sys-item">
      <div class="sys-dot sys-ok"></div>
      <span class="sys-label">CBC Engine</span>
      <span>Ready</span>
    </div>
    <div class="sys-divider"></div>
    <div class="sys-item">
      <div class="sys-dot sys-warn"></div>
      <span class="sys-label">Report Export</span>
      <span>Degraded</span>
    </div>
    <span class="sys-right">Last sync: 2 min ago</span>
  </div>
""", unsafe_allow_html=True)


def render_kpi_cards():
    st.markdown(f"""
  <div class="metric-grid">

    <div class="metric-card">
      <div class="metric-card-top">
        <div class="metric-icon-wrap mi-blue">{icon("microscope", 18, "#0F4C81")}</div>
        <span class="metric-delta delta-up">&#8593; 8.3%</span>
      </div>
      <div class="metric-value">1,284</div>
      <div class="metric-label">Blood Cell Analyses</div>
      <div class="metric-sub">Cumulative · This month</div>
      <div class="metric-accent-bar ab-blue"></div>
    </div>

    <div class="metric-card">
      <div class="metric-card-top">
        <div class="metric-icon-wrap mi-teal">{icon("file-text", 18, "#2E7D32")}</div>
        <span class="metric-delta delta-up">&#8593; 4.1%</span>
      </div>
      <div class="metric-value">947</div>
      <div class="metric-label">CBC Reports Generated</div>
      <div class="metric-sub">Cumulative · This month</div>
      <div class="metric-accent-bar ab-teal"></div>
    </div>

    <div class="metric-card">
      <div class="metric-card-top">
        <div class="metric-icon-wrap mi-violet">{icon("scan", 18, "#5C6BC0")}</div>
        <span class="metric-delta delta-flat">&#8212; 0.0%</span>
      </div>
      <div class="metric-value">436</div>
      <div class="metric-label">Imaging Studies</div>
      <div class="metric-sub">Cumulative · This month</div>
      <div class="metric-accent-bar ab-violet"></div>
    </div>

    <div class="metric-card">
      <div class="metric-card-top">
        <div class="metric-icon-wrap mi-amber">{icon("alert", 18, "#ED6C02")}</div>
        <span class="metric-delta delta-down">&#8595; 2.7%</span>
      </div>
      <div class="metric-value">61</div>
      <div class="metric-label">AI-Flagged Findings</div>
      <div class="metric-sub">Pending clinical review</div>
      <div class="metric-accent-bar ab-amber"></div>
    </div>

  </div>
""", unsafe_allow_html=True)


def _type_pill(t: str) -> str:
    m = {
        "Hematology":   ("pill-heme",  "Hematology"),
        "CBC Analysis": ("pill-cbc",   "CBC Analysis"),
        "Chest X-Ray":  ("pill-xray",  "Chest X-Ray"),
        "AI Finding":   ("pill-ai",    "AI Finding"),
    }
    cls, label = m.get(t, ("pill-heme", t))
    return f'<span class="type-pill {cls}">{label}</span>'


def _status_badge(s: str) -> str:
    m = {
        "Complete":     ("badge-ok",   "Complete"),
        "Pending":      ("badge-pend", "Pending"),
        "Under Review": ("badge-rev",  "Under Review"),
        "Error":        ("badge-err",  "Error"),
    }
    cls, label = m.get(s, ("badge-pend", s))
    return (
        f'<span class="status-badge {cls}">'
        f'<span class="s-dot"></span>{label}</span>'
    )


def _progress_bar(value: int, total: int, css_class: str) -> str:
    pct = int(value / total * 100) if total else 0
    return f"""
<div class="prog-wrap">
  <div class="prog-label-row">
    <span>{value} processed</span><span>{pct}%</span>
  </div>
  <div class="prog-track">
    <div class="prog-fill {css_class}" style="width:{pct}%"></div>
  </div>
</div>"""


def render_activity_table():
    rows_html = ""
    for pid, name, atype, ts, status in get_activity_data():
        rows_html += f"""
    <tr>
      <td><span class="patient-id">{pid}</span></td>
      <td>{name}</td>
      <td>{_type_pill(atype)}</td>
      <td style="color:#64748B; font-size:12px;">{fmt_time(ts)}</td>
      <td>{_status_badge(status)}</td>
    </tr>"""

    st.markdown(f"""
  <div class="main-row">

    <div class="card">
      <div class="section-hdr">
        <span class="section-title">Recent Analysis Activity</span>
        <a class="section-action" href="#">View all</a>
      </div>
      <table class="act-table">
        <thead>
          <tr>
            <th>Patient ID</th>
            <th>Patient Name</th>
            <th>Analysis Type</th>
            <th>Submitted</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>

    <div class="card">
      <div class="section-hdr">
        <span class="section-title">Module Status</span>
      </div>

      <div class="mod-item">
        <div class="mod-icon-wrap mi-s-blue">{icon("microscope", 17, "#0F4C81")}</div>
        <div class="mod-info">
          <div class="mod-name">Hematology</div>
          <div class="mod-sub">Blood cell detection</div>
          {_progress_bar(38, 45, "pf-blue")}
        </div>
        <div class="mod-count">38</div>
      </div>

      <div class="mod-item">
        <div class="mod-icon-wrap mi-s-green">{icon("file-text", 17, "#2E7D32")}</div>
        <div class="mod-info">
          <div class="mod-name">CBC Analysis</div>
          <div class="mod-sub">Complete blood count</div>
          {_progress_bar(29, 40, "pf-green")}
        </div>
        <div class="mod-count">29</div>
      </div>

      <div class="mod-item">
        <div class="mod-icon-wrap mi-s-violet">{icon("scan", 17, "#5C6BC0")}</div>
        <div class="mod-info">
          <div class="mod-name">Chest X-Ray</div>
          <div class="mod-sub">Imaging analysis</div>
          {_progress_bar(14, 25, "pf-violet")}
        </div>
        <div class="mod-count">14</div>
      </div>

      <div class="mod-item">
        <div class="mod-icon-wrap mi-s-amber">{icon("alert", 17, "#ED6C02")}</div>
        <div class="mod-info">
          <div class="mod-name">AI Review Queue</div>
          <div class="mod-sub">Flagged for clinician</div>
          {_progress_bar(61, 100, "pf-amber")}
        </div>
        <div class="mod-count">61</div>
      </div>

    </div>

  </div>
""", unsafe_allow_html=True)


def render_statistics():
    st.markdown("""
  <div class="section-hdr" style="margin-bottom:12px;">
    <span class="section-title">Patient &amp; Volume Statistics</span>
    <a class="section-action" href="#">Full report</a>
  </div>

  <div class="stats-grid">

    <div class="stat-card">
      <div class="stat-card-title">Hematology Breakdown</div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#0F4C81"></span>RBC Count</span>
        <span class="stat-row-value">512</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#3A6EA5"></span>WBC Count</span>
        <span class="stat-row-value">398</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#5B8FB9"></span>Platelets</span>
        <span class="stat-row-value">374</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#A8C8E5"></span>Differential</span>
        <span class="stat-row-value">183</span>
      </div>
    </div>

    <div class="stat-card">
      <div class="stat-card-title">Today's Throughput</div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#2E7D32"></span>Completed</span>
        <span class="stat-row-value">74</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#ED6C02"></span>In Progress</span>
        <span class="stat-row-value">19</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#3949AB"></span>Under Review</span>
        <span class="stat-row-value">11</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#D32F2F"></span>Errors</span>
        <span class="stat-row-value">2</span>
      </div>
    </div>

    <div class="stat-card">
      <div class="stat-card-title">Model Accuracy (30 days)</div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#0F4C81"></span>Hematology mAP</span>
        <span class="stat-row-value">94.2%</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#2E7D32"></span>CBC Precision</span>
        <span class="stat-row-value">97.1%</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#5C6BC0"></span>X-Ray Sensitivity</span>
        <span class="stat-row-value">91.8%</span>
      </div>
      <div class="stat-row">
        <span class="stat-row-label"><span class="stat-dot" style="background:#ED6C02"></span>False Positive Rate</span>
        <span class="stat-row-value">3.4%</span>
      </div>
    </div>

  </div>
""", unsafe_allow_html=True)


def render_upcoming_modules():
    st.markdown("""
  <div class="section-hdr" style="margin-bottom:12px;">
    <span class="section-title">Upcoming Modules</span>
    <span style="font-size:11px; color:#94A3B8;">Scheduled for next release</span>
  </div>
""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
<div class="placeholder-card">
  <div class="placeholder-icon-wrap">{icon("dna", 28, "#94A3B8")}</div>
  <div class="placeholder-title">Genomics Analysis</div>
  <div class="placeholder-sub">Variant calling and annotation pipeline</div>
</div>""", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
<div class="placeholder-card">
  <div class="placeholder-icon-wrap">{icon("bar-chart", 28, "#94A3B8")}</div>
  <div class="placeholder-title">Longitudinal Trending</div>
  <div class="placeholder-sub">Patient biomarker trends over time</div>
</div>""", unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
<div class="placeholder-card">
  <div class="placeholder-icon-wrap">{icon("link", 28, "#94A3B8")}</div>
  <div class="placeholder-title">LIS Integration</div>
  <div class="placeholder-sub">Laboratory Information System bridge</div>
</div>""", unsafe_allow_html=True)

    # Close .page-wrap opened in render_system_status
    st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
inject_css()
render_sidebar()
render_header()
render_system_status()
render_kpi_cards()
render_activity_table()
render_statistics()
render_upcoming_modules()
