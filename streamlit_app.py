"""
Streamlit UI for BlogForge AI — topic input, HITL plan approval, preview, and export.

Run: ``streamlit run streamlit_app.py``
"""

from __future__ import annotations

import json
import re
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from blogforge import (
    BLOG_OUTPUT_DIR,
    CRITIC_REVISION_THRESHOLD,
    Plan,
    blog_images_dir,
    default_initial_state,
    plan_app,
    resolve_markdown_image_src,
    writing_app,
)
from blogforge.markdown_math import normalize_math_delimiters
from blogforge import memory as memory_store


# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="BlogForge AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Premium CSS — Dark editorial theme
# -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root tokens ── */
:root {
    --bg:        #0d0f12;
    --bg-card:   #13161b;
    --bg-raised: #1a1e25;
    --border:    #242830;
    --border-hi: #2e3440;
    --accent:    #e8c97a;
    --accent2:   #7a9ee8;
    --text:      #e8eaf0;
    --text-dim:  #7a7f8e;
    --text-muted:#4a4f5e;
    --success:   #5cb88a;
    --error:     #e87a7a;
    --radius:    12px;
    --radius-lg: 20px;
}

/* ── Full app background ── */
.stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    font-family: 'DM Sans', sans-serif;
}

/* ── Minimal chrome — do NOT hide [data-testid="stHeader"] entirely: the
   sidebar expand/collapse controls live there. Hiding the header leaves users
   stuck when the sidebar is collapsed (state is persisted in the browser). ── */
#MainMenu { visibility: hidden !important; }
footer { visibility: hidden !important; }
[data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stHeader"] {
    background: transparent !important;
    box-shadow: none !important;
}
[data-testid="stHeader"] button[data-testid="stSidebarCollapsedControl"],
[data-testid="stHeader"] button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 999999 !important;
}
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg {
    fill: var(--text) !important;
    color: var(--text) !important;
}

/* ── Main content area ── */
.block-container {
    padding: 2.5rem 3rem 4rem !important;
    max-width: 1400px !important;
}

/* ── Hero header ── */
.hero-wrap {
    display: flex;
    align-items: center;
    gap: 1.2rem;
    margin-bottom: 2.5rem;
    padding-bottom: 2rem;
    border-bottom: 1px solid var(--border);
}
.hero-badge {
    background: linear-gradient(135deg, #e8c97a22, #7a9ee822);
    border: 1px solid var(--accent);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 22px;
    line-height: 1;
}
.hero-title {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 2.4rem;
    font-weight: 400;
    font-style: italic;
    color: var(--text);
    margin: 0;
    line-height: 1.1;
}
.hero-title span { color: var(--accent); }
.hero-sub {
    font-size: 0.875rem;
    color: var(--text-dim);
    margin-top: 4px;
    letter-spacing: 0.02em;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 2rem 1.4rem !important;
}

/* Sidebar section labels */
.sidebar-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 1.6rem 0 0.6rem;
}

/* ── Inputs ── */
[data-testid="stTextArea"] textarea,
[data-testid="stDateInput"] input {
    background: var(--bg-raised) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 12px 14px !important;
    transition: border-color 0.2s;
}
[data-testid="stTextArea"] textarea:focus,
[data-testid="stDateInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px #e8c97a18 !important;
}
[data-testid="stTextArea"] label,
[data-testid="stDateInput"] label,
[data-testid="stSelectbox"] label {
    color: var(--text-dim) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.04em !important;
}

/* ── Generate button ── */
[data-testid="stButton"] > button[kind="primary"],
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #e8c97a, #d4a843) !important;
    color: #0d0f12 !important;
    border: none !important;
    border-radius: var(--radius) !important;
    font-weight: 600 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.03em !important;
    padding: 12px !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 20px #e8c97a30 !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 28px #e8c97a45 !important;
}

/* ── Download buttons ── */
[data-testid="stDownloadButton"] > button {
    background: var(--bg-raised) !important;
    color: var(--text) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: var(--radius) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    padding: 10px 16px !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
[data-testid="stDownloadButton"] > button:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

/* ── Tabs ── */
[data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
    padding-bottom: 0 !important;
    margin-bottom: 2rem !important;
}
[data-baseweb="tab"] {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    color: var(--text-muted) !important;
    padding: 12px 20px !important;
    border-bottom: 2px solid transparent !important;
    background: transparent !important;
    transition: all 0.2s !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
    background: transparent !important;
}
[data-baseweb="tab"]:hover {
    color: var(--text) !important;
}

/* ── Cards / panels ── */
.stat-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.stat-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 6px;
}
.stat-value {
    font-size: 1.05rem;
    color: var(--text);
    font-weight: 400;
}

/* ── Blog article render ── */
.blog-wrap {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 3rem 3.5rem;
    line-height: 1.85;
    max-width: 780px;
    margin: 0 auto 2rem;
}
.blog-wrap h1 {
    font-family: 'Instrument Serif', Georgia, serif !important;
    font-size: 2.5rem !important;
    font-weight: 400 !important;
    color: var(--text) !important;
    border: none !important;
    padding: 0 !important;
    margin-bottom: 0.5rem !important;
}
.blog-wrap h2 {
    font-family: 'Instrument Serif', Georgia, serif !important;
    font-size: 1.6rem !important;
    font-weight: 400 !important;
    font-style: italic !important;
    color: var(--accent) !important;
    margin-top: 2.5rem !important;
    border: none !important;
}
.blog-wrap h3 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: var(--text) !important;
    margin-top: 1.8rem !important;
}
.blog-wrap p {
    color: #c8cad4 !important;
    font-size: 1rem !important;
}
.blog-wrap code {
    font-family: 'JetBrains Mono', monospace !important;
    background: var(--bg-raised) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: 5px !important;
    padding: 2px 7px !important;
    font-size: 0.85em !important;
    color: var(--accent2) !important;
}
.blog-wrap pre {
    background: var(--bg-raised) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: var(--radius) !important;
    padding: 1.2rem 1.4rem !important;
    overflow-x: auto !important;
}
.blog-wrap blockquote {
    border-left: 3px solid var(--accent) !important;
    padding: 0.4rem 0 0.4rem 1.2rem !important;
    color: var(--text-dim) !important;
    font-style: italic !important;
    margin: 1.5rem 0 !important;
    background: #e8c97a08 !important;
    border-radius: 0 8px 8px 0 !important;
}

/* ── Plan view ── */
.plan-header {
    background: linear-gradient(135deg, var(--bg-card), var(--bg-raised));
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
}
.plan-title {
    font-family: 'Instrument Serif', Georgia, serif;
    font-size: 1.8rem;
    color: var(--text);
    font-style: italic;
    margin-bottom: 1rem;
}
.plan-meta {
    display: flex;
    gap: 2rem;
    flex-wrap: wrap;
}
.plan-meta-item { font-size: 0.85rem; color: var(--text-dim); }
.plan-meta-item span { color: var(--text); font-weight: 500; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border-radius: var(--radius) !important;
    overflow: hidden !important;
}

/* ── Alert/info boxes ── */
[data-testid="stAlert"] {
    background: var(--bg-raised) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: var(--radius) !important;
    color: var(--text-dim) !important;
}

/* ── Progress bar ── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, var(--accent), var(--accent2)) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--accent) !important; }

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: var(--bg-raised) !important;
    border: 1px solid var(--border-hi) !important;
    border-radius: var(--radius) !important;
    color: var(--text) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ── Image gallery ── */
.img-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    transition: border-color 0.2s;
    margin-bottom: 1rem;
}
.img-card:hover { border-color: var(--accent); }
.img-caption {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-muted);
    padding: 8px 12px;
    background: var(--bg-raised);
}

/* ── Log viewer ── */
.log-wrap {
    background: var(--bg-raised);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-dim);
    padding: 1.2rem;
    max-height: 600px;
    overflow-y: auto;
}

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 5rem 2rem;
    color: var(--text-muted);
}
.empty-state .icon {
    font-size: 3rem;
    margin-bottom: 1rem;
    opacity: 0.4;
}
.empty-state h3 {
    font-family: 'Instrument Serif', serif;
    font-size: 1.4rem;
    font-weight: 400;
    font-style: italic;
    color: var(--text-dim);
    margin-bottom: 0.5rem;
}
.empty-state p {
    font-size: 0.875rem;
    color: var(--text-muted);
    max-width: 320px;
    margin: 0 auto;
}

/* ── Sidebar logo area ── */
.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 1.8rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid var(--border);
}
.sidebar-logo-mark {
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, #e8c97a, #d4a843);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    color: #0d0f12;
    font-weight: 700;
    flex-shrink: 0;
}
.sidebar-logo-text {
    font-weight: 600;
    font-size: 1rem;
    color: var(--text);
    letter-spacing: -0.01em;
}
.sidebar-logo-sub {
    font-size: 0.72rem;
    color: var(--text-muted);
    letter-spacing: 0.04em;
}
</style>
""", unsafe_allow_html=True)


# -----------------------------
# Helpers
# -----------------------------
def safe_slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return s or "blog"


def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(md_filename, md_text.encode("utf-8"))
        if images_dir.exists():
            for p in images_dir.rglob("*"):
                if p.is_file():
                    z.write(p, arcname=f"images/{p.name}")
    return buf.getvalue()


# -----------------------------
# Hero Header
# -----------------------------
st.markdown("""
<div class="hero-wrap">
    <div class="hero-badge">✦</div>
    <div>
        <div class="hero-title">BlogForge <span>AI</span></div>
        <div class="hero-sub">Research-backed technical blogs — generated end-to-end with multi-agent AI</div>
    </div>
</div>
""", unsafe_allow_html=True)


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-mark">✦</div>
        <div>
            <div class="sidebar-logo-text">BlogForge</div>
            <div class="sidebar-logo-sub">AI &nbsp;·&nbsp; v2.0</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-label">Topic</div>', unsafe_allow_html=True)
    topic = st.text_area(
        "Topic",
        key="blog_topic",
        label_visibility="collapsed",
        placeholder="e.g. How RAG improves LLM accuracy in production...",
        height=130,
    )

    st.markdown('<div class="sidebar-label">As-of Date</div>', unsafe_allow_html=True)
    as_of = st.date_input("Date", value=date.today(), label_visibility="collapsed")

    st.markdown('<div class="sidebar-label">Human-in-the-loop</div>', unsafe_allow_html=True)
    require_approval = st.checkbox(
        "Review & approve plan before writing",
        value=True,
        help="When checked, the pipeline stops after planning so you can edit "
             "sections/bullets/word counts before any writer agent runs.",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    plan_btn_label = "✦  Generate Plan" if require_approval else "✦  Generate Blog"
    run_btn = st.button(plan_btn_label, use_container_width=True)

    st.markdown('<div class="sidebar-label">Past Blogs</div>', unsafe_allow_html=True)
    # Exclude README.md, CHANGELOG.md and other non-blog files
    BLOG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        (p for p in BLOG_OUTPUT_DIR.glob("*.md") if p.name.lower() != "readme.md"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if files:
        selected = st.selectbox("Select blog", files, format_func=lambda f: f.stem.replace("_", " ").title(), label_visibility="collapsed")
        if st.button("Load Blog", use_container_width=True):
            st.session_state["last_out"] = {
                "final": selected.read_text(encoding="utf-8"),
                "plan": None,
                "evidence": [],
                "image_specs": []
            }
            st.rerun()
    else:
        st.markdown(
            '<p style="font-size:0.8rem;color:#4a4f5e;margin-top:0.3rem;">No saved blogs yet</p>',
            unsafe_allow_html=True
        )

    # Pipeline steps indicator
    st.markdown('<div class="sidebar-label">Pipeline</div>', unsafe_allow_html=True)
    pipeline_steps = [
        ("Router", "routes topic to research mode"),
        ("Research", "fetches web evidence"),
        ("Memory", "recalls related past blogs"),
        ("Orchestrator", "builds structured plan"),
        ("Human approval", "you review/edit the plan" if require_approval else "skipped (auto mode)"),
        ("Workers", "writes each section"),
        ("Critic", "scores groundedness, self-corrects"),
        ("Reducer", "merges + adds images"),
    ]
    pipeline_html = ""
    for name, desc in pipeline_steps:
        pipeline_html += f"""
        <div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:10px;">
            <div style="width:6px;height:6px;border-radius:50%;background:#2e3440;flex-shrink:0;margin-top:5px;"></div>
            <div>
                <span style="font-size:0.8rem;color:#7a7f8e;font-weight:500;">{name}</span>
                <br><span style="font-size:0.72rem;color:#4a4f5e;">{desc}</span>
            </div>
        </div>"""
    st.markdown(pipeline_html, unsafe_allow_html=True)


# -----------------------------
# Tabs
# -----------------------------
tab_preview, tab_plan, tab_evidence, tab_eval, tab_memory, tab_images, tab_logs = st.tabs(
    ["  Blog Preview  ", "  Content Plan  ", "  Research  ", "  Evaluation  ",
     "  Memory  ", "  Images  ", "  Debug  "]
)

# -----------------------------
# Session State Init
# -----------------------------
if "last_out" not in st.session_state:
    st.session_state["last_out"] = None
if "draft_state" not in st.session_state:
    st.session_state["draft_state"] = None

run_generate = bool(run_btn or st.session_state.pop("run_generate", False))

# -----------------------------
# Run — Phase 1: Plan (always runs router -> research -> orchestrator)
# -----------------------------
if run_generate:
    active_topic = (st.session_state.get("blog_topic") or topic or "").strip()
    if not active_topic:
        st.warning("Please enter a topic before generating.")
        st.stop()

    inputs = default_initial_state(active_topic)

    gen_area = st.empty()
    try:
        with gen_area.container():
            with st.spinner("Routing, researching & planning…"):
                plan_state = plan_app.invoke(inputs)
        gen_area.empty()

        if require_approval:
            # Stop here — human reviews/edits the plan in the Content Plan tab.
            st.session_state["draft_state"] = plan_state
            st.session_state["last_out"] = None
            st.toast("✓ Plan ready — review it in the Content Plan tab", icon="🧩")
            st.rerun()
        else:
            # Auto mode: immediately continue to writing (no approval pause).
            with gen_area.container():
                with st.spinner("Writing sections, self-critiquing & adding images — this takes 1–2 minutes…"):
                    final_state = writing_app.invoke(plan_state)
            gen_area.empty()
            st.session_state["draft_state"] = None
            st.session_state["last_out"] = final_state
            st.toast("✓ Blog generated successfully!", icon="✅")
            st.rerun()

    except Exception as e:
        gen_area.empty()
        st.error(f"✕ Error: {e}")

# -----------------------------
# Run — Phase 2: Approve & Write (human-in-the-loop resume point)
# The editor + "Approve & Write Blog" button live in the Content Plan tab
# (rendered further below); when clicked, they set `trigger_write` and rerun,
# and this block does the actual writing-phase invocation on the next run.
# -----------------------------
if st.session_state.get("trigger_write"):
    st.session_state["trigger_write"] = False
    edited_plan = st.session_state.get("edited_plan_dict")
    draft_state = dict(st.session_state["draft_state"])
    if edited_plan is not None:
        try:
            draft_state["plan"] = Plan(**edited_plan)
        except Exception as e:
            st.error(f"✕ Could not apply your edits (invalid plan): {e}")
            st.stop()

    gen_area2 = st.empty()
    try:
        with gen_area2.container():
            with st.spinner("Writing sections, self-critiquing & adding images — this takes 1–2 minutes…"):
                final_state = writing_app.invoke(draft_state)
        gen_area2.empty()
        st.session_state["last_out"] = final_state
        st.session_state["draft_state"] = None
        st.toast("✓ Blog generated successfully!", icon="✅")
        st.rerun()
    except Exception as e:
        gen_area2.empty()
        st.error(f"✕ Error: {e}")

# -----------------------------
# Content Plan tab — human-in-the-loop draft editor
# Shown only while a plan is awaiting approval (draft_state set, no output yet).
# -----------------------------
draft_state = st.session_state.get("draft_state")
if require_approval and draft_state and not st.session_state.get("last_out"):
    with tab_plan:
        plan_obj = draft_state.get("plan")
        if plan_obj:
            plan_dict = plan_obj.model_dump() if hasattr(plan_obj, "model_dump") else plan_obj

            st.markdown(f"""
            <div class="plan-header">
                <div class="plan-title">{plan_dict.get("blog_title", "Untitled")}</div>
                <div class="plan-meta">
                    <div class="plan-meta-item">Audience &nbsp;<span>{plan_dict.get("audience", "—")}</span></div>
                    <div class="plan-meta-item">Tone &nbsp;<span>{plan_dict.get("tone", "—")}</span></div>
                    <div class="plan-meta-item">Mode &nbsp;<span>{draft_state.get("mode", "—")}</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.info(
                "🧑‍⚖️ **Human-in-the-loop checkpoint** — edit titles, bullets, word "
                "targets, or citation/code flags below, then click **Approve & Write "
                "Blog** to let the writer agents continue."
            )

            tasks = plan_dict.get("tasks", [])
            edit_rows = [{
                "id": t.get("id"),
                "title": t.get("title", ""),
                "goal": t.get("goal", ""),
                "bullets": " | ".join(t.get("bullets", [])),
                "target_words": t.get("target_words", 200),
                "requires_citations": bool(t.get("requires_citations", False)),
                "requires_code": bool(t.get("requires_code", False)),
            } for t in tasks]

            edited_df = st.data_editor(
                pd.DataFrame(edit_rows),
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                column_config={
                    "bullets": st.column_config.TextColumn("Bullets (separate with |)", width="large"),
                    "id": st.column_config.NumberColumn("ID", disabled=True),
                },
                key="plan_editor",
            )

            # Rebuild a valid Plan dict from the edited rows for the Approve step.
            originals_by_id = {t.get("id"): t for t in tasks}
            edited_tasks = []
            for _, row in edited_df.iterrows():
                tid = int(row["id"])
                original = originals_by_id.get(tid, {})
                bullets = [b.strip() for b in str(row["bullets"]).split("|") if b.strip()]
                while len(bullets) < 3:
                    bullets.append("(edit this bullet)")
                edited_tasks.append({
                    "id": tid,
                    "title": row["title"],
                    "goal": row["goal"],
                    "bullets": bullets[:4],
                    "target_words": int(row["target_words"]),
                    "tags": original.get("tags", []),
                    "requires_research": original.get("requires_research", False),
                    "requires_citations": bool(row["requires_citations"]),
                    "requires_code": bool(row["requires_code"]),
                })

            st.session_state["edited_plan_dict"] = {
                "blog_title": plan_dict.get("blog_title"),
                "audience": plan_dict.get("audience"),
                "tone": plan_dict.get("tone"),
                "blog_kind": plan_dict.get("blog_kind"),
                "constraints": plan_dict.get("constraints", []),
                "tasks": edited_tasks,
            }

            if draft_state.get("memory_context"):
                with st.expander(f"🧠 Related past blogs recalled from memory ({len(draft_state['memory_context'])})"):
                    for m in draft_state["memory_context"]:
                        st.markdown(
                            f"- **{m.get('blog_title')}** — tone: {m.get('tone')}, "
                            f"kind: {m.get('blog_kind')}, quality: {m.get('quality_score')}"
                        )

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("✅  Approve & Write Blog", type="primary"):
                st.session_state["trigger_write"] = True
                st.rerun()
        else:
            st.warning("Plan generation did not return a plan. Please try again.")

# -----------------------------
# Render Output
# -----------------------------
out = st.session_state.get("last_out")

if out:
    final_md = out.get("final", "")

    # ── Blog Preview ──
    with tab_preview:
        if final_md:
            # Pre-process: strip all <p align="center"><img ...></p> and ![...](...) blocks
            # so we can render images via st.image() and the rest as markdown.
            # This regex captures: bare markdown images, bare <img> tags,
            # AND <p align="center">...<img ...>...</p> wrappers (what the pipeline produces).
            IMAGE_BLOCK_RE = re.compile(
                r"(<p[^>]*>\s*<img\s[^>]*src=[\"']images/([^\"']+)[\"'][^>]*/?>.*?</p>)"
                r"|(<img\s[^>]*src=[\"']images/([^\"']+)[\"'][^>]*/?>\s*(?:<p[^>]*>.*?</p>)?)"
                r"|(!\[([^\]]*)\]\(images/([^\)]+)\))",
                re.DOTALL | re.IGNORECASE
            )

            def extract_caption(block: str) -> str:
                """Pull caption from <em>...</em> near the image block."""
                m = re.search(r'<em>(.*?)</em>', block, re.DOTALL)
                return m.group(1).strip() if m else ""

            # Split the markdown into text chunks and image blocks
            parts = []
            last = 0
            for m in IMAGE_BLOCK_RE.finditer(final_md):
                if m.start() > last:
                    parts.append(("text", final_md[last:m.start()]))
                block = m.group(0)
                # Determine image path
                img_path = m.group(2) or m.group(4) or m.group(7) or ""
                caption = extract_caption(block) or m.group(6) or ""
                parts.append(("image", f"images/{img_path}", caption))
                last = m.end()
            if last < len(final_md):
                parts.append(("text", final_md[last:]))

            with st.container(border=True):
                for part in parts:
                    if part[0] == "image":
                        img_path = part[1]
                        caption = part[2]
                        resolved = resolve_markdown_image_src(img_path)
                        if resolved.exists():
                            col1, col2, col3 = st.columns([1, 6, 1])
                            with col2:
                                st.image(str(resolved), caption=caption or None, use_container_width=True)
                        else:
                            st.markdown(
                                f'<p style="font-size:0.8rem;color:#4a4f5e;font-style:italic;text-align:center;">⚠ Image not found: {img_path}</p>',
                                unsafe_allow_html=True
                            )
                    else:
                        text = part[1]
                        # Strip any leftover <p align="center"><em>caption</em></p> lines
                        # that were adjacent to image blocks (already extracted above)
                        text = re.sub(r'<p[^>]*>\s*<em>[^<]*</em>\s*</p>', '', text, flags=re.DOTALL)
                        if text.strip():
                            st.markdown(normalize_math_delimiters(text))

            title = "blog"
            if out.get("plan"):
                title = out["plan"].blog_title
            filename = f"{safe_slug(title)}.md"

            st.markdown('<div style="max-width:780px;margin:0 auto;margin-top:1rem;">', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    "⬇  Download Markdown",
                    final_md,
                    file_name=filename
                )
            with col2:
                st.download_button(
                    "⬇  Download Bundle (.zip)",
                    bundle_zip(final_md, filename, blog_images_dir()),
                    file_name=f"{safe_slug(title)}.zip"
                )
            st.markdown('</div>', unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="empty-state">
                <div class="icon">📄</div>
                <h3>No blog generated yet</h3>
                <p>Enter a topic in the sidebar and click Generate to create your first post.</p>
            </div>
            """, unsafe_allow_html=True)

    # ── Plan ──
    with tab_plan:
        plan = out.get("plan")

        if plan:
            if hasattr(plan, "model_dump"):
                plan = plan.model_dump()

            st.markdown(f"""
            <div class="plan-header">
                <div class="plan-title">{plan.get("blog_title", "Untitled")}</div>
                <div class="plan-meta">
                    <div class="plan-meta-item">Audience &nbsp;<span>{plan.get("audience", "—")}</span></div>
                    <div class="plan-meta-item">Tone &nbsp;<span>{plan.get("tone", "—")}</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            tasks = plan.get("tasks", [])
            if tasks:
                df = pd.DataFrame(tasks)
                st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="icon">🧩</div>
                <h3>No plan available</h3>
                <p>The content plan will appear here after generation.</p>
            </div>
            """, unsafe_allow_html=True)

    # ── Research / Evidence ──
    with tab_evidence:
        evidence = out.get("evidence", [])

        if evidence:
            rows = []
            for e in evidence:
                if hasattr(e, "model_dump"):
                    e = e.model_dump()
                rows.append({
                    "Title": e.get("title"),
                    "Source": e.get("source"),
                    "URL": e.get("url")
                })
            df_ev = pd.DataFrame(rows)
            st.dataframe(df_ev, use_container_width=True, hide_index=True)

            st.markdown(
                f'<p style="font-size:0.8rem;color:#4a4f5e;margin-top:0.6rem;">{len(rows)} sources retrieved</p>',
                unsafe_allow_html=True
            )
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="icon">🔎</div>
                <h3>No research data</h3>
                <p>Research sources will appear here when the blog uses web research mode.</p>
            </div>
            """, unsafe_allow_html=True)

    # ── Evaluation (reflection / self-critique) ──
    with tab_eval:
        critic_report = out.get("critic_report", [])
        quality_score = out.get("quality_score")

        if critic_report:
            if quality_score is not None:
                score_color = "#5cb88a" if quality_score >= 85 else (
                    "#e8c97a" if quality_score >= CRITIC_REVISION_THRESHOLD else "#e87a7a"
                )
                band = (
                    "strong factual grounding"
                    if quality_score >= 85
                    else (
                        "acceptable; review flagged sections"
                        if quality_score >= CRITIC_REVISION_THRESHOLD
                        else "weak grounding — read unsupported claims before publishing"
                    )
                )
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">Overall Groundedness / Quality Score</div>
                    <div class="stat-value" style="font-size:1.8rem;color:{score_color};">{quality_score} / 100</div>
                    <div style="font-size:0.85rem;color:#7a7f8e;margin-top:0.35rem;">{band}</div>
                </div>
                """, unsafe_allow_html=True)

            rows = []
            for c in critic_report:
                rows.append({
                    "Section": c.get("title", c.get("section_id")),
                    "Groundedness": c.get("groundedness_score"),
                    "Self-corrected?": "✓ rewritten" if c.get("revised") else "—",
                    "Flagged claims": ", ".join(c.get("unsupported_claims", [])) or "—",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.markdown(
                '<p style="font-size:0.8rem;color:#4a4f5e;margin-top:0.6rem;">'
                'The Critic agent scores each citation-requiring / open_book section for '
                'groundedness against the Evidence pool, then triggers one bounded rewrite '
                f'pass for any section scoring below {CRITIC_REVISION_THRESHOLD}.</p>',
                unsafe_allow_html=True
            )
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="icon">🪞</div>
                <h3>No evaluation data</h3>
                <p>Self-critique / groundedness scores will appear here after generation.</p>
            </div>
            """, unsafe_allow_html=True)

    # ── Images ──
    with tab_images:
        images_dir = blog_images_dir()
        image_specs = out.get("image_specs", [])

        if image_specs:
            cols = st.columns(3, gap="medium")
            for i, spec in enumerate(image_specs):
                filename = spec.get("filename")
                if filename:
                    img_path = images_dir / filename
                    if img_path.exists():
                        with cols[i % 3]:
                            st.markdown('<div class="img-card">', unsafe_allow_html=True)
                            st.image(str(img_path), use_container_width=True)
                            st.markdown(
                                f'<div class="img-caption">{filename}</div>',
                                unsafe_allow_html=True
                            )
                            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="icon">🖼</div>
                <h3>No images generated</h3>
                <p>AI-generated images for this blog will appear here.</p>
            </div>
            """, unsafe_allow_html=True)

    # ── Debug Logs ──
    with tab_logs:
        def serialize(obj):
            if hasattr(obj, "model_dump"):
                return obj.model_dump()
            if isinstance(obj, list):
                return [serialize(x) for x in obj]
            if isinstance(obj, dict):
                return {k: serialize(v) for k, v in obj.items()}
            return obj

        safe_out = serialize(out)
        log_str = json.dumps(safe_out, indent=2)

        st.markdown(
            f'<div class="log-wrap"><pre style="margin:0;white-space:pre-wrap;word-break:break-word;">{log_str}</pre></div>',
            unsafe_allow_html=True
        )

else:
    # ── No output yet ──
    with tab_preview:
        st.markdown("""
        <div class="empty-state">
            <div class="icon">✦</div>
            <h3>Ready to generate</h3>
            <p>Use the <strong style="color:#e8c97a;">left sidebar</strong> for topic and generate.
            If it is collapsed, click the <strong style="color:#e8c97a;">arrow</strong> on the left edge of the page to reopen it.</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("#### Or generate here")
        quick_topic = st.text_input(
            "Topic",
            placeholder="e.g. How RAG improves LLM accuracy in production…",
            label_visibility="collapsed",
            key="main_quick_topic",
        )
        if st.button("✦  Generate from main panel", use_container_width=True):
            if quick_topic.strip():
                st.session_state["blog_topic"] = quick_topic.strip()
                st.session_state["run_generate"] = True
                st.rerun()
            else:
                st.warning("Enter a topic first.")

# -----------------------------
# Memory tab — long-term memory store (always visible, independent of `out`)
# -----------------------------
with tab_memory:
    memories = memory_store.all_memories()
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">Long-Term Memory</div>
        <div class="stat-value">{len(memories)} blog(s) remembered across sessions</div>
    </div>
    """, unsafe_allow_html=True)

    this_run_memory = (out or {}).get("memory_context") or (st.session_state.get("draft_state") or {}).get("memory_context")
    if this_run_memory:
        st.markdown("**Recalled for the current topic:**")
        for m in this_run_memory:
            st.markdown(
                f"- **{m.get('blog_title')}** — tone: {m.get('tone')}, "
                f"kind: {m.get('blog_kind')}, quality: {m.get('quality_score')}"
            )
        st.markdown("<br>", unsafe_allow_html=True)

    if memories:
        st.markdown("**Full memory log** (most recent last):")
        df_mem = pd.DataFrame(memories)
        st.dataframe(df_mem, use_container_width=True, hide_index=True)
    else:
        st.markdown("""
        <div class="empty-state">
            <div class="icon">🧠</div>
            <h3>No memories yet</h3>
            <p>Every blog you generate is remembered here (topic, tone, quality
            score) so future runs on related topics can recall it automatically.</p>
        </div>
        """, unsafe_allow_html=True)
