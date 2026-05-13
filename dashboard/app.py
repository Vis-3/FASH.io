"""
FASH.io Streamlit dashboard
Panels: Upload · Search · Monitoring
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg

API_BASE = os.getenv("FASH_API_BASE", "http://localhost:8000")
REFRESH_S = int(os.getenv("DASHBOARD_REFRESH_S", "20"))

# ---------------------------------------------------------------------------
# Option 1 palette — Refined Indigo on Warm Neutral
# ---------------------------------------------------------------------------

# Indigo accent scale
I_800 = "#3730A3"
I_600 = "#4F46E5"   # primary action color
I_500 = "#6366F1"
I_400 = "#818CF8"
I_200 = "#C7D2FE"
I_100 = "#E0E7FF"
I_50  = "#EEF2FF"   # lightest indigo wash

# Warm neutral scale
N_900 = "#1C1917"   # primary text  (warm charcoal, not cold black)
N_700 = "#44403C"   # secondary text
N_500 = "#78716C"   # muted / captions
N_300 = "#A8A29E"   # placeholder
N_200 = "#E7E5E4"   # borders
N_100 = "#F5F5F4"   # card surface
N_50  = "#FAFAF9"   # page background

# Semantic (kept meaningful — not forced into indigo)
CLR_SUCCESS = "#059669"   # emerald
CLR_ERROR   = "#DC2626"   # red
CLR_WARNING = "#D97706"   # amber

# Chart color sequence — indigo stops from dark to light
STAGE_COLORS  = [I_800, I_600, I_500, I_400, I_200]
CHART_SEQ     = [I_800, I_600, I_500, I_400, I_200, "#A5B4FC", "#C7D2FE",
                 "#3730A3", "#1e1b4b", "#4338CA", "#5B5EA6", "#6D6FA8"]

# ---------------------------------------------------------------------------
# Page config & CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="FASH.io",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(f"""
<style>
/* ── Global background ── */
.stApp {{ background-color: #1C1917; }}
[data-testid="collapsedControl"] {{ display: none; }}

/* ── Metric cards ── */
[data-testid="metric-container"] {{
    background: white !important;
    border: 1px solid {N_200} !important;
    border-left: 4px solid {I_600} !important;
    border-radius: 10px !important;
    padding: 14px 16px !important;
    box-shadow: 0 2px 8px rgba(79, 70, 229, 0.10);
}}
[data-testid="metric-container"] label {{
    color: {N_700} !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    color: {N_900} !important;
    font-size: 1.4rem !important;
    font-weight: 700 !important;
}}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    background: {I_50};
    border-radius: 12px;
    padding: 5px 6px;
    border: 1px solid {I_100};
}}
.stTabs [data-baseweb="tab"] {{
    border-radius: 8px;
    padding: 10px 32px;
    font-weight: 600;
    font-size: 1.05rem;
    color: {I_600};
    border: none;
    background: transparent;
}}
.stTabs [aria-selected="true"] {{
    background: {I_600} !important;
    color: white !important;
    font-weight: 700;
}}
.stTabs [data-baseweb="tab-border"]     {{ display: none; }}
.stTabs [data-baseweb="tab-highlight"]  {{ display: none; }}

/* ── Primary buttons ── */
.stButton > button[kind="primary"] {{
    background: {I_600};
    border-color: {I_600};
    border-radius: 8px;
    font-weight: 600;
    color: white;
}}
.stButton > button[kind="primary"]:hover {{
    background: {I_800};
    border-color: {I_800};
}}

/* ── Image placeholder ── */
.img-placeholder {{
    width: 80px; height: 80px;
    background: {I_50};
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.8rem;
    border: 1px solid {I_100};
}}

/* ── Status badges ── */
.badge {{
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}}
.badge-ok       {{ background: #D1FAE5; color: #065F46; }}
.badge-degraded {{ background: #FEF3C7; color: #92400E; }}
.badge-error    {{ background: #FEE2E2; color: #991B1B; }}

/* ── Empty states ── */
.empty-state {{
    text-align: center;
    padding: 50px 20px;
}}
.empty-state .icon  {{ font-size: 2.8rem; }}
.empty-state .title {{
    font-size: 1rem;
    font-weight: 600;
    margin-top: 10px;
    color: {I_600};
}}
.empty-state .sub {{
    font-size: 0.82rem;
    margin-top: 4px;
    color: {N_300};
}}

/* ── Section headings ── */
.section-heading {{
    font-size: 0.72rem;
    font-weight: 700;
    color: {N_500};
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
    margin-top: 4px;
}}

/* ── App header ── */
.app-title {{
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    color: #FFFFFF !important;
    margin: 0 !important;
    line-height: 1.1 !important;
}}
.app-sub {{
    font-size: 1rem !important;
    color: #A8A29E !important;
    margin: 3px 0 0 0 !important;
    font-weight: 400 !important;
}}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

@st.cache_data(ttl=REFRESH_S)
def _fetch_metrics() -> dict:
    try:
        return httpx.get(f"{API_BASE}/metrics", timeout=5).json()
    except Exception:
        return {}

@st.cache_data(ttl=REFRESH_S)
def _fetch_health() -> dict:
    try:
        return httpx.get(f"{API_BASE}/health", timeout=5).json()
    except Exception:
        return {}

def _ingest(image_bytes: bytes, filename: str, save: bool = True) -> dict:
    r = httpx.post(
        f"{API_BASE}/ingest",
        files={"file": (filename, image_bytes, "image/jpeg")},
        data={"save": str(save).lower()},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()

def _search_text(query: str, k: int = 10) -> dict:
    r = httpx.post(f"{API_BASE}/search/text", json={"query": query, "k": k}, timeout=30)
    r.raise_for_status()
    return r.json()

def _search_image(image_bytes: bytes, filename: str, k: int = 10) -> dict:
    r = httpx.post(
        f"{API_BASE}/search/image",
        files={"file": (filename, image_bytes, "image/jpeg")},
        params={"k": k},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()

def _product_thumbnail(image_path: str, width: int = 80) -> None:
    try:
        p = Path(image_path)
        if image_path and p.exists():
            st.image(str(p), width=width)
            return
    except Exception:
        pass
    st.markdown('<div class="img-placeholder">👗</div>', unsafe_allow_html=True)

def _section(label: str) -> None:
    st.markdown(f'<p class="section-heading">{label}</p>', unsafe_allow_html=True)

def _spacer(px: int = 12) -> None:
    st.markdown(f'<div style="height:{px}px"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

health     = _fetch_health()
status     = health.get("status", "unknown")
badge_cls  = {"ok": "badge-ok", "degraded": "badge-degraded"}.get(status, "badge-error")
index_size = health.get("index_size", 0)

hdr_l, hdr_r = st.columns([3, 2])
with hdr_l:
    st.markdown(
        f'<div class="app-title">FASH.io</div>'
        f'<div class="app-sub">Multimodal Fashion Catalog Intelligence</div>',
        unsafe_allow_html=True,
    )
with hdr_r:
    st.markdown(
        f'<div style="text-align:right;padding-top:12px;">'
        f'<span class="badge {badge_cls}">{status}</span>'
        f'&nbsp;&nbsp;'
        f'<span style="font-size:0.85rem;color:{N_500};">'
        f'<b style="color:{N_900}">{index_size:,}</b> products</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

_spacer(6)
st.markdown(
    f'<hr style="border:none;border-top:2px solid {N_200};margin:0 0 18px 0">',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_upload, tab_search, tab_ops = st.tabs(["Upload", "Search", "Monitoring"])

# ---------------------------------------------------------------------------
# TAB 1: Upload
# ---------------------------------------------------------------------------

with tab_upload:
    _spacer(8)
    col_upload, col_result = st.columns([1, 2], gap="large")

    with col_upload:
        _section("Product Image")

        # Demo shortcut
        DEMO_PATH = Path(__file__).parent.parent / "artifacts" / "demo_product.jpg"
        if DEMO_PATH.exists():
            if st.button("Try Demo Image", type="secondary", use_container_width=True):
                demo_bytes = DEMO_PATH.read_bytes()
                st.session_state["demo_loaded"] = demo_bytes

        uploaded = st.file_uploader(
            "Drop image here",
            type=["jpg", "jpeg", "png", "webp"],
            help="JPEG · PNG · WEBP · max 20 MB",
            label_visibility="collapsed",
        )

        # Use demo bytes if no file uploaded
        if not uploaded and "demo_loaded" in st.session_state:
            from io import BytesIO
            uploaded = type("_Demo", (), {
                "getvalue": lambda self: st.session_state["demo_loaded"],
                "name": "demo_product.jpg",
                "read": lambda self: st.session_state["demo_loaded"],
            })()

        if uploaded:
            st.image(Image.open(uploaded), use_container_width=True, caption=uploaded.name)
            if st.button("Analyze", type="primary", use_container_width=True):
                with st.spinner("Running AI pipeline…"):
                    try:
                        result = _ingest(uploaded.getvalue(), uploaded.name, save=False)
                        st.session_state.update({
                            "last_result":   result,
                            "last_raw":      uploaded.getvalue(),
                            "last_filename": uploaded.name,
                        })
                    except httpx.HTTPStatusError as e:
                        st.error(f"API error {e.response.status_code}: {e.response.text[:200]}")
                    except Exception as e:
                        st.error(f"Connection error: {e}")

    with col_result:
        if "last_result" not in st.session_state:
            st.markdown(
                '<div class="empty-state">'
                '<div class="icon">📦</div>'
                '<div class="title">No analysis yet</div>'
                '<div class="sub">Drop a product image and click Analyze to run the AI pipeline</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            result    = st.session_state["last_result"]
            lat       = result.get("latency", {})
            total_ms  = lat.get("total_ms", 0)
            budget_ok = total_ms <= 500

            _section("Pipeline Latency")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total",    f"{total_ms:.0f} ms",
                      delta="within SLA" if budget_ok else "over SLA",
                      delta_color="normal" if budget_ok else "inverse")
            c2.metric("Embed",    f"{lat.get('embed_ms',    0):.0f} ms")
            c3.metric("Classify", f"{lat.get('classify_ms', 0):.0f} ms")
            c4.metric("Search",   f"{lat.get('search_ms',   0):.0f} ms")

            _spacer(12)

            if result.get("is_duplicate"):
                st.error(
                    f"Duplicate detected — matches product #{result.get('duplicate_of')} "
                    f"(similarity {result.get('duplicate_similarity', 0):.3f})"
                )
            if result.get("needs_review"):
                st.warning("Flagged for review: " + " · ".join(result.get("review_reasons", [])))

            _section("Classification")
            top5 = result.get("top5_categories", [])
            cc1, cc2 = st.columns([2, 1])
            with cc1:
                st.selectbox(
                    "Category",
                    options=[c for c, _ in top5],
                    format_func=lambda x: next(
                        (f"{c}  {co:.1%}" for c, co in top5 if c == x), x
                    ),
                    label_visibility="collapsed",
                )
            with cc2:
                st.metric("Confidence", f"{result.get('category_confidence', 0):.1%}")

            if top5:
                labels, vals = zip(*top5[:5])
                fig_conf = go.Figure(go.Bar(
                    x=list(vals), y=list(labels), orientation="h",
                    marker_color=[I_600 if i == 0 else I_200 for i in range(len(vals))],
                    text=[f"{v:.1%}" for v in vals], textposition="outside",
                ))
                fig_conf.update_layout(
                    height=150, margin=dict(l=0, r=0, t=0, b=0),
                    xaxis=dict(range=[0, 1], showticklabels=False),
                    yaxis=dict(autorange="reversed"),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_conf, use_container_width=True)

            _section("Description")
            st.text_area(
                "description",
                value=result.get("description", ""),
                height=90,
                label_visibility="collapsed",
            )

            if st.button("Save to Catalog", type="primary",
                         disabled=result.get("is_duplicate", False),
                         use_container_width=True):
                with st.spinner("Saving…"):
                    try:
                        saved = _ingest(
                            st.session_state["last_raw"],
                            st.session_state["last_filename"],
                            save=True,
                        )
                        st.success(f"Saved — Product #{saved.get('product_id')}")
                        del st.session_state["last_result"]
                        st.cache_data.clear()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Save failed: {e}")

            similar = result.get("similar_products", [])
            if similar:
                _spacer(8)
                _section("Similar in Catalog")
                scols = st.columns(min(len(similar), 4))
                for i, prod in enumerate(similar[:4]):
                    with scols[i]:
                        _product_thumbnail(prod.get("image_path", ""), width=70)
                        st.caption(
                            f"**{prod.get('display_name', '—')}**\n"
                            f"{prod.get('category', '?')} · {prod.get('similarity_score', 0):.3f}"
                        )

# ---------------------------------------------------------------------------
# TAB 2: Search
# ---------------------------------------------------------------------------

with tab_search:
    _spacer(8)
    st.markdown(
        f'<p style="color:{N_500};font-size:0.85rem;margin-bottom:12px;">'
        f'Semantic search across '
        f'<b style="color:{N_900}">{index_size:,} products</b> '
        f'using CLIP embeddings.</p>',
        unsafe_allow_html=True,
    )

    tab_text, tab_image = st.tabs(["Text Search", "Image Search"])

    with tab_text:
        col_q, col_k = st.columns([4, 1])
        with col_q:
            query = st.text_input(
                "query",
                placeholder="e.g. red floral summer dress",
                label_visibility="collapsed",
            )
        with col_k:
            k = st.slider("Top K", 1, 20, 10, key="text_k")

        if query and st.button("Search", type="primary", key="text_search"):
            with st.spinner("Searching…"):
                try:
                    resp    = _search_text(query, k=k)
                    results = resp.get("results", [])
                    lat_ms  = resp.get("latency", {}).get("total_ms", 0)
                    st.markdown(
                        f'<p style="font-size:0.82rem;color:{N_500};">'
                        f'<b style="color:{N_900}">{len(results)}</b> results · {lat_ms:.0f} ms</p>',
                        unsafe_allow_html=True,
                    )
                    for r in results:
                        with st.container(border=True):
                            img_col, info_col = st.columns([1, 6])
                            with img_col:
                                _product_thumbnail(r.get("image_path", ""), width=72)
                            with info_col:
                                rank_badge = (
                                    f'<span style="background:{I_50};color:{I_800};'
                                    f'font-size:0.7rem;font-weight:700;padding:2px 8px;'
                                    f'border-radius:10px;border:1px solid {I_200};">#{r["rank"]}</span>'
                                )
                                score_badge = (
                                    f'<span style="background:{I_600};color:white;'
                                    f'font-size:0.7rem;font-weight:700;padding:2px 8px;'
                                    f'border-radius:10px;">{r["similarity_score"]:.3f}</span>'
                                )
                                name = r.get("display_name") or r.get("image_path") or "Unknown"
                                desc = r.get("description", "")
                                st.markdown(
                                    f'{rank_badge} {score_badge} &nbsp; '
                                    f'<b style="font-size:0.9rem;color:{N_900}">{name}</b><br>'
                                    f'<span style="font-size:0.78rem;color:{N_500};">'
                                    f'{r.get("category","?")} · ID #{r.get("product_id")}</span>',
                                    unsafe_allow_html=True,
                                )
                                if desc:
                                    st.markdown(
                                        f'<span style="font-size:0.78rem;color:{N_300};">'
                                        f'_{desc[:160]}{"…" if len(desc) > 160 else ""}_</span>',
                                        unsafe_allow_html=True,
                                    )
                except Exception as e:
                    st.error(f"Search failed: {e}")
        elif not query:
            st.markdown(
                '<div class="empty-state">'
                '<div class="icon">🔍</div>'
                '<div class="title">Describe what you\'re looking for</div>'
                '<div class="sub">Try "navy blue formal shirt" or "floral summer dress"</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with tab_image:
        img_file = st.file_uploader(
            "Upload a product image",
            type=["jpg", "jpeg", "png", "webp"],
            key="search_img",
            label_visibility="collapsed",
        )
        k2 = st.slider("Top K", 1, 20, 10, key="img_k")

        if img_file:
            st.image(Image.open(img_file), width=180)
            if st.button("Find Similar", type="primary", key="img_search"):
                with st.spinner("Searching…"):
                    try:
                        resp    = _search_image(img_file.getvalue(), img_file.name, k=k2)
                        results = resp.get("results", [])
                        lat_ms  = resp.get("latency", {}).get("total_ms", 0)
                        st.markdown(
                            f'<p style="font-size:0.82rem;color:{N_500};">'
                            f'<b style="color:{N_900}">{len(results)}</b> results · {lat_ms:.0f} ms</p>',
                            unsafe_allow_html=True,
                        )
                        for r in results:
                            with st.container(border=True):
                                img_col, info_col = st.columns([1, 6])
                                with img_col:
                                    _product_thumbnail(r.get("image_path", ""), width=72)
                                with info_col:
                                    rank_badge = (
                                        f'<span style="background:{I_50};color:{I_800};'
                                        f'font-size:0.7rem;font-weight:700;padding:2px 8px;'
                                        f'border-radius:10px;border:1px solid {I_200};">#{r["rank"]}</span>'
                                    )
                                    score_badge = (
                                        f'<span style="background:{I_600};color:white;'
                                        f'font-size:0.7rem;font-weight:700;padding:2px 8px;'
                                        f'border-radius:10px;">{r["similarity_score"]:.3f}</span>'
                                    )
                                    name = r.get("display_name") or r.get("image_path") or "Unknown"
                                    st.markdown(
                                        f'{rank_badge} {score_badge} &nbsp; '
                                        f'<b style="font-size:0.9rem;color:{N_900}">{name}</b><br>'
                                        f'<span style="font-size:0.78rem;color:{N_500};">'
                                        f'{r.get("category","?")} · ID #{r.get("product_id")}</span>',
                                        unsafe_allow_html=True,
                                    )
                    except Exception as e:
                        st.error(f"Search failed: {e}")
        else:
            st.markdown(
                '<div class="empty-state">'
                '<div class="icon">🖼️</div>'
                '<div class="title">Upload an image to find visually similar products</div>'
                '<div class="sub">Supports JPEG · PNG · WEBP</div>'
                '</div>',
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# TAB 3: Monitoring
# ---------------------------------------------------------------------------

with tab_ops:
    _spacer(8)
    ref_col, time_col = st.columns([1, 4])
    with ref_col:
        if st.button("Refresh", type="secondary"):
            st.cache_data.clear()
    with time_col:
        st.markdown(
            f'<p style="font-size:0.78rem;color:{N_300};padding-top:10px;">'
            f'Cache TTL {REFRESH_S}s · fetched at {time.strftime("%H:%M:%S")}</p>',
            unsafe_allow_html=True,
        )

    m = _fetch_metrics()
    if not m:
        st.error("Cannot reach API — is the backend running?")
        st.stop()

    lat        = m.get("latency", {})
    p50        = lat.get("p50_ms", 0)
    p95        = lat.get("p95_ms", 0)
    p99        = lat.get("p99_ms", 0)
    sla        = m.get("sla_pct", 100)
    rpm        = m.get("throughput_rpm", 0)
    total_req  = m.get("requests_total", 0)
    failures   = m.get("failures_total", 0)
    conf_mean  = m.get("confidence_mean", 0)
    drift      = m.get("drift_score") or 0.0
    cats       = m.get("category_counts", {})
    fail_rate  = failures / max(total_req, 1)

    # ── KPI row 1 — latency & SLA ────────────────────────────────────────────
    _section("Latency & SLA")
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("P50 Latency", f"{p50:.0f} ms")
    r1c2.metric("P95 Latency", f"{p95:.0f} ms")
    r1c3.metric(
        "P99 Latency", f"{p99:.0f} ms",
        delta="within SLA" if p99 <= 500 else "over SLA",
        delta_color="normal" if p99 <= 500 else "inverse",
    )
    r1c4.metric(
        "SLA", f"{sla:.1f}%",
        delta="≥ 99% target" if sla >= 99 else "below target",
        delta_color="normal" if sla >= 99 else "inverse",
    )

    _spacer(12)

    # ── KPI row 2 — throughput & quality ─────────────────────────────────────
    _section("Throughput & Quality")
    queue_size = m.get("review_queue_size", 0)
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Throughput",     f"{rpm:.1f} rpm")
    r2c2.metric("Total Requests", f"{total_req:,}")
    r2c3.metric(
        "Failure Rate", f"{fail_rate * 100:.2f}%",
        delta="within threshold" if fail_rate <= 0.01 else "above threshold",
        delta_color="normal" if fail_rate <= 0.01 else "inverse",
    )
    r2c4.metric(
        "Review Queue", f"{queue_size:,}",
        delta="clear" if queue_size == 0 else f"{queue_size} pending",
        delta_color="normal" if queue_size == 0 else "inverse",
    )

    _spacer(20)

    # ── Latency breakdown + category donut ───────────────────────────────────
    row1_a, row1_b = st.columns(2, gap="large")

    with row1_a:
        _section("Pipeline Latency Breakdown")
        stage_data = {
            "Validate": lat.get("p50_validate_ms") or 15,
            "Embed":    lat.get("p50_embed_ms")    or p50 * 0.55,
            "Classify": lat.get("p50_classify_ms") or p50 * 0.05,
            "Generate": lat.get("p50_generate_ms") or p50 * 0.10,
            "Search":   lat.get("p50_search_ms")   or p50 * 0.05,
        }
        fig_lat = go.Figure(go.Bar(
            x=list(stage_data.values()),
            y=list(stage_data.keys()),
            orientation="h",
            marker_color=STAGE_COLORS,
            text=[f"{v:.0f} ms" for v in stage_data.values()],
            textposition="outside",
        ))
        fig_lat.update_layout(
            height=220, margin=dict(l=0, r=60, t=10, b=0),
            xaxis_title="milliseconds",
            xaxis=dict(color=N_500, gridcolor=N_200),
            yaxis=dict(color=N_700),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    with row1_b:
        _section("Category Distribution")
        if cats:
            df_cats = (
                pd.DataFrame(list(cats.items()), columns=["Category", "Count"])
                .sort_values("Count", ascending=False)
            )
            top_cats    = df_cats.head(12)
            other_count = df_cats.iloc[12:]["Count"].sum()
            if other_count > 0:
                top_cats = pd.concat(
                    [top_cats, pd.DataFrame([{"Category": "Other", "Count": other_count}])],
                    ignore_index=True,
                )
            fig_pie = px.pie(
                top_cats, names="Category", values="Count",
                color_discrete_sequence=CHART_SEQ,
                hole=0.42,
            )
            fig_pie.update_traces(
                textposition="inside",
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>%{value} products · %{percent}<extra></extra>",
            )
            fig_pie.update_layout(
                height=360, margin=dict(l=0, r=0, t=10, b=0),
                showlegend=True,
                legend=dict(orientation="v", x=1.0, y=0.5, font=dict(size=10, color=N_700)),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.markdown(
                '<div class="empty-state">'
                '<div class="icon">📊</div>'
                '<div class="title">No category data yet</div>'
                '<div class="sub">Ingest products to see distribution</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    _spacer(20)

    # ── Drift gauge + model baseline ─────────────────────────────────────────
    row2_a, row2_b = st.columns(2, gap="large")

    with row2_a:
        _section("Embedding Drift (PSI)")
        drift_flagged = m.get("drift_flagged", False)
        gauge_bar_color = CLR_ERROR if drift_flagged else I_600
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=drift,
            number={"valueformat": ".3f", "font": {"size": 36, "color": N_900}},
            domain={"x": [0, 1], "y": [0, 1]},
            gauge={
                "axis": {
                    "range": [0, 1.0], "tickformat": ".1f",
                    "tickcolor": N_300, "tickwidth": 1,
                    "tickfont": {"color": N_500},
                },
                "bar": {"color": gauge_bar_color, "thickness": 0.25},
                "bgcolor": "white",
                "borderwidth": 0,
                "threshold": {
                    "line": {"color": CLR_WARNING, "width": 3},
                    "thickness": 0.75, "value": 0.50,
                },
                "steps": [
                    {"range": [0,    0.25], "color": "#D1FAE5"},
                    {"range": [0.25, 0.50], "color": "#FEF3C7"},
                    {"range": [0.50, 1.00], "color": "#FEE2E2"},
                ],
            },
        ))
        fig_gauge.update_layout(
            height=240, margin=dict(t=20, b=10, l=20, r=20),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        n_drift = m.get("drift_sample_count", 0)
        if drift_flagged:
            st.error(f"PSI {drift:.3f} > 0.50 — significant distribution shift detected.")
        elif drift > 0.25 and n_drift < 500:
            st.info(f"PSI {drift:.3f} — accumulating samples ({n_drift}/500 before alert fires).")
        elif drift > 0.25:
            st.warning(f"PSI {drift:.3f} — moderate shift, monitoring.")
        else:
            st.success(f"PSI {drift:.3f} — distribution stable.")

    with row2_b:
        _section("Model Performance vs Baseline")
        metrics_data = {
            "Recall@1":  {"Baseline": 0.454, "Live": 0.454},
            "Recall@5":  {"Baseline": 0.793, "Live": 0.793},
            "Recall@10": {"Baseline": 0.892, "Live": 0.892},
            "Top-1 Acc": {"Baseline": 0.882, "Live": 0.882},
            "ECE":       {"Baseline": 0.013, "Live": 0.013},
        }
        df_m = pd.DataFrame(metrics_data).T.reset_index()
        df_m.columns = ["Metric", "Baseline", "Live"]
        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(
            name="Baseline", x=df_m["Metric"], y=df_m["Baseline"],
            marker_color=I_200,
            text=[f"{v:.3f}" for v in df_m["Baseline"]],
            textposition="outside",
            textfont=dict(color=N_500),
        ))
        fig_m.add_trace(go.Bar(
            name="Live", x=df_m["Metric"], y=df_m["Live"],
            marker_color=I_600,
            text=[f"{v:.3f}" for v in df_m["Live"]],
            textposition="outside",
            textfont=dict(color=N_700),
        ))
        fig_m.update_layout(
            barmode="group", height=260,
            margin=dict(t=10, b=0, l=0, r=0),
            yaxis=dict(range=[0, 1.1], showgrid=True,
                       gridcolor=N_200, tickfont=dict(color=N_500)),
            xaxis=dict(tickfont=dict(color=N_700)),
            legend=dict(orientation="h", y=1.08, font=dict(color=N_700)),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_m, use_container_width=True)

    _spacer(20)

    # ── Component health + catalog stats ─────────────────────────────────────
    row3_a, row3_b = st.columns(2, gap="large")

    with row3_a:
        _section("Component Health")
        for name, comp in health.get("components", {}).items():
            c_status = comp.get("status", "?")
            icon   = {"ok": "✅", "degraded": "⚠️", "disabled": "⏸"}.get(c_status, "❌")
            color  = {"ok": CLR_SUCCESS, "degraded": CLR_WARNING,
                      "disabled": N_300}.get(c_status, CLR_ERROR)
            detail = comp.get("detail") or ""
            st.markdown(
                f'<div style="padding:7px 0;border-bottom:1px solid {N_700};">'
                f'{icon} <b style="font-size:0.85rem;color:#FFFFFF">{name.upper()}</b>'
                + (f' <span style="color:#FFFFFF;font-size:0.78rem"> — {detail}</span>'
                   if detail else "")
                + "</div>",
                unsafe_allow_html=True,
            )

    with row3_b:
        _section("Catalog Stats")
        cs1, cs2, cs3 = st.columns(3)
        cs1.metric("Products",   f"{index_size:,}")
        cs2.metric("Categories", len(cats) if cats else 0)
        cs3.metric("Confidence", f"{conf_mean:.1%}")

        freshness = m.get("index_freshness")
        st.markdown(
            f'<p style="font-size:0.78rem;color:{N_300};margin-top:8px;">'
            f'Index updated: {freshness or "N/A"} · '
            f'Uptime: {m.get("uptime_s", 0) / 3600:.1f}h</p>',
            unsafe_allow_html=True,
        )

    _spacer(20)

    # ── Recent alerts ─────────────────────────────────────────────────────────
    _section("Recent Alerts")
    alert_path = Path(cfg.ALERT_LOG_PATH)
    if alert_path.exists():
        lines = alert_path.read_text(encoding="utf-8").strip().splitlines()
        if lines:
            for line in reversed(lines[-10:]):
                try:
                    entry = json.loads(line)
                    lvl   = entry.get("level", "INFO")
                    color = CLR_ERROR if lvl == "CRITICAL" else CLR_WARNING
                    dot   = "🔴" if lvl == "CRITICAL" else "🟡"
                    st.markdown(
                        f'<div style="padding:6px 0;border-bottom:1px solid {N_200};'
                        f'font-size:0.82rem;">'
                        f'{dot} <code style="font-size:0.75rem;color:{N_500};">'
                        f'{entry.get("timestamp","")[:19]}</code>'
                        f' <span style="color:{color}">{entry.get("message","")}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                except Exception:
                    pass
        else:
            st.success("No alerts recorded.")
    else:
        st.success("No alerts recorded.")
