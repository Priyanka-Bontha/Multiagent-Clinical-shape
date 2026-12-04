"""app.py — redesigned Streamlit UI for Multimodal Clinical AI
Provides a clean, modern single-image / single-query interface
and improved visualization tabs (Results, Explainability, Retrieval, Report).

Run with:
    streamlit run app.py
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

APP_DIR = Path(__file__).parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from src.pipeline.orchestrator import MultimodalClinicalOrchestrator
from src.retrieval.faiss_retrieval import MultimodalFAISSRetriever


st.set_page_config(page_title="Clinical AI Dashboard", page_icon="🏥", layout="wide")


BASE_CSS = """
<style>
:root{
    --bg:#02050c;
    --panel:#07111f;
    --panel-2:#0b1628;
    --text:#f8fbff;
    --muted:#c8d6ea;
    --accent:#8b5cf6;
    --accent-2:#06b6d4;
    --accent-3:#22c55e;
    --accent-4:#ff5f7a;
}
html, body {
    background: #000000;
    color: var(--text);
}
body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stSidebar"], [data-testid="stSidebarContent"], [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], section[data-testid="stSidebar"] {
    background: #000000 !important;
    color: var(--text) !important;
}
[data-testid="stAppViewContainer"] { background: #000000 !important; }
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
    background: #000000 !important;
    border-right: 1px solid rgba(255,255,255,0.12);
    box-shadow: inset -1px 0 0 rgba(255,255,255,0.04);
}
.block-container {
    padding: 1rem 1.2rem 2rem;
    max-width: 1550px;
    background: transparent;
}
.topbar {
    display:flex; justify-content:space-between; align-items:center;
    padding: 26px 30px; border-radius: 30px;
    background: linear-gradient(135deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
    border: 1px solid rgba(255,255,255,0.12);
    box-shadow: 0 16px 42px rgba(0, 0, 0, 0.45);
    margin-bottom: 16px;
}
.brand{display:flex;align-items:center;gap:14px}
.brand .logo{
    width: 66px; height: 66px; border-radius: 20px;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    display:flex; align-items:center; justify-content:center;
    font-weight: 900; color:white; font-size: 1.12rem;
    box-shadow: 0 16px 36px rgba(6,182,212,0.25);
}
.brand .title{font-size:1.65rem;font-weight:900;letter-spacing:-0.02em;color:#ffffff}
.header-sub{font-size:0.97rem;color:#dbe9f8;margin-top:4px}
.hero{
    background: linear-gradient(135deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 32px; padding: 30px 32px;
    box-shadow: 0 16px 42px rgba(0, 0, 0, 0.45);
    margin-bottom: 16px; overflow:hidden; position:relative;
}
.hero:before{
    content:""; position:absolute; inset:auto -10px -18px auto; width:280px; height:280px;
    border-radius:50%; background: radial-gradient(circle, rgba(6,182,212,0.22), transparent 62%);
    filter: blur(8px);
}
.hero-title{font-size:2.35rem;font-weight:900;letter-spacing:-0.04em;line-height:1.05;margin-bottom:8px;color:#ffffff;text-shadow:0 0 22px rgba(6,182,212,0.35), 0 0 40px rgba(139,92,246,0.25)}
.hero-desc{font-size:1.02rem;color:#ecf4ff;max-width:980px;line-height:1.7}
.hero-pills{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
.pill{
    padding:0.62rem 1rem;border-radius:999px;
    background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.12);
    font-size:0.86rem;font-weight:800;color:#ffffff;
}
.pill.orange{background:linear-gradient(90deg, rgba(255,95,122,0.16), rgba(255,95,122,0.06));border-color:rgba(255,95,122,0.22)}
.pill.cyan{background:linear-gradient(90deg, rgba(6,182,212,0.16), rgba(6,182,212,0.06));border-color:rgba(6,182,212,0.24)}
.pill.green{background:linear-gradient(90deg, rgba(34,197,94,0.16), rgba(34,197,94,0.06));border-color:rgba(34,197,94,0.24)}
.glass-card, .card, .report-box, .visual-panel {
    background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 24px; padding: 22px; box-shadow: 0 12px 30px rgba(0,0,0,0.35);
    backdrop-filter: blur(10px);
}
.metric-card{background:linear-gradient(135deg, rgba(255,255,255,0.11), rgba(255,255,255,0.04));border-radius:22px;padding:16px 18px;border:1px solid rgba(255,255,255,0.12);position:relative;overflow:hidden;min-height:112px}
.metric-card:before{content:"";position:absolute;inset:-3px auto auto -3px;width:90px;height:90px;border-radius:50%;background:radial-gradient(circle, rgba(139,92,246,0.28), transparent 70%)}
.metric-value{font-size:1.95rem;font-weight:900;color:#bff4ff;margin-top:6px}
.metric-label{font-size:0.78rem;color:#d7e7f6;text-transform:uppercase;letter-spacing:0.08em}
.status-chip{display:inline-flex;align-items:center;gap:6px;padding:0.46rem 0.84rem;border-radius:999px;background:rgba(255,255,255,0.09);border:1px solid rgba(255,255,255,0.11);font-size:0.8rem;font-weight:700;color:#ffffff;margin-right:8px;margin-bottom:8px}
.section-title{font-size:0.84rem;font-weight:800;color:#ffffff;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px}
.report-box{line-height:1.8;color:#f2f8ff;min-height:220px}
.visual-panel{padding:18px}
img{max-width:100%;height:auto;border-radius:18px}
.stButton>button{
    border-radius:16px;padding:0.95rem 1.25rem;font-weight:900;
    background:linear-gradient(90deg,var(--accent),var(--accent-2)); color:#ffffff; border:none;
    box-shadow:0 18px 42px rgba(6,182,212,0.20); transform:translateZ(0);
}
.stButton>button:hover{box-shadow:0 24px 68px rgba(139,92,246,0.24);transform:translateY(-2px)}
.stDownloadButton>button{border-radius:16px;padding:0.75rem 1rem;font-weight:700}
div[data-testid="stTabs"] button{font-size:1rem;padding:0.75rem 1rem}
section[data-testid="stSidebar"] .stMarkdown h2{font-size:1.24rem;line-height:1.2;margin-bottom:0.25rem;white-space:normal}
section[data-testid="stSidebar"] .stMarkdown p{font-size:0.95rem;line-height:1.4;color:#f5f8ff !important}
section[data-testid="stSidebar"] [data-testid="stFileUploader"]{background:#000000 !important;border:1px solid rgba(255,255,255,0.16) !important;border-radius:14px;padding:8px}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{background:#000000 !important;border:1px dashed rgba(255,255,255,0.22) !important;color:#ffffff !important;min-height:92px}
section[data-testid="stSidebar"] [data-testid="stFileUploader"] button, section[data-testid="stSidebar"] [data-testid="stFileUploader"] [data-testid="baseButtonPrimary"]{background:#000000 !important;color:#ffffff !important;border:1px solid rgba(255,255,255,0.16) !important}
div[data-testid="stFileUploader"], div[data-testid="stFileUploaderDropzone"]{background:#000000 !important;border:1px solid rgba(255,255,255,0.16) !important;border-radius:14px;color:#ffffff !important}
div[data-testid="stFileUploader"] button, div[data-testid="stFileUploader"] [data-testid="baseButtonPrimary"]{background:#000000 !important;color:#ffffff !important;border:1px solid rgba(255,255,255,0.16) !important}
.stTextInput input,.stTextArea textarea,.stSelectbox div[data-baseweb="select"] > div,.stSlider [role="slider"]{border-radius:14px;border:1px solid rgba(255,255,255,0.16);background:#000000;color:#ffffff}
.stTextInput input::placeholder,.stTextArea textarea::placeholder{color:#8ea1b8}
.stAlert, .stWarning, .stSuccess, .stInfo, .stException { background: #000000 !important; border-color: rgba(255,255,255,0.12) !important; }
.stTextInput input:focus,.stTextArea textarea:focus{border-color:#22d3ee;box-shadow:0 0 0 2px rgba(6,182,212,0.22)}
label, .stMarkdown, .stMarkdown p, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stTextInput label, .stTextArea label, .stSelectbox label, .stSlider label{color:#ffffff !important}
[data-testid="stMetricValue"], [data-testid="stMetricLabel"]{color:#ffffff !important}
</style>
"""

st.markdown(BASE_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return MultimodalClinicalOrchestrator(config, device=device)


# Helper visuals
def _plot_shap(tokens: List[dict]):
    labels = [t.get("token", "?") for t in tokens[:15]]
    values = [t.get("shap_score", 0.0) for t in tokens[:15]]
    colors = ["#22c55e" if v >= 0 else "#ff5f7a" for v in values]
    fig = go.Figure(go.Bar(x=values[::-1], y=labels[::-1], orientation="h", marker_color=colors[::-1]))
    fig.update_layout(
        margin=dict(l=10, r=10, t=8, b=30),
        height=360,
        paper_bgcolor="#07111f",
        plot_bgcolor="#07111f",
        font=dict(color="#f8fbff"),
        xaxis=dict(color="#f8fbff", gridcolor="rgba(255,255,255,0.1)"),
        yaxis=dict(color="#f8fbff", gridcolor="rgba(255,255,255,0.08)"),
    )
    return fig


def _plot_donut(img_pct, text_pct, dominant):
    fig = go.Figure(go.Pie(values=[img_pct, text_pct], labels=["Image", "Text"], hole=0.62, marker_colors=["#22c55e", "#38bdf8"]))
    fig.update_layout(
        margin=dict(l=0, r=0, t=6, b=6),
        height=260,
        showlegend=False,
        paper_bgcolor="#07111f",
        plot_bgcolor="#07111f",
        font=dict(color="#f8fbff"),
    )
    return fig


def _plot_rag(retrieved: List[dict]):
    if not retrieved:
        return None
    names = [r.get("image_id", "?")[:20] for r in retrieved]
    sims = [r.get("similarity", 0.0) for r in retrieved]
    fig = go.Figure(go.Bar(x=names, y=sims, marker_color="#06b6d4"))
    fig.update_layout(
        margin=dict(l=10, r=10, t=6, b=40),
        height=300,
        paper_bgcolor="#07111f",
        plot_bgcolor="#07111f",
        font=dict(color="#f8fbff"),
        xaxis=dict(color="#f8fbff", gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(color="#f8fbff", gridcolor="rgba(255,255,255,0.08)"),
    )
    return fig


def _make_overlay(img: Image.Image, cam_map: np.ndarray):
    try:
        import matplotlib

        img_arr = np.array(img.resize((224, 224))).astype(np.float32)
        cam = np.zeros((224, 224)) if cam_map is None else cam_map
        heat = (matplotlib.colormaps.get_cmap("jet")(cam)[:, :, :3] * 255).astype(np.float32)
        overlay = np.clip(0.55 * img_arr + 0.45 * heat, 0, 255).astype(np.uint8)
        return Image.fromarray(overlay)
    except Exception:
        return img


# Sidebar controls
with st.sidebar:
    st.markdown("## 🏥 Clinical AI")
    st.markdown("Single image + single query mode")
    st.markdown("<div style='padding:10px 0 6px 0; color:#ffffff; font-weight:700;'>Upload medical scan</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload medical image", type=["png", "jpg", "jpeg"])
    clinical_text = st.text_area(
        "Clinical query / notes",
        value=(
            "45 year-old man with a past history of malignant testicular neoplasm and Hashimoto's thyroiditis, "
            "presents with worsening eye swelling, dryness, lid retraction and intermittent blurry vision."
        ),
        height=145,
        placeholder="Enter one clinical question or note...",
        )
    faiss_k = st.slider("Retrieved cases (K)", 1, 10, 5)
    run = st.button("Run Analysis", width="stretch")


st.markdown("""
<div style='display:block; width:100%; padding:10px 12px 12px 2px; margin:0 0 10px 0; border-radius:16px; background:linear-gradient(90deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02)); border:1px solid rgba(255,255,255,0.10);'>
  <div style='font-size:2.1rem;font-weight:800;color:#ffffff;line-height:1.2;'>Clinical AI Dashboard</div>
  <div style='font-size:1rem;color:#dceaf8;margin-top:6px;line-height:1.5;'>Streamlined medical AI workspace for predictions, explainability, retrieval, and reporting.</div>
</div>
""", unsafe_allow_html=True)

st.markdown(
        """
<div class="topbar">
    <div class="brand">
        <div class="logo">AI</div>
        <div>
            <div class="title">Clinical AI Studio</div>
            <div class="header-sub">A polished multimodal dashboard for image analysis, explainability, retrieval, and report generation</div>
        </div>
    </div>
    <div style="text-align:right;min-width:190px;">
        <div class="status-chip">● Live pipeline</div>
        <div class="status-chip">● XAI ready</div>
        <div style="font-size:0.8rem;color:#9eb0c7;margin-top:6px;">Elegant UI · Fast insights · Clear results</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
)

st.markdown(
        """
<div class="hero">
    <div class="hero-title">A sharper, brighter clinical AI experience</div>
    <div class="hero-desc">This interface now feels more premium and presentation-ready with layered gradients, softer shadows, clearer hierarchy, and richer visual structure for live demos and stakeholder reviews.</div>
    <div class="hero-pills">
        <div class="pill cyan">Multimodal insights</div>
        <div class="pill green">Explainability engine</div>
        <div class="pill orange">Case retrieval</div>
        <div class="pill">Clinical reporting</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
)


if run:
    if uploaded is None:
        st.error("Please upload one medical scan before running.")
        st.stop()
    if not clinical_text or not clinical_text.strip():
        st.error("Please provide a clinical query or notes.")
        st.stop()

    # persist uploaded file to disk for orchestrator
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    try:
        img = Image.open(tmp_path).convert("RGB")
    except Exception:
        st.error("Uploaded file could not be read as an image.")
        st.stop()

    with st.spinner("Loading pipeline..."):
        orchestrator = load_pipeline()

    progress = st.progress(0)
    try:
        progress.progress(10)
        results = orchestrator.process_case(tmp_path, clinical_text)
        progress.progress(80)
    except Exception as e:
        st.error(f"Pipeline failed: {e}")
        raise
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        progress.progress(100)

    # Extract results safely
    pred_label = results.get("pred_label", "Unknown")
    confidence = float(results.get("confidence", 0.0))
    cam_map = results.get("gradcam_map", None)
    shap_tokens = results.get("top_shap_tokens", [])
    dominant = results.get("dominant_modality", "image")
    img_pct = float(results.get("image_contribution_pct", 50.0))
    text_pct = float(results.get("text_contribution_pct", 50.0))
    retrieved = results.get("retrieved_cases", [])
    final_report = results.get("final_report", "")

    # Top row: prediction card + quick metrics
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(f"<div class='section-title'>Prediction outcome</div>")
        st.markdown(f"<div style='font-size:2rem;font-weight:900;color:#f8fbff;margin-bottom:8px'>{pred_label}</div>")
        st.markdown(f"<div style='font-size:1rem;color:#b7ccef'>Confidence: <strong style='color:#bff4ff'>{confidence:.1%}</strong></div>")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Modality balance</div>")
        st.plotly_chart(_plot_donut(img_pct, text_pct, dominant), width="stretch", key="prediction_donut_top")
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Retrieval summary</div>")
        st.markdown(f"<div class='metric-value'>{len(retrieved)}</div>")
        st.markdown(f"<div style='color:#9eb0c7'>Top {faiss_k} similar cases</div>")
        st.markdown("</div>", unsafe_allow_html=True)

    tabs = st.tabs(["Scan & Grad-CAM", "Explainability", "Retrieval (RAG)", "Clinical Report"])

    with tabs[0]:
        lcol, rcol = st.columns([1, 1], gap="large")
        # interactive image + overlay using Plotly for zoom/pan and adjustable opacity
        cam_opacity = st.slider("Grad-CAM opacity", 0.0, 1.0, 0.55)
        img_arr = np.array(img.convert("RGB"))
        # normalize cam_map to 0..1 if present
        cam_norm = None
        if cam_map is not None:
            try:
                cm = np.array(cam_map, dtype=np.float32)
                cm -= cm.min()
                if cm.max() > 0:
                    cm = cm / (cm.max())
                cam_norm = cm
            except Exception:
                cam_norm = None

        # Plotly figure with image and optional heatmap overlay
        fig = go.Figure()
        fig.add_trace(go.Image(z=img_arr))
        if cam_norm is not None:
            fig.add_trace(
                go.Heatmap(z=cam_norm, colorscale="Jet", opacity=cam_opacity, showscale=False, zmin=0, zmax=1)
            )
        fig.update_xaxes(showticklabels=False).update_yaxes(showticklabels=False)
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=520)
        with lcol:
            st.subheader("Original Scan (interactive)")
            st.plotly_chart(fig, width="stretch", key="scan_interactive_plot")
        with rcol:
            st.subheader("Grad-CAM Overlay Preview")
            # Provide overlay image fallback
            overlay = _make_overlay(img, cam_map)
            st.image(overlay, width="stretch")

    with tabs[1]:
        st.subheader("SHAP (Text) Importance")
        if shap_tokens:
            try:
                # tokens might be list of dicts with 'token' and 'shap_score'
                df_shap = pd.DataFrame([{"token": t.get("token", "?"), "score": t.get("shap_score", 0.0)} for t in shap_tokens])
                c1s, c2s = st.columns([2, 1])
                with c1s:
                    st.plotly_chart(_plot_shap(shap_tokens), width="stretch", key="shap_importance_plot")
                    st.markdown("**Token details**")
                    st.dataframe(df_shap, width="stretch")
                with c2s:
                    sel = st.selectbox("Select token", options=list(df_shap["token"][:30]))
                    sel_row = df_shap[df_shap["token"] == sel].head(1)
                    if not sel_row.empty:
                        st.write(f"Token: **{sel}**")
                        st.write(f"SHAP score: {float(sel_row['score'].iloc[0]):.4f}")
            except Exception:
                st.write("Failed to render SHAP chart or table.")
        else:
            st.info("SHAP values are not available for this case.")

        st.subheader("Modality Contribution")
        st.plotly_chart(_plot_donut(img_pct, text_pct, dominant), width="stretch", key="modality_donut_plot")

    with tabs[2]:
        st.subheader("Retrieved Similar Cases")
        if retrieved:
            df_rows = []
            for r in retrieved:
                df_rows.append({
                    "Case": r.get("image_id", "?"),
                    "Similarity": f"{r.get('similarity', 0):.2%}",
                    "Label": r.get("label_name", "?")
                })
            st.table(pd.DataFrame(df_rows))
            fig = _plot_rag(retrieved)
            if fig:
                st.plotly_chart(fig, width="stretch", key="rag_similarity_plot")
        else:
            st.info("No retrieved cases (FAISS index missing or empty).")

    with tabs[3]:
        st.subheader("Agent-Synthesized Report")
        if final_report:
            st.markdown(f"<div class='card'>{final_report}</div>", unsafe_allow_html=True)
            # download options
            st.markdown("---")
            txt = final_report if isinstance(final_report, str) else str(final_report)
            st.download_button("Download report (TXT)", txt, file_name="clinical_report.txt", mime="text/plain")
            st.download_button("Download report (MD)", txt, file_name="clinical_report.md", mime="text/markdown")
            try:
                # if reportlab is available, generate simple PDF
                from io import BytesIO
                from reportlab.lib.pagesizes import letter
                from reportlab.pdfgen import canvas

                buffer = BytesIO()
                c = canvas.Canvas(buffer, pagesize=letter)
                text_obj = c.beginText(40, 730)
                for line in txt.splitlines():
                    text_obj.textLine(line)
                c.drawText(text_obj)
                c.showPage()
                c.save()
                buffer.seek(0)
                st.download_button("Download report (PDF)", buffer, file_name="clinical_report.pdf", mime="application/pdf")
            except Exception:
                st.info("PDF export not available (install reportlab to enable).")
        else:
            st.info("No clinical report produced for this run.")

    st.caption("Redesigned UI — let me know any color/layout preferences or extra charts to add.")

