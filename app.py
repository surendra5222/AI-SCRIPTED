"""
app.py
------
Main Streamlit web application for the:
AI-Powered Script Continuity and Narrative Consistency Analysis System Using RAG
"""

import html
import os
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

from src.analyzer import analyze_script_with_rag, run_offline_demo_check
from src.rag_engine import ScriptRAGIndex
from src.report_generator import (
    count_by_severity,
    generate_json_report,
    generate_markdown_report,
)
from src.script_parser import extract_text_from_file, split_script_into_scenes


# Load environment variables from .env (if present)
load_dotenv()

SAMPLE_SCRIPT_PATH = Path(__file__).parent / "sample_data" / "sample_script.txt"

st.set_page_config(
    page_title="Script Continuity RAG Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply a clean, modern blue-and-white theme across cards, buttons, and badges."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        .hero-card {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            color: #FFFFFF;
            padding: 2rem 2.2rem;
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.18);
            margin-bottom: 1.5rem;
        }
        .hero-card h1 {
            color: #FFFFFF;
            font-size: 1.9rem;
            margin: 0 0 0.5rem 0;
            font-weight: 700;
        }
        .hero-card p {
            color: #DBEAFE;
            font-size: 1.02rem;
            margin: 0;
            line-height: 1.55;
        }
        .info-card {
            background-color: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-top: 4px solid #2563EB;
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .info-card h4 {
            color: #1E3A8A;
            margin: 0 0 0.4rem 0;
            font-size: 1rem;
        }
        .info-card p {
            color: #475569;
            font-size: 0.9rem;
            margin: 0;
            line-height: 1.45;
        }
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            text-align: center;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.06);
        }
        .metric-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #1D4ED8;
            line-height: 1.2;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #475569;
            margin-top: 0.25rem;
            font-weight: 600;
        }
        .issue-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #2563EB;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
        }
        .issue-card.sev-high { border-left-color: #DC2626; }
        .issue-card.sev-medium { border-left-color: #D97706; }
        .issue-card.sev-low { border-left-color: #2563EB; }

        .issue-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.7rem;
        }
        .issue-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .badge {
            display: inline-block;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .badge-high { background-color: #FEE2E2; color: #B91C1C; }
        .badge-medium { background-color: #FEF3C7; color: #B45309; }
        .badge-low { background-color: #DBEAFE; color: #1D4ED8; }
        .badge-cat {
            background-color: #EFF6FF;
            color: #1E40AF;
            border: 1px solid #BFDBFE;
        }
        .issue-meta {
            font-size: 0.88rem;
            color: #334155;
            margin-bottom: 0.55rem;
        }
        .issue-body {
            font-size: 0.94rem;
            color: #1E293B;
            line-height: 1.55;
            margin-bottom: 0.55rem;
        }
        .issue-fix {
            background-color: #EFF6FF;
            border-radius: 8px;
            padding: 0.7rem 0.9rem;
            font-size: 0.92rem;
            color: #1E3A8A;
        }
        div.stButton > button[kind="primary"] {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 8px;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1E40AF;
            border-color: #1E40AF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_section() -> None:
    """Display the main project title and introduction banner."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>🎬 AI-Powered Script Continuity &amp; Narrative Consistency Analyzer</h1>
            <p>
                Upload a movie or short-film script (PDF, DOCX, or TXT). Our lightweight RAG pipeline splits your
                screenplay into scenes, converts them into <strong>TF-IDF embeddings (scikit-learn)</strong> indexed with
                <strong>FAISS / Cosine Similarity</strong>, and uses <strong>Google Gemini</strong> to spot character,
                timeline, location, storyline, and scene continuity errors.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. Upload &amp; Scene Splitting</h4>
                <p>Extracts text from PDF, DOCX, or TXT files and segments the screenplay by scene headings.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>2. TF-IDF &amp; FAISS Retrieval</h4>
                <p>Converts every scene into TF-IDF vectors and retrieves related moments via FAISS or cosine similarity.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="info-card">
                <h4>3. Gemini AI Dashboard</h4>
                <p>Highlights errors by High/Medium/Low severity with scene references, explanations, and fixes.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar() -> dict:
    """Render secure API configuration and RAG controls in the sidebar."""
    st.sidebar.title("⚙️ Configuration")

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key == "your_gemini_api_key_here":
        env_key = ""

    st.sidebar.subheader("🔑 Gemini API Key")
    user_key = st.sidebar.text_input(
        "Enter Gemini API Key (optional if set in .env)",
        value="",
        type="password",
        help="Your key is kept only in memory for this session and never saved to disk.",
    )
    active_key = user_key.strip() or env_key

    if active_key:
        st.sidebar.success("Gemini API key configured.")
    else:
        st.sidebar.warning(
            "No Gemini API key detected. Add GEMINI_API_KEY to your .env file "
            "or paste it above. You can still test Offline Demo Mode."
        )

    model_name = st.sidebar.selectbox(
        "Gemini Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        index=0,
        help="gemini-2.5-flash is fast and great for beginner projects.",
    )

    top_k = st.sidebar.slider(
        "Scenes retrieved per query (Top-K)",
        min_value=2,
        max_value=8,
        value=4,
        help="Controls how many matching script chunks FAISS passes to Gemini.",
    )

    custom_focus = st.sidebar.text_input(
        "Optional Focus Area",
        placeholder="e.g., Check Maya's props and watch times",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Tech Stack: Python • Streamlit • scikit-learn TF-IDF • FAISS / Cosine • Gemini API"
    )

    return {
        "api_key": active_key,
        "model_name": model_name,
        "top_k": top_k,
        "custom_focus": custom_focus,
    }


def render_metric_card(value: str, label: str) -> None:
    """Render a clean blue-and-white KPI card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{html.escape(value)}</div>
            <div class="metric-label">{html.escape(label)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_issue_card(issue: dict) -> None:
    """Render a single continuity error card safely."""
    severity = issue.get("severity", "Medium")
    sev_lower = severity.lower() if severity in ("High", "Medium", "Low") else "medium"

    title = html.escape(issue.get("title", "Continuity Issue"))
    category = html.escape(issue.get("category", "General"))
    refs = ", ".join(issue.get("scene_references", [])) or "General"
    refs_escaped = html.escape(refs)
    explanation = html.escape(issue.get("explanation", ""))
    suggestion = html.escape(issue.get("suggestion", ""))

    st.markdown(
        f"""
        <div class="issue-card sev-{sev_lower}">
            <div class="issue-header">
                <div class="issue-title">{title}</div>
                <div>
                    <span class="badge badge-cat">{category}</span>
                    <span class="badge badge-{sev_lower}">{html.escape(severity)} Severity</span>
                </div>
            </div>
            <div class="issue-meta"><strong>Scene References:</strong> {refs_escaped}</div>
            <div class="issue-body"><strong>Why It Was Detected:</strong> {explanation}</div>
            <div class="issue-fix"><strong>Suggested Correction:</strong> {suggestion}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_results_dashboard(
    script_name: str,
    chunks: list,
    result: dict,
) -> None:
    """Display summary metrics, filters, error cards, RAG context, and downloads."""
    issues = result.get("issues", [])
    counts = count_by_severity(issues)

    st.markdown("---")
    st.subheader("📊 Continuity Analysis Dashboard")
    st.info(
        f"**Mode:** {result.get('mode', 'Gemini RAG Analysis')}  |  "
        f"**Summary:** {result.get('summary', '')}"
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_metric_card(str(len(issues)), "Total Errors")
    with m2:
        render_metric_card(str(counts["High"]), "High Severity")
    with m3:
        render_metric_card(str(counts["Medium"]), "Medium Severity")
    with m4:
        render_metric_card(str(counts["Low"]), "Low Severity")
    with m5:
        render_metric_card(str(len(chunks)), "Scenes / Chunks")

    st.markdown("")

    # Interactive filters for the dashboard
    f1, f2 = st.columns(2)
    with f1:
        selected_severities = st.multiselect(
            "Filter by Severity",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
    with f2:
        all_categories = sorted(
            {issue.get("category", "Other") for issue in issues}
        )
        selected_categories = st.multiselect(
            "Filter by Error Category",
            options=all_categories,
            default=all_categories,
        )

    filtered_issues = [
        issue
        for issue in issues
        if issue.get("severity", "Medium") in selected_severities
        and issue.get("category", "Other") in selected_categories
    ]

    if not issues:
        st.success("Great news! No continuity issues were detected in this script.")
    elif not filtered_issues:
        st.warning("No issues match your current filter selection.")
    else:
        for issue in filtered_issues:
            render_issue_card(issue)

    # Show RAG transparency so the user can inspect vector retrieval
    with st.expander("🔍 Inspect RAG Pipeline (Retrieved Script Sections)"):
        retrieved = result.get("retrieved_chunks", [])
        backend = result.get("rag_backend", "TF-IDF (scikit-learn)")
        st.write(
            f"Backend: **{backend}** — indexed **{len(chunks)}** script chunk(s) and retrieved "
            f"**{len(retrieved)}** relevant section(s) for analysis."
        )
        for chunk in retrieved:
            score_text = (
                f" | Similarity Score: {chunk['similarity_score']}"
                if "similarity_score" in chunk
                else ""
            )
            st.markdown(
                f"**Scene {chunk['scene_number']}: {chunk['scene_heading']}**{score_text}"
            )
            st.code(chunk["text"], language="text")

    # Report downloads
    st.subheader("📥 Download Analysis Report")
    md_report = generate_markdown_report(script_name, len(chunks), result)
    json_report = generate_json_report(script_name, len(chunks), result)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download Markdown Report (.md)",
            data=md_report,
            file_name="continuity_analysis_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download JSON Report (.json)",
            data=json_report,
            file_name="continuity_analysis_report.json",
            mime="application/json",
            use_container_width=True,
        )


def main() -> None:
    inject_custom_css()
    render_hero_section()
    config = render_sidebar()

    st.markdown("### 📄 Upload Your Script")
    up_col, sample_col = st.columns([3, 1])

    with up_col:
        uploaded_file = st.file_uploader(
            "Choose a script file (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt"],
        )

    with sample_col:
        st.markdown("<br>", unsafe_allow_html=True)
        use_sample = st.button("Load Sample Script", use_container_width=True)

    if use_sample and SAMPLE_SCRIPT_PATH.exists():
        st.session_state["script_name"] = "sample_script.txt"
        st.session_state["script_text"] = SAMPLE_SCRIPT_PATH.read_text(encoding="utf-8")
        st.session_state.pop("analysis_result", None)

    if uploaded_file is not None:
        try:
            extracted = extract_text_from_file(
                uploaded_file.getvalue(), uploaded_file.name
            )
            if st.session_state.get("script_name") != uploaded_file.name or (
                st.session_state.get("script_text") != extracted
            ):
                st.session_state["script_name"] = uploaded_file.name
                st.session_state["script_text"] = extracted
                st.session_state.pop("analysis_result", None)
        except ValueError as err:
            st.error(str(err))
            return

    script_text = st.session_state.get("script_text")
    script_name = st.session_state.get("script_name", "uploaded_script.txt")

    if script_text:
        chunks = split_script_into_scenes(script_text)
        st.success(
            f"Loaded **{script_name}** — extracted **{len(script_text.split())} words** "
            f"across **{len(chunks)} scene/text chunks**."
        )

        with st.expander("👀 Preview Extracted Script & Scene Chunks"):
            st.text_area(
                "Extracted Text",
                value=script_text,
                height=220,
                disabled=True,
            )

        btn_col1, btn_col2 = st.columns([2, 1])
        with btn_col1:
            run_ai = st.button(
                "🚀 Analyze Script with Gemini RAG",
                type="primary",
                use_container_width=True,
            )
        with btn_col2:
            run_demo = st.button(
                "🧪 Run Offline Demo Check",
                use_container_width=True,
                help="Tests FAISS indexing + basic heuristic checks without an API key.",
            )

        if run_ai:
            if not config["api_key"]:
                st.error(
                    "Please enter your Gemini API key in the sidebar or add it to your .env file, "
                    "or click 'Run Offline Demo Check' to preview the dashboard."
                )
            else:
                try:
                    with st.spinner("Creating TF-IDF embeddings, indexing scenes, and running Gemini analysis..."):
                        rag_index = ScriptRAGIndex()
                        rag_index.build_index(chunks)
                        result = analyze_script_with_rag(
                            rag_index=rag_index,
                            api_key=config["api_key"],
                            model_name=config["model_name"],
                            top_k_per_query=config["top_k"],
                            custom_focus=config["custom_focus"],
                        )
                        result["rag_backend"] = rag_index.backend_name
                    st.session_state["analysis_result"] = result
                    st.session_state["analysis_chunks"] = chunks
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

        if run_demo:
            try:
                with st.spinner("Building TF-IDF index and running offline demo check..."):
                    rag_index = ScriptRAGIndex()
                    rag_index.build_index(chunks)
                    result = run_offline_demo_check(rag_index)
                    result["rag_backend"] = rag_index.backend_name
                st.session_state["analysis_result"] = result
                st.session_state["analysis_chunks"] = chunks
            except Exception as exc:
                st.error(f"Demo check failed: {exc}")

    if "analysis_result" in st.session_state:
        render_results_dashboard(
            script_name=script_name,
            chunks=st.session_state.get("analysis_chunks", []),
            result=st.session_state["analysis_result"],
        )


if __name__ == "__main__":
    main()
