from __future__ import annotations

import streamlit as st
from core.config import CONFIG
from pipelines.orchestrator import run_analysis
from utils.transcriber import transcribe_audio

# --- PREMIUM UI CUSTOM CSS ---
CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 20% 20%, #0f172a 0%, #020617 100%);
    }

    /* Glassmorphism Cards */
    .med-card {
        background: rgba(30, 41, 59, 0.5);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        max-height: 500px;
        overflow-y: auto;
    }

    /* Custom Scrollbar */
    .med-card::-webkit-scrollbar {
        width: 6px;
    }
    .med-card::-webkit-scrollbar-thumb {
        background: rgba(56, 189, 248, 0.2);
        border-radius: 10px;
    }

    .thought-container {
        background: rgba(15, 23, 42, 0.8);
        border: 1px dashed rgba(56, 189, 248, 0.3);
        border-radius: 12px;
        padding: 20px;
        margin-top: 10px;
    }

    .med-header {
        color: #38bdf8;
        font-weight: 700;
        font-size: 1.5rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* Diagnosis Badges */
    .diag-item {
        background: rgba(56, 189, 248, 0.1);
        border-left: 4px solid #0ea5e9;
        padding: 12px 16px;
        margin-bottom: 8px;
        border-radius: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }

    .conf-badge {
        background: #0ea5e9;
        color: white;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Red Flag Alert */
    .red-flag-card {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.2);
        border-radius: 12px;
        padding: 16px;
        color: #fca5a5;
    }

    /* Custom Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #0ea5e9 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.4);
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
</style>
"""

def render_report(result):
    report = result.report
    st.markdown(f"### Analysis Route: `{result.route}`")
    
    # 1. Top Section: Clinical Summary & Diagnoses
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown('<div class="med-header">📄 Clinical Summary</div>', unsafe_allow_html=True)
        st.write(report.clinical_summary)
        st.markdown('</div>', unsafe_allow_html=True)
        
        if report.red_flags:
            st.markdown('<div class="red-flag-card">', unsafe_allow_html=True)
            st.markdown('**🚨 RED FLAGS DETECTED**')
            for item in report.red_flags:
                st.write(f"• {item}")
            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown('<div class="med-header">🔍 Top Diagnoses</div>', unsafe_allow_html=True)
        
        # Safe iteration
        diags = report.possible_diagnoses or []
        scores = report.confidence_scores or [0.0] * len(diags)
        
        for diag, score in zip(diags, scores):
            st.markdown(f"""
            <div class="diag-item">
                <span>{diag}</span>
                <span class="conf-badge">{score:.2f}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # 2. Bottom Section: Medications & Follow-up
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown('<div class="med-header">💊 Plan & Medications</div>', unsafe_allow_html=True)
        for item in (report.medication_suggestions or []):
            st.write(f"• {item}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col4:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown('<div class="med-header">📋 Follow-up Actions</div>', unsafe_allow_html=True)
        for item in (report.follow_up_questions or []):
            st.write(f"• {item}")
        st.markdown('</div>', unsafe_allow_html=True)

    # 3. Expanders for Trace & Evidence
    if report.thought_process:
        with st.expander("🧠 Clinical Reasoning Monologue (Thinking Step)", expanded=False):
            st.markdown('<div class="thought-container">', unsafe_allow_html=True)
            st.markdown(report.thought_process)
            st.markdown('</div>', unsafe_allow_html=True)

    if report.evidence_items:
        with st.expander("📚 Evidence Repository"):
            for ev in report.evidence_items:
                st.markdown(f"**Source:** {ev.source}")
                st.write(ev.snippet)
                if ev.url:
                    st.link_button("View Source", ev.url)
                st.divider()


def main():
    st.set_page_config(page_title="Medical AI Assistant", page_icon="🩺", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    
    with st.sidebar:
        st.title("🩺 Medical AI")
        st.divider()
        
        # System Health
        groq_ok = "✅" if CONFIG.groq_api_key else "❌"
        st.write(f"Groq API: {groq_ok}")
        google_ok = "✅" if CONFIG.google_api_key else "❌"
        st.write(f"Google API: {google_ok}")
        
        st.divider()
        if st.button("Reload Knowledge Graph", use_container_width=True):
            from utils.kg_utils import get_kg
            with st.spinner("Loading KG..."):
                get_kg(force_reload=True)
            st.success("KG Loaded!")

    st.title("👨‍⚕️ Medical Assistant AI")
    st.caption("Powered by Knowledge-Graph RAG & Autonomous Live-Search Agents")

    route = st.sidebar.radio(
        "Analysis Protocol",
        ["auto", "few_shot", "cot", "rag", "agentic_rag", "graph_rag"],
        index=0,
        help="Choose the reasoning architecture for the analysis."
    )

    tab_text, tab_audio = st.tabs(["📝 Consult Transcript", "🎤 Audio Consultation"])

    with tab_text:
        transcript = st.text_area("Patient Conversation", height=200, placeholder="Paste the doctor-patient dialogue here...")
        if st.button("Analyze Consultation", type="primary", use_container_width=True):
            if transcript.strip():
                with st.spinner("Analyzing Clinical Data..."):
                    st.session_state["result"] = run_analysis(transcript, route)
            else:
                st.warning("Please enter a transcript.")

    with tab_audio:
        lang = st.selectbox("Patient Language", ["Auto", "English", "Hindi", "Marathi", "Bengali"], index=1)
        lang_map = {"Auto": None, "English": "en", "Hindi": "hi", "Marathi": "mr", "Bengali": "bn"}
        audio_file = st.file_uploader("Upload Consultation Audio", type=["mp3", "wav", "m4a"])
        if st.button("Transcribe & Analyze Audio", type="primary", use_container_width=True):
            if audio_file:
                with st.spinner("Transcribing..."):
                    raw_text = transcribe_audio(audio_file, lang_map[lang])
                with st.spinner("Analyzing..."):
                    st.session_state["result"] = run_analysis(raw_text, route)
            else:
                st.warning("Please upload an audio file.")

    if "result" in st.session_state:
        st.divider()
        render_report(st.session_state["result"])


if __name__ == "__main__":
    main()
