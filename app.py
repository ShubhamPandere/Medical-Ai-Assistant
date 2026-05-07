from __future__ import annotations

import streamlit as st
import os
from core.config import CONFIG
from pipelines.orchestrator import run_analysis
from utils.transcriber import transcribe_audio, translate_audio

# --- PREMIUM UI CUSTOM CSS ---
CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Professional Slate Theme */
    .stApp {
        background-color: #0f172a;
        color: #f1f5f9;
    }

    /* Card Differentiation */
    .med-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        height: 100%;
    }

    /* Section Headers */
    .med-header {
        color: #38bdf8;
        font-weight: 700;
        font-size: 0.9rem;
        margin-bottom: 1.2rem;
        display: flex;
        align-items: center;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        gap: 10px;
        border-bottom: 1px solid #334155;
        padding-bottom: 8px;
    }

    /* Diagnosis Items */
    .diag-item {
        background-color: #0f172a;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        border: 1px solid #334155;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }

    .conf-badge {
        background-color: #0ea5e9;
        color: white;
        padding: 2px 12px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
    }

    /* Red Flags */
    .red-flag-card {
        background-color: rgba(239, 68, 68, 0.1);
        border: 1px solid #ef4444;
        border-radius: 8px;
        padding: 18px;
        color: #fca5a5;
        margin-top: 12px;
    }

    /* Input & UI Elements */
    .stTextArea textarea {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        color: #f1f5f9 !important;
        padding: 12px !important;
    }
    
    .stTextArea textarea:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 1px #38bdf8 !important;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(180deg, #38bdf8 0%, #0284c7 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05) !important;
    }

    .stButton>button:hover {
        opacity: 0.9;
        transform: translateY(-1px);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #020617;
        border-right: 1px solid #1e293b;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 8px 16px !important;
    }
</style>
"""

def render_report(result):
    report = result.report
    
    st.markdown(f"#### 🧪 Analysis Protocol: `{result.route.upper()}`")
    
    # Grid Layout for Core Content
    row1_col1, row1_col2 = st.columns([1, 1])
    
    with row1_col1:
        st.markdown(f"""
        <div class="med-card">
            <div class="med-header">📄 Clinical Summary</div>
            <div style="color: #cbd5e1; line-height: 1.6;">{report.clinical_summary}</div>
        </div>
        """, unsafe_allow_html=True)
        
        if report.red_flags:
            st.markdown('<div class="red-flag-card">', unsafe_allow_html=True)
            st.markdown('**🚨 URGENT: RED FLAGS DETECTED**')
            for item in report.red_flags:
                st.write(f"• {item}")
            st.markdown('</div>', unsafe_allow_html=True)

    with row1_col2:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown('<div class="med-header">🔍 Differential Diagnoses</div>', unsafe_allow_html=True)
        
        diags = report.possible_diagnoses or []
        scores = report.confidence_scores or [0.0] * len(diags)
        
        # Limit to Top 3
        for diag, score in zip(diags[:3], scores[:3]):
            st.markdown(f"""
            <div class="diag-item">
                <span style="color: #e2e8f0; font-weight: 500;">{diag}</span>
                <span class="conf-badge">{score:.2f}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Second Row: Plan and Actions
    row2_col1, row2_col2 = st.columns(2)
    
    with row2_col1:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown('<div class="med-header">💊 Suggested Care Plan</div>', unsafe_allow_html=True)
        for item in (report.medication_suggestions or []):
            st.markdown(f'<div style="color: #cbd5e1; margin-bottom: 8px;">• {item}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with row2_col2:
        st.markdown('<div class="med-card">', unsafe_allow_html=True)
        st.markdown('<div class="med-header">📋 Recommended Follow-ups</div>', unsafe_allow_html=True)
        for item in (report.follow_up_questions or []):
            st.markdown(f'<div style="color: #cbd5e1; margin-bottom: 8px;">• {item}</div>', unsafe_allow_html=True)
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
        # University Logo in Sidebar
        logo_path = os.path.join(os.path.dirname(__file__), "vnit logo (1).jpg")
        if os.path.exists(logo_path):
            st.image(logo_path, width="stretch")
            
        st.title("🩺 Medical AI")
        st.caption("v1.2.0 • Enterprise Edition")
        st.divider()
        
        # System status removed as requested
        st.info("System Online: AI Reasoning Core Active")
        
        st.divider()
        if st.button("Reload Knowledge Graph", width="stretch"):
            from utils.kg_utils import get_kg
            with st.spinner("Loading KG..."):
                get_kg(force_reload=True)
            st.success("KG Loaded!")

    # Main Title and Logo
    col_title, col_logo = st.columns([5, 1])
    with col_title:
        st.title("👨‍⚕️ Medical Assistant AI")
        st.caption("Powered by Knowledge-Graph RAG & Autonomous Live-Search Agents")
    with col_logo:
        logo_path = os.path.join(os.path.dirname(__file__), "vnit logo (1).jpg")
        if os.path.exists(logo_path):
            st.image(logo_path, width=100)

    route = st.sidebar.radio(
        "Analysis Protocol",
        ["auto", "few_shot", "cot", "rag", "agentic_rag", "graph_rag"],
        index=0,
        help="Choose the reasoning architecture for the analysis."
    )

    st.sidebar.divider()
    st.sidebar.subheader("🎙️ Speech Settings")
    provider = st.sidebar.selectbox(
        "Transcription Provider",
        ["Groq", "Sarvam", "Local"],
        index=1,
        help="Choose the AI provider for audio transcription and translation. 'Local' uses AI4Bharat IndicConformer on your GPU."
    )

    tab_text, tab_audio = st.tabs(["📝 Consult Transcript", "🎤 Audio Consultation"])

    with tab_text:
        transcript = st.text_area("Patient Conversation", height=200, placeholder="Paste the doctor-patient dialogue here...")
        if st.button("Analyze Consultation", type="primary", width="stretch"):
            if transcript.strip():
                with st.spinner("Analyzing Clinical Data..."):
                    st.session_state["result"] = run_analysis(transcript, route)
            else:
                st.warning("Please enter a transcript.")

    with tab_audio:
        lang = st.selectbox("Patient Language", ["Auto", "English", "Hindi", "Marathi", "Bengali"], index=1)
        lang_map = {"Auto": None, "English": "en", "Hindi": "hi", "Marathi": "mr", "Bengali": "bn"}
        audio_file = st.file_uploader("Upload Consultation Audio", type=["mp3", "wav", "m4a"])
        if st.button("Transcribe & Analyze Audio", type="primary", width="stretch"):
            if audio_file:
                spinner_msg = f"Transcribing via {provider}..."
                if provider == "Sarvam":
                    spinner_msg = "Transcribing via Sarvam (with Diarization)..."
                
                with st.spinner(spinner_msg):
                    raw_text = transcribe_audio(audio_file, lang_map[lang], provider=provider)
                    
                with st.spinner("Translating..."):
                    translated_text = translate_audio(audio_file, provider=provider) if lang_map[lang] != "en" else raw_text
                    
                with st.spinner("Analyzing..."):
                    st.session_state["result"] = run_analysis(raw_text, route, translated_text=translated_text)
            else:
                st.warning("Please upload an audio file.")

    if "result" in st.session_state:
        result = st.session_state["result"]
        st.divider()
        
        with st.expander("📝 Transcription & Translation Details"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Original Transcript**")
                st.write(result.raw_text)
            with col2:
                st.markdown("**Translated (English)**")
                st.write(result.cleaned_text)
        
        render_report(result)


if __name__ == "__main__":
    main()
