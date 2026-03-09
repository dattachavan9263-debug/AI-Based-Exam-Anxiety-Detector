"""
Streamlit Frontend — Exam Anxiety Detection System
Run: streamlit run frontend/streamlit_app.py
"""

import streamlit as st
import requests
import time

st.set_page_config(
    page_title="Exam Anxiety Detector",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Nunito', sans-serif; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }

    .main-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 800;
        color: #f0f0f0;
        margin-bottom: 0.2rem;
    }
    .main-subtitle {
        text-align: center;
        color: #aaaaaa;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .badge-low {
        background: #1a4731; color: #6fcf97;
        border: 2px solid #27ae60; border-radius: 12px;
        padding: 1rem 1.5rem; font-size: 1.4rem; font-weight: 800;
        text-align: center; margin: 1rem 0;
    }
    .badge-moderate {
        background: #4a3800; color: #f6c90e;
        border: 2px solid #f39c12; border-radius: 12px;
        padding: 1rem 1.5rem; font-size: 1.4rem; font-weight: 800;
        text-align: center; margin: 1rem 0;
    }
    .badge-high {
        background: #4a1020; color: #ff6b6b;
        border: 2px solid #e74c3c; border-radius: 12px;
        padding: 1rem 1.5rem; font-size: 1.4rem; font-weight: 800;
        text-align: center; margin: 1rem 0;
    }
    .tip-box {
        background: #1e1e2e; border-left: 4px solid #7c6aff;
        border-radius: 8px; padding: 0.8rem 1.2rem;
        margin: 0.5rem 0; color: #e0e0e0; font-size: 0.97rem;
    }
    .section-label {
        color: #cccccc; font-size: 1.1rem;
        font-weight: 700; margin: 1.2rem 0 0.5rem 0;
    }
    .disclaimer {
        background: #2a2500; border: 1px solid #665c00;
        border-radius: 10px; padding: 0.8rem 1.2rem;
        font-size: 0.88rem; color: #ccbb55; margin-top: 1.5rem;
    }
    .footer {
        text-align: center; color: #666;
        font-size: 0.82rem; padding: 2rem 0 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🎓 Exam Anxiety Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="main-subtitle">AI-powered tool to assess your exam stress level and offer support</div>', unsafe_allow_html=True)

BACKEND_URL = "http://localhost:8000"

# ── Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ System Status")
    try:
        health = requests.get(f"{BACKEND_URL}/health", timeout=3).json()
        if health.get("model_ready"):
            st.success("Backend: Online\nModel: Loaded")
        else:
            st.warning("Model not loaded.\nRun python train_model.py first.")
    except Exception:
        st.error("Backend offline.\nRun:\nuvicorn backend.app:app --reload")
    st.markdown("---")
    st.markdown("**How to use:**\n1. Type how you feel\n2. Click Analyze\n3. View results and tips")

# ── Input ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">📝 How are you feeling about your upcoming exam?</div>', unsafe_allow_html=True)

user_input = st.text_area(
    label="",
    placeholder="Example: I have been unable to sleep and I keep panicking about failing the exam tomorrow...",
    height=130,
    max_chars=500,
)
st.caption(f"{len(user_input)}/500 characters")

st.markdown('<div class="section-label">Try an example:</div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
if col1.button("😊 Low anxiety"):
    user_input = "I studied well and feel confident about tomorrow's exam."
if col2.button("😰 Moderate anxiety"):
    user_input = "I am nervous and keep re-reading notes because I am worried I might forget things."
if col3.button("😱 High anxiety"):
    user_input = "I cannot stop panicking. I feel sick, cannot sleep, and my mind goes blank when I study."

# ── Analyze ───────────────────────────────────────────────────────────────
analyze = st.button("🔍 Analyze My Anxiety Level", type="primary", use_container_width=True)

if analyze:
    if not user_input.strip():
        st.warning("Please enter some text describing how you feel.")
    else:
        with st.spinner("Analyzing with BERT model..."):
            time.sleep(0.5)
            try:
                resp = requests.post(f"{BACKEND_URL}/predict", json={"text": user_input}, timeout=15)
                resp.raise_for_status()
                result = resp.json()

                label      = result["label"]
                confidence = result["confidence"]
                probs      = result["probabilities"]
                tips       = result["tips"]

                emoji = {"Low": "🟢", "Moderate": "🟡", "High": "🔴"}.get(label, "⚪")
                badge_class = f"badge-{label.lower()}"

                st.markdown(f"""
                    <div class="{badge_class}">
                        {emoji} Anxiety Level: {label} &nbsp;|&nbsp; Confidence: {confidence*100:.1f}%
                    </div>
                """, unsafe_allow_html=True)

                with st.expander("📊 View detailed probabilities"):
                    for lbl, prob in probs.items():
                        st.markdown(f"**{lbl}**")
                        st.progress(float(prob))
                        st.caption(f"{prob*100:.1f}%")

                st.markdown('<div class="section-label">💡 Personalized Tips for You</div>', unsafe_allow_html=True)
                for tip in tips:
                    st.markdown(f'<div class="tip-box">{tip}</div>', unsafe_allow_html=True)

                st.markdown("""
                <div class="disclaimer">
                    ⚠️ <strong>Disclaimer:</strong> This tool is for educational purposes only and is
                    <strong>non-diagnostic</strong>. It does not replace professional mental health assessment.
                    If you are struggling, please reach out to a counselor or mental health professional.
                </div>
                """, unsafe_allow_html=True)

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to backend. Make sure you ran:\nuvicorn backend.app:app --reload")
            except Exception as e:
                st.error(f"Error: {e}")

# ── Footer ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    AI-Based Exam Anxiety Detection System | BERT + FastAPI + Streamlit<br>
    Non-diagnostic educational tool
</div>
""", unsafe_allow_html=True)
