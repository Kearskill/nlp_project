import streamlit as st
from model import (
    load_language_labels,
    load_fasttext_model,
    preprocess_for_ensemble,
    ensemble_detect_language,
    detect_languages_granular,
    get_model_top_predictions,
)

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Zika | NLP Multilingual Detector",
    page_icon="🥶",
    layout="centered",
)

# --- LOAD MODELS & DATA ---
code_to_name = load_language_labels()
ft_model = load_fasttext_model()

MAX_WORDS = 1200
MAX_CHARS = 5000

# --- ADVANCED CUSTOM CSS FOR PREMIUM UI ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        background-color: #0b0f19 !important;
    }
    
    .stApp {
        background: radial-gradient(circle at 50% -20%, #1e2640 0%, #0b0f19 70%);
    }
    
    .header-container {
        text-align: center;
        padding: 2.5rem 0 1.5rem 0;
    }
    
    .title-text {
        font-weight: 800;
        font-size: 3.5rem;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, #a7f3d0 0%, #4ade80 25%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    
    .subtitle-text {
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 400;
    }

    [data-testid="stVerticalBlockBorderContainer"] {
        background: rgba(30, 41, 59, 0.4) !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        padding: 30px !important;
        border-radius: 20px !important;
        border: 1px solid rgba(255, 255, 255, 0.06) !important;
        box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.5) !important;
        margin-bottom: 2rem !important;
    }
    
    .card-label {
        color: #4ade80;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 0.75rem;
        margin-bottom: 14px;
    }
    
    div.stButton > button {
        background: linear-gradient(90deg, #22c55e 0%, #3b82f6 100%) !important;
        color: white !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        border: none !important;
        padding: 12px 24px !important;
        border-radius: 12px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(34, 197, 94, 0.2) !important;
        margin-top: 10px !important;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(34, 197, 94, 0.4) !important;
    }

    div[data-testid="stTextArea"] textarea {
        background-color: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        color: #f8fafc !important;
        font-size: 1.05rem !important;
    }
    
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #4ade80 !important;
        box-shadow: 0 0 0 1px #4ade80 !important;
    }

    .result-row {
        background: rgba(15, 23, 42, 0.4);
        padding: 16px;
        border-radius: 12px;
        margin-bottom: 12px;
        border: 1px solid rgba(255, 255, 255, 0.03);
    }
    
    .lang-badge {
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        float: right;
    }
    </style>
""", unsafe_allow_html=True)

# --- HEADER SECTION ---
st.markdown("""
    <div class="header-container">
        <p class="title-text">Zika</p>
        <p class="subtitle-text">Language Detector App For Text</p>
    </div>
""", unsafe_allow_html=True)

# --- INPUT SECTION ---
with st.container(border=True):
    st.markdown('<p class="card-label">MIXED LANGUAGE TEXT</p>', unsafe_allow_html=True)
    
    user_input = st.text_area(
        label="Text Area",
        value="",
        placeholder="Type your mixed language sentence here...",
        height=180,
        max_chars=MAX_CHARS,
        label_visibility="collapsed",
    )

    word_count = len(user_input.split())
    char_count = len(user_input)
    st.caption(f"Words: {word_count} / {MAX_WORDS} · Characters: {char_count} / {MAX_CHARS}")
    
    analyze_btn = st.button("Analyze My Text", use_container_width=True)


# --- CONDITIONAL DETECTION RESULTS SECTION ---
if analyze_btn:
    if not user_input.strip():
        st.warning("Please enter some text before analyzing.")
    elif word_count > MAX_WORDS:
        st.warning(f"Please shorten your text to {MAX_WORDS} words or fewer before analyzing.")
    else:
        clean_text = preprocess_for_ensemble(user_input)

        # Run predictions via the imported logic
        primary_code, model_source = ensemble_detect_language(clean_text, code_to_name, ft_model)
        primary_name = code_to_name.get(primary_code, primary_code.upper())

        # Granular per-word breakdown (new): repeatedly detect top language
        # and remove matching words to compute per-language word percentages.
        granular_data = detect_languages_granular(clean_text, code_to_name, ft_model)

        # Also keep the model top predictions for reference
        languages_data = get_model_top_predictions(model_source, clean_text, code_to_name, ft_model, k=10)

        # Display Results
        with st.container(border=True):
            st.markdown(f'<p class="card-label">FINAL VERDICT: <span style="color: #ffffff;">{primary_name} ({primary_code.upper()})</span></p>', unsafe_allow_html=True)
            st.markdown(f'<p style="color: #94a3b8; margin-top: 0.5rem; margin-bottom: 1rem;">Model source: <strong>{model_source}</strong></p>', unsafe_allow_html=True)

            if languages_data:
                st.markdown(f'<p class="card-label">TOP {len(languages_data)} PREDICTIONS FROM {model_source}</p>', unsafe_allow_html=True)

                for lang in languages_data:
                    code_display = lang.get('code', '').upper()
                    color = lang.get('color', '#4ade80')
                    st.markdown(f"""
                        <div class="result-row">
                            <span style="font-weight: 600; font-size: 1.05rem; color: #f1f5f9;">{lang['name']} {f'({code_display})' if code_display else ''}</span>
                            <span class="lang-badge" style="background: {color}20; color: {color};">{lang['percentage']}% Match</span>
                        </div>
                    """, unsafe_allow_html=True)

                    if 'progress_val' in lang:
                        st.progress(lang['progress_val'])
                        st.write("")
            else:
                st.info(f"No top predictions available for the {model_source} model.")

            # --- Granular breakdown display ---
            if granular_data:
                st.markdown(f'<p class="card-label">LANGUAGE BREAKDOWN (WORD-LEVEL)</p>', unsafe_allow_html=True)
                for lang in granular_data:
                    code_display = lang.get('code', '').upper()
                    color = lang.get('color', '#4ade80')
                    st.markdown(f"""
                        <div class="result-row">
                            <span style="font-weight: 600; font-size: 1.05rem; color: #f1f5f9;">{lang['name']} {f'({code_display})' if code_display else ''}</span>
                            <span class="lang-badge" style="background: {color}20; color: {color};">{lang['percentage']}% Words</span>
                        </div>
                    """, unsafe_allow_html=True)

                    if 'progress_val' in lang:
                        st.progress(lang['progress_val'])
                        st.write("")

# --- FOOTER ---
st.markdown("<div style='text-align: center; color: #475569; font-size: 0.85rem; margin-top: 5rem; font-weight: 500;'>Welcome To Zika! Your Personal Text Detector App</div>", unsafe_allow_html=True)