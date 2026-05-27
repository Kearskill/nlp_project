import streamlit as st

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="NLP Multilingual Detector",
    page_icon="🥶",
    layout="centered",
)

# --- ADVANCED CUSTOM CSS FOR PREMIUM UI ---
st.markdown("""
    <style>
    /* Import modern Google font */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    /* Apply font to entire app */
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        background-color: #0b0f19 !important;
    }
    
    /* Main container background gradient */
    .stApp {
        background: radial-gradient(circle at 50% -20%, #1e2640 0%, #0b0f19 70%);
    }
    
    /* Header Container */
    .header-container {
        text-align: center;
        padding: 2.5rem 0 1.5rem 0;
    }
    
    /* Futuristic Title styling */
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

    /* Target Streamlit's native containers for premium Glassmorphism */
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
    
    /* Accent Badge Label inside cards */
    .card-label {
        color: #4ade80;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 0.75rem;
        margin-bottom: 14px;
    }
    
    /* Custom Styling for the native Streamlit Button */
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

    /* Target Text Area input states */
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

    /* Result Row Custom Styling */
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
        <p class="title-text">NLP Project</p>
        <p class="subtitle-text">Advanced Mixed Language Text Detection</p>
    </div>
""", unsafe_allow_html=True)

# --- INPUT SECTION (Wrapped safely in a Streamlit container) ---
with st.container(border=True):
    st.markdown('<p class="card-label">MIXED LANGUAGE TEXT</p>', unsafe_allow_html=True)
    
    # Prompt empty by default so user has to type, or keep your placeholder
    user_input = st.text_area(
        label="Text Area",
        value="", 
        placeholder="Type your mixed language sentence here... (e.g., Good Morning, nama saya John)",
        height=110,
        label_visibility="collapsed"
    )
    
    # The submission button trigger
    analyze_btn = st.button("Analyze My Text", use_container_width=True)


# --- CONDITIONAL DETECTION RESULTS SECTION ---
# This block ONLY runs when the button is actively pressed and text isn't empty
if analyze_btn and user_input.strip():
    with st.container(border=True):
        st.markdown('<p class="card-label">DETECTED LANGUAGE COMPOSITION</p>', unsafe_allow_html=True)
        
        # Color coding metrics back to vibrant profiles (instead of standard white text)
        languages = [
            {"name": "English", "percentage": 50, "color": "#ffffff"},
            {"name": "Malay", "percentage": 30, "color": "#ffffff"},
            {"name": "Chinese", "percentage": 20, "color": "#ffffff"}
        ]
        
        # Display elegant progress tracks dynamically
        for lang in languages:
            st.markdown(f"""
                <div class="result-row">
                    <span style="font-weight: 600; font-size: 1.05rem; color: #f1f5f9;">{lang['name']}</span>
                    <span class="lang-badge" style="background: {lang['color']}20; color: {lang['color']};">{lang['percentage']}% Match</span>
                </div>
            """, unsafe_allow_html=True)
            
            # Native Streamlit progress bar tied cleanly underneath the metric row
            st.progress(lang['percentage'] / 100)
            st.write("") 

# --- FOOTER ---
st.markdown("<div style='text-align: center; color: #475569; font-size: 0.85rem; margin-top: 5rem; font-weight: 500;'>This is All Me</div>", unsafe_allow_html=True)