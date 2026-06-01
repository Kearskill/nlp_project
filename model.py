import streamlit as st
import pandas as pd
import os
import urllib.request
import pycld2 as cld2
from langdetect import detect_langs
from langdetect.lang_detect_exception import LangDetectException

@st.cache_data
def load_language_labels():
    """Loads the ISO to English language mapping."""
    try:
        df = pd.read_csv("labels.csv", sep=";")
        return dict(zip(df['Wiki Code'], df['English']))
    except Exception as e:
        st.warning(f"Could not load labels.csv. Make sure it is in the repository. Error: {e}")
        return {}

@st.cache_resource
def load_fasttext_model():
    """Downloads the 126MB FastText model if missing, then loads it."""
    model_path = "lid.176.bin"
    if not os.path.exists(model_path):
        with st.spinner("Downloading FastText model (126MB) for the first time. This only happens once..."):
            urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin", model_path)
    
    import fasttext
    return fasttext.load_model(model_path)

def preprocess_for_ensemble(text):
    """Cleans text for prediction."""
    text = str(text)
    return text.replace('\n', ' ').strip()

def ensemble_detect_language(text, code_to_name, ft_model, fasttext_confidence_threshold=0.85):
    """The ensemble logic: FastText -> CLD2 -> LangDetect."""
    if not text or not str(text).strip():
        return "unknown"

    # 1. FastText (Primary Detector)
    try:
        ft_pred = ft_model.predict(text, k=1)
        ft_lang = ft_pred[0][0].replace('__label__', '')
        ft_conf = ft_pred[1][0]

        if ft_conf >= fasttext_confidence_threshold:
            return ft_lang
    except Exception:
        pass

    # 2. CLD2 (First Fallback)
    try:
        is_reliable, _, details = cld2.detect(text)
        if is_reliable:
            return details[0][1]
    except Exception:
        pass

    # 3. LangDetect (Final Catch-all)
    try:
        ld_pred = detect_langs(text)
        if ld_pred:
            return ld_pred[0].lang
    except LangDetectException:
        pass
    except Exception:
        pass

    return "unknown"

def get_top_fasttext_predictions(text, code_to_name, ft_model, k=10):
    """Fetches the top K predictions for the UI progress bars."""
    # 10 vibrant colors for 10 progress bars
    ui_colors = [
        "#4ade80", "#3b82f6", "#f59e0b", "#ec4899", "#8b5cf6", 
        "#14b8a6", "#10b981", "#f43f5e", "#f97316", "#0ea5e9"
    ]
    languages_data = []
    
    try:
        ft_preds, ft_probs = ft_model.predict(text, k=k)
        for i in range(len(ft_preds)):
            raw_code = ft_preds[i].replace('__label__', '')
            lang_name = code_to_name.get(raw_code, raw_code.upper())
            
            # THE FIX: Clamp the probability strictly between 0.0 and 1.0
            # This prevents FastText's negative floating-point errors from crashing Streamlit
            clamped_prob = max(0.0, min(1.0, float(ft_probs[i])))
            percentage = round(clamped_prob * 100, 2)
            
            languages_data.append({
                "name": lang_name, 
                "percentage": percentage, 
                "color": ui_colors[i] if i < len(ui_colors) else "#ffffff",
                "progress_val": clamped_prob # Pass the safe value to Streamlit
            })
    except Exception as e:
        # Print to terminal for debugging if it ever fails again
        print(f"Error generating probabilities: {e}")
        pass
        
    return languages_data