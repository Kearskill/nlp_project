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
    """The ensemble logic: FastText -> CLD2 -> LangDetect.

    Returns a tuple `(language_code, model_source)` so the UI can show the verdict source and
    fetch top predictions from the same model.
    """
    if not text or not str(text).strip():
        return "unknown", "none"

    # 1. FastText (Primary Detector)
    try:
        ft_pred = ft_model.predict(text, k=1)
        ft_lang = ft_pred[0][0].replace('__label__', '')
        ft_conf = ft_pred[1][0]

        if ft_conf >= fasttext_confidence_threshold:
            return ft_lang, "FastText"
    except Exception:
        pass

    # 2. CLD2 (First Fallback)
    try:
        is_reliable, _, details = cld2.detect(text)
        if is_reliable and details:
            return details[0][1], "CLD2"
    except Exception:
        pass

    # 3. LangDetect (Final Catch-all)
    try:
        ld_pred = detect_langs(text)
        if ld_pred:
            return ld_pred[0].lang, "LangDetect"
    except LangDetectException:
        pass
    except Exception:
        pass

    return "unknown", "unknown"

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
                "code": raw_code,
                "percentage": percentage,
                "color": ui_colors[i] if i < len(ui_colors) else "#ffffff",
                "progress_val": clamped_prob # Pass the safe value to Streamlit
            })
    except Exception as e:
        # Print to terminal for debugging if it ever fails again
        print(f"Error generating probabilities: {e}")
        pass
        
    return languages_data


def get_top_cld2_predictions(text, code_to_name, k=3):
    """Fetches the top CLD2 predictions for the UI.

    CLD2 returns a detail tuple of the top predicted languages. We show the top 3
    languages with their percentages.
    """
    ui_colors = [
        "#4ade80", "#3b82f6", "#f59e0b", "#ec4899", "#8b5cf6",
        "#14b8a6", "#10b981", "#f43f5e", "#f97316", "#0ea5e9"
    ]
    languages_data = []

    try:
        _, _, details = cld2.detect(text)
        for detail in details:
            if len(languages_data) >= k:
                break

            lang_label = detail[0] or "Unknown"
            raw_code = detail[1] or ""
            percentage = round(float(detail[2]), 2) if detail[2] is not None else 0.0
            if raw_code.lower() == "un" or lang_label.lower() == "unknown" or percentage <= 0.0:
                continue

            lang_name = code_to_name.get(raw_code, lang_label)
            index = len(languages_data)
            languages_data.append({
                "name": lang_name,
                "code": raw_code,
                "percentage": percentage,
                "color": ui_colors[index] if index < len(ui_colors) else "#ffffff",
                "progress_val": max(0.0, min(1.0, percentage / 100.0)),
            })
    except Exception as e:
        print(f"Error generating CLD2 predictions: {e}")

    return languages_data


def get_top_langdetect_predictions(text, code_to_name, k=10):
    """Fetches the top LangDetect predictions for the UI."""
    ui_colors = [
        "#4ade80", "#3b82f6", "#f59e0b", "#ec4899", "#8b5cf6",
        "#14b8a6", "#10b981", "#f43f5e", "#f97316", "#0ea5e9"
    ]
    languages_data = []

    try:
        ld_preds = detect_langs(text)
        for i, pred in enumerate(ld_preds[:k]):
            percentage = round(float(pred.prob) * 100, 2)
            languages_data.append({
                "name": code_to_name.get(pred.lang, pred.lang.upper()),
                "code": pred.lang,
                "percentage": percentage,
                "color": ui_colors[i] if i < len(ui_colors) else "#ffffff",
                "progress_val": percentage / 100.0,
            })
    except Exception as e:
        print(f"Error generating LangDetect predictions: {e}")

    return languages_data


def get_model_top_predictions(model_source, text, code_to_name, ft_model, k=10):
    """Fetches the top predictions from the same model that produced the final verdict."""
    if model_source == "FastText":
        return get_top_fasttext_predictions(text, code_to_name, ft_model, k=k)
    if model_source == "CLD2":
        return get_top_cld2_predictions(text, code_to_name, k=3)
    if model_source == "LangDetect":
        return get_top_langdetect_predictions(text, code_to_name, k=k)
    return []