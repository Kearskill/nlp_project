import streamlit as st
import pandas as pd
import os
import urllib.request
import pycld2 as cld2
from langdetect import detect_langs
from langdetect.lang_detect_exception import LangDetectException
import re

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
    """Cleans text for prediction by removing newlines, carriage returns, and extra spaces."""
    return re.sub(r'\s+', ' ', str(text)).strip()

def ensemble_detect_language(text, code_to_name, ft_model, fasttext_confidence_threshold=0.85):
    """The ensemble logic: FastText -> CLD2 -> LangDetect."""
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
            
            clamped_prob = max(0.0, min(1.0, float(ft_probs[i])))
            percentage = round(clamped_prob * 100, 2)
            
            languages_data.append({
                "name": lang_name,
                "code": raw_code,
                "percentage": percentage,
                "color": ui_colors[i] if i < len(ui_colors) else "#ffffff",
                "progress_val": clamped_prob
            })
    except Exception as e:
        print(f"Error generating probabilities: {e}")
        pass
        
    return languages_data

def get_top_cld2_predictions(text, code_to_name, k=3):
    ui_colors = [
        "#4ade80", "#3b82f6", "#f59e0b", "#ec4899", "#8b5cf6",
        "#14b8a6", "#10b981", "#f43f5e", "#f97316", "#0ea5e9"
    ]
    languages_data = []

    try:
        _, _, details = cld2.detect(text)
        for detail in details:
            if len(languages_data) >= k: break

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
    if model_source == "FastText":
        return get_top_fasttext_predictions(text, code_to_name, ft_model, k=k)
    if model_source == "CLD2":
        return get_top_cld2_predictions(text, code_to_name, k=3)
    if model_source == "LangDetect":
        return get_top_langdetect_predictions(text, code_to_name, k=k)
    return []

def detect_languages_granular(text, code_to_name, ft_model):
    """
    Iteratively removes words belonging to the chunk's dominant language.
    Uses all 3 models (FastText, CLD2, LangDetect) for bulletproof word-level detection.
    """
    ui_colors = [
        "#4ade80", "#3b82f6", "#f59e0b", "#ec4899", "#8b5cf6",
        "#14b8a6", "#10b981", "#f43f5e", "#f97316", "#0ea5e9"
    ]

    # 1. Clean and Tokenize
    clean_text = re.sub(r'\s+', ' ', str(text)).strip()
    raw_tokens = clean_text.split()
    strip_chars = "\"'.,!?;:\\()[]{}<>«»—–…‚„”“`~"
    tokens = [t.strip(strip_chars) for t in raw_tokens if t.strip(strip_chars)]
    
    total_words = len(tokens)
    if total_words == 0:
        return []

    # --- BULLETPROOF HELPER FUNCTIONS ---
    def get_best_lang(t):
        """Gets the dominant language of a string using the ensemble."""
        if not t: return "unknown"
        try:
            res = ft_model.predict(t, k=1)
            if res[1][0] >= 0.1: return res[0][0].replace('__label__', '')
        except: pass
        try:
            _, _, details = cld2.detect(t)
            if details and details[0][1] and details[0][1] != 'un': return details[0][1]
        except: pass
        try:
            preds = detect_langs(t)
            if preds: return preds[0].lang
        except: pass
        return "unknown"

    def word_matches(w, target_lang):
        """Checks if a single word matches the target language across models."""
        if not w: return False
        
        # 1. FastText check
        try:
            res = ft_model.predict(w, k=5)
            langs = [lbl.replace('__label__', '') for lbl in res[0]]
            if target_lang in langs: return True
            # NLP Hack: Handle heavy Indonesian/Malay confusion on single words
            if target_lang in ['ms', 'id'] and any(l in langs for l in ['ms', 'id']): return True
        except: pass
        
        # 2. CLD2 check
        try:
            _, _, details = cld2.detect(w)
            if details and details[0][1] == target_lang: return True
            if target_lang in ['ms', 'id'] and details[0][1] in ['ms', 'id']: return True
        except: pass
        
        return False

    # --- ITERATIVE REMOVAL ALGORITHM ---
    remaining = tokens[:]
    lang_counts = {}
    max_iters = total_words + 5 # Safety net
    iters = 0

    while remaining and iters < max_iters:
        iters += 1
        joined_text = " ".join(remaining)
        
        # 1. Get dominant language of the current chunk
        dom_lang = get_best_lang(joined_text)
        
        new_remaining = []
        assigned_in_this_iter = False

        # 2. Extract words that match the dominant language
        for word in remaining:
            if dom_lang != "unknown" and word_matches(word, dom_lang):
                lang_counts[dom_lang] = lang_counts.get(dom_lang, 0) + 1
                assigned_in_this_iter = True
            else:
                new_remaining.append(word)

        # 3. Fallback: If no words matched, force-assign the first word 
        # so we don't get stuck in an infinite loop.
        if not assigned_in_this_iter and remaining:
            fallback_word = remaining[0]
            fallback_lang = get_best_lang(fallback_word)
            lang_counts[fallback_lang] = lang_counts.get(fallback_lang, 0) + 1
            new_remaining = remaining[1:]

        remaining = new_remaining

    # --- FORMAT FOR UI ---
    items = sorted(lang_counts.items(), key=lambda x: x[1], reverse=True)
    languages_data = []
    
    for i, (code, count) in enumerate(items):
        name = code_to_name.get(code, code.upper())
        percentage = round((count / total_words) * 100, 2)
        progress_val = max(0.0, min(1.0, count / total_words))
        
        languages_data.append({
            "name": name,
            "code": code,
            "percentage": percentage,
            "color": ui_colors[i] if i < len(ui_colors) else "#ffffff",
            "progress_val": progress_val,
        })

    return languages_data