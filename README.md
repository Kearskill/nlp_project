# Zika - NLP Multilingual Text Detector 🥶

Zika is a sleek, web-based Natural Language Processing (NLP) application designed to accurately detect the language of any given text. Built with Streamlit, it utilizes a robust ensemble learning architecture to analyze mixed or unknown language inputs and provide highly accurate composition predictions.

## ✨ Features

* **Advanced UI/UX:** A premium, futuristic Glassmorphism interface built using custom CSS and the 'Plus Jakarta Sans' font.
* **Ensemble Fallback Architecture:** Zika does not rely on a single model. It cascades through three powerful NLP libraries to ensure the highest accuracy:
  1. **FastText:** Acts as the primary detector (using the `lid.176.bin` model).
  2. **CLD2 (pycld2):** Serves as the first fallback if FastText confidence is low.
  3. **LangDetect:** The final catch-all mechanism for edge cases.
* **Dynamic Model Handling:** Automatically downloads the heavy 126MB FastText model on its first run and caches it for lightning-fast subsequent inferences.
* **Probability Metrics:** Displays up to the top 10 predicted languages visually using progress bars and match percentages.

## 🛠️ Tech Stack

* **Frontend:** [Streamlit](https://streamlit.io/)
* **Machine Learning & NLP:** `fasttext-wheel`, `pycld2`, `langdetect`
* **Data Manipulation:** `pandas`

## 🚀 Installation & Setup

Follow these instructions to run the application on your local machine.

### 1. Prerequisites
Ensure you have Python 3.8 or higher installed on your system.

### 2. Clone the Repository
```bash
git clone [https://github.com/Kearskill/nlp_project.git](https://github.com/Kearskill/nlp_project.git)
cd nlp_project
```

### 3. Install Dependencies  
```bash
pip install -r requirements.txt
```

### 4. Required Data Files

Ensure that the labels.csv file (which maps Wikipedia ISO language codes to standard English names) is present in the root directory.


### 5. Run the Application

Launch the Streamlit server.

```bash
streamlit run
```

The app will automatically open in your default web browser. On the very first run, please allow a few moments for the FastText model to download.


## Project Structures
```bash
nlp_project/
│
├── model.py              # Backend logic: model downloading, caching, and ensemble predictions
├── streamlit_app.py      # Frontend UI: custom CSS, text inputs, and visual result rendering
├── requirements.txt      # Required Python packages for deployment
└── labels.csv            # Dataset containing language names and ISO codes
```

How to Use  
1. Navigate to the web app interface.
2. Locate the "MIXED LANGUAGE TEXT" input box.
3. Type or paste the sentence you want to analyze.
4. Click the "Analyze My Text" button.
5. Zika will evaluate the text and return the Final Verdict along with the confidence percentages of the top detected languages.

Author
- WID3002 OCC 1 Group 19 Session 25/26