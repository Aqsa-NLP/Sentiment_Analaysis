# 🧠 SentimentIQ — Advanced NLP Sentiment Analyzer

A production-quality, dark-themed Streamlit app that classifies any text as
**Positive 😊**, **Negative 😠**, or **Neutral 😐** using VADER NLP.
Works 100 % offline — no API keys, no internet required after install.

---

## ✨ Features

| Feature | Description |
|---|---|
| Sentiment label | Positive 😊 / Negative 😠 / Neutral 😐 |
| Compound score | Exact VADER score −1.0 … +1.0 |
| Polarity gauge | Animated visual bar from −1 to +1 |
| VADER breakdown | Individual pos / neg / neu ratio scores |
| Intensity | Overwhelming → Very Strong → Strong → Moderate → Mild |
| Subjectivity | TextBlob-powered: Opinionated vs Objective |
| Sentence breakdown | Per-sentence analysis for multi-sentence input |
| Quick examples | 9 one-click example buttons (pos / neg / neu) |
| Live mode | Real-time analysis as you type (toggle) |
| History panel | Session history with counts and average score |
| CSV export | Download full history with all scores |

---

## 🚀 Installation & Setup

### Step 1 — Clone / Download
Place `app.py` and `requirements.txt` in a folder, e.g. `sentimentiq/`.

### Step 2 — (Recommended) Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Run the app
```bash
streamlit run app.py
```

Your browser will open automatically at **http://localhost:8501**

---

## 🧠 How the NLP Works

### Why VADER?
VADER (**V**alence **A**ware **D**ictionary and s**E**ntiment **R**easoner) was
chosen as the primary engine because it was purpose-built for short, real-world
text (reviews, tweets, comments). Unlike TextBlob, VADER understands:

- **Punctuation**: `"great!!!"` scores higher than `"great"`
- **CAPS**: `"LOVE IT"` is stronger than `"love it"`
- **Negations**: `"not good"` ≠ `"good"`
- **Emoticons**: `":)"` is positive
- **Boosters**: `"extremely bad"` < `"very bad"` < `"bad"`

TextBlob is used additionally to compute the **subjectivity** score
(how opinionated vs factual the text is).

### Classification Thresholds
```
compound >= +0.05  →  Positive 😊
compound <= −0.05  →  Negative 😠
otherwise          →  Neutral  😐
```

---

## 📁 File Structure
```
sentimentiq/
├── app.py            # Complete Streamlit application (~300 lines)
├── requirements.txt  # 4 pip packages
└── README.md         # This file
```

---

## 🔌 Works Offline
All models and lexicons ship inside the pip packages.
No network calls are made at runtime.
