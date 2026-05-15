# =============================================================================
#  SentimentIQ — Advanced NLP Sentiment Analyzer
#  File   : app.py
#  Run    : streamlit run app.py
# =============================================================================
#
#  WHY VADER over TextBlob?
#  ─────────────────────────
#  TextBlob uses a simple averaged word-polarity lookup.  VADER (Valence
#  Aware Dictionary and sEntiment Reasoner) was designed specifically for
#  *social-media / short-text* sentiment.  It understands:
#    • Punctuation emphasis  ("great!!!" > "great")
#    • ALL-CAPS  ("LOVE IT" is stronger than "love it")
#    • Negations  ("not good" ≠ "good")
#    • Emoticons  (":)" is positive)
#    • Degree modifiers  ("very bad" < "extremely bad")
#  VADER returns four scores: pos / neg / neu / compound.  The *compound*
#  score is our single headline number (range −1.0 … +1.0).
#  It works 100 % offline — the lexicon ships inside the package.
#
#  Classification thresholds (standard VADER recommendation):
#    compound ≥  0.05  →  Positive
#    compound ≤ −0.05  →  Negative
#    otherwise          →  Neutral
# =============================================================================

import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import pandas as pd
from datetime import datetime
import math

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="SentimentIQ",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
#  GLOBAL CSS
# =============================================================================
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── CSS Variables ── */
:root {
    --bg:        #07080f;
    --surface:   #0f1018;
    --border:    #1c1e2e;
    --border2:   #252738;
    --muted:     #4a4d6a;
    --text:      #dde0f5;
    --subtext:   #7b7f9e;
    --pos:       #22c55e;
    --pos-bg:    #0a1f12;
    --pos-glow:  #22c55e33;
    --neg:       #ef4444;
    --neg-bg:    #1f0a0a;
    --neg-glow:  #ef444433;
    --neu:       #f59e0b;
    --neu-bg:    #1f1708;
    --neu-glow:  #f59e0b33;
    --accent:    #6366f1;
    --accent2:   #ec4899;
}

/* ── Base ── */
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 4rem; max-width: 1200px; }

/* ── Animated noise-grain background ── */
.stApp::before {
    content: '';
    position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)' opacity='0.04'/%3E%3C/svg%3E");
    opacity: 0.6;
}

/* ══════════════════════════  HEADER  ══════════════════════════ */
.hero {
    padding: 3.5rem 0 2.5rem;
    text-align: center;
    position: relative;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 4px;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.hero-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: clamp(3.5rem, 8vw, 6.5rem);
    line-height: 0.95;
    letter-spacing: 2px;
    background: linear-gradient(135deg, #e0e7ff 0%, #a5b4fc 40%, #ec4899 70%, #f97316 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.8rem;
}
.hero-sub {
    font-size: 1rem;
    color: var(--subtext);
    font-weight: 400;
    max-width: 460px;
    margin: 0 auto;
    line-height: 1.6;
}

/* ══════════════════════════  CARDS  ══════════════════════════ */
.glass-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.6rem;
    margin-bottom: 1rem;
    transition: border-color 0.3s;
}
.glass-card:hover { border-color: var(--border2); }

.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 3px;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Result card (big central display) ── */
.result-card {
    border-radius: 24px;
    padding: 2.2rem 1.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: box-shadow 0.4s;
}
.result-card.pos {
    background: linear-gradient(145deg, var(--pos-bg) 0%, #0d2a17 100%);
    border: 1.5px solid #22c55e44;
    box-shadow: 0 0 60px var(--pos-glow), inset 0 1px 0 #22c55e22;
}
.result-card.neg {
    background: linear-gradient(145deg, var(--neg-bg) 0%, #2a0d0d 100%);
    border: 1.5px solid #ef444444;
    box-shadow: 0 0 60px var(--neg-glow), inset 0 1px 0 #ef444422;
}
.result-card.neu {
    background: linear-gradient(145deg, var(--neu-bg) 0%, #2a1e08 100%);
    border: 1.5px solid #f59e0b44;
    box-shadow: 0 0 60px var(--neu-glow), inset 0 1px 0 #f59e0b22;
}

/* Decorative radial glow behind emoji */
.result-card::before {
    content: '';
    position: absolute;
    top: -40px; left: 50%; transform: translateX(-50%);
    width: 200px; height: 200px;
    border-radius: 50%;
    filter: blur(60px);
    opacity: 0.25;
    pointer-events: none;
}
.result-card.pos::before { background: var(--pos); }
.result-card.neg::before { background: var(--neg); }
.result-card.neu::before { background: var(--neu); }

.result-emoji {
    font-size: 5.5rem;
    line-height: 1;
    display: block;
    margin-bottom: 0.6rem;
    animation: pulse-emoji 2.8s ease-in-out infinite;
    filter: drop-shadow(0 0 24px currentColor);
}
@keyframes pulse-emoji {
    0%, 100% { transform: scale(1) translateY(0); }
    50%       { transform: scale(1.07) translateY(-6px); }
}
.result-label {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.6rem;
    letter-spacing: 3px;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.result-card.pos .result-label { color: var(--pos); }
.result-card.neg .result-label { color: var(--neg); }
.result-card.neu .result-label { color: var(--neu); }

.result-compound {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.2rem;
    font-weight: 600;
    margin-bottom: 0.15rem;
}
.result-card.pos .result-compound { color: #86efac; }
.result-card.neg .result-compound { color: #fca5a5; }
.result-card.neu .result-compound { color: #fcd34d; }

.result-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    color: var(--muted);
    text-transform: uppercase;
}

/* ══════════════════════════  GAUGE / PROGRESS  ══════════════════════════ */
.gauge-wrap { margin: 0.8rem 0; }
.gauge-track {
    height: 10px;
    border-radius: 100px;
    background: #1a1c2e;
    position: relative;
    overflow: hidden;
    box-shadow: inset 0 1px 3px #00000066;
}
.gauge-fill {
    height: 100%;
    border-radius: 100px;
    position: absolute;
    top: 0;
    transition: width 0.8s cubic-bezier(0.34,1.56,0.64,1), left 0.8s cubic-bezier(0.34,1.56,0.64,1);
}
.gauge-fill.pos { background: linear-gradient(90deg, #16a34a, #4ade80, #86efac); left: 50%; }
.gauge-fill.neg { background: linear-gradient(270deg, #b91c1c, #ef4444, #fca5a5); right: 50%; }
.gauge-fill.neu { background: linear-gradient(90deg, #b45309, #f59e0b, #fcd34d); left: 50%; }
.gauge-center {
    position: absolute; top: 50%; left: 50%;
    transform: translate(-50%, -50%);
    width: 2px; height: 18px; background: var(--border2);
    margin-top: -4px;
    border-radius: 2px;
}
.gauge-labels {
    display: flex; justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem; color: var(--muted);
    margin-top: 0.3rem; letter-spacing: 1px;
}

/* ══════════════════════════  SCORE GRID  ══════════════════════════ */
.score-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.6rem; margin-top: 0.8rem; }
.score-pill {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.7rem 0.5rem;
    text-align: center;
}
.score-pill-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.2rem;
    font-weight: 600;
    display: block;
}
.score-pill-key {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem;
    letter-spacing: 2px;
    color: var(--muted);
    text-transform: uppercase;
    margin-top: 0.2rem;
    display: block;
}
.score-pill.pos-pill .score-pill-val { color: var(--pos); }
.score-pill.neg-pill .score-pill-val { color: var(--neg); }
.score-pill.neu-pill .score-pill-val { color: var(--neu); }

/* ══════════════════════════  EXAMPLE BUTTONS  ══════════════════════════ */
.example-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.5rem; }
.ex-btn {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.4rem 0.9rem;
    border-radius: 100px;
    cursor: pointer;
    border: 1px solid var(--border2);
    background: var(--surface);
    color: var(--subtext);
    transition: all 0.2s;
    white-space: nowrap;
}
.ex-btn:hover { border-color: #6366f1aa; color: #a5b4fc; background: #6366f108; }
.ex-btn.pos-ex { border-color: #22c55e44; color: #86efac; background: var(--pos-bg); }
.ex-btn.neg-ex { border-color: #ef444444; color: #fca5a5; background: var(--neg-bg); }
.ex-btn.neu-ex { border-color: #f59e0b44; color: #fcd34d; background: var(--neu-bg); }

/* ══════════════════════════  HISTORY TABLE  ══════════════════════════ */
.hist-row {
    display: flex; align-items: center; gap: 0.8rem;
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 12px; padding: 0.75rem 1rem;
    margin-bottom: 0.4rem; font-size: 0.82rem;
    transition: border-color 0.2s;
}
.hist-row:hover { border-color: var(--border2); }
.hist-emoji { font-size: 1.4rem; flex-shrink: 0; }
.hist-text { flex: 1; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.hist-score { font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; flex-shrink: 0; }
.badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem; letter-spacing: 1px; text-transform: uppercase;
    padding: 0.2rem 0.6rem; border-radius: 100px; flex-shrink: 0;
}
.badge.pos { background: var(--pos-bg); color: var(--pos); border: 1px solid #22c55e44; }
.badge.neg { background: var(--neg-bg); color: var(--neg); border: 1px solid #ef444444; }
.badge.neu { background: var(--neu-bg); color: var(--neu); border: 1px solid #f59e0b44; }

/* ══════════════════════════  STAT PILLS  ══════════════════════════ */
.stat-row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.6rem; margin-bottom: 1rem; }
.stat-pill {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 1rem 0.8rem; text-align: center;
}
.stat-val {
    font-family: 'Bebas Neue', sans-serif; font-size: 2rem;
    line-height: 1; display: block; margin-bottom: 0.1rem;
}
.stat-key {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.58rem; letter-spacing: 2px;
    color: var(--muted); text-transform: uppercase;
}
.stat-pill.pos-stat .stat-val { color: var(--pos); }
.stat-pill.neg-stat .stat-val { color: var(--neg); }
.stat-pill.neu-stat .stat-val { color: var(--neu); }

/* ══════════════════════════  STREAMLIT OVERRIDES  ══════════════════════════ */
.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.65rem 1.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.3px !important;
    width: 100% !important;
    transition: opacity 0.2s, transform 0.15s !important;
    box-shadow: 0 4px 20px #4f46e544 !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
.stTextArea textarea {
    background: var(--bg) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 14px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    line-height: 1.6 !important;
    caret-color: #a5b4fc !important;
}
.stTextArea textarea:focus {
    border-color: #6366f188 !important;
    box-shadow: 0 0 0 3px #6366f122 !important;
}
.stTextArea label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 3px !important;
    color: var(--muted) !important;
    text-transform: uppercase !important;
}
div[data-testid="stCheckbox"] label { color: var(--subtext) !important; font-size: 0.85rem !important; }
hr { border-color: var(--border) !important; }
.stDownloadButton > button {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
}
</style>
""", unsafe_allow_html=True)


# =============================================================================
#  SENTIMENT ENGINE
# =============================================================================

# Instantiate VADER once (it loads its lexicon at construction time)
@st.cache_resource
def get_analyzer():
    """Cache the VADER analyzer so it's only loaded once per session."""
    return SentimentIntensityAnalyzer()

analyzer = get_analyzer()


def classify(compound: float) -> tuple[str, str, str]:
    """
    Return (label, emoji, css_class) based on compound score.
    Thresholds follow the original VADER paper (Hutto & Gilbert, 2014).
    """
    if compound >= 0.05:
        return "Positive", "😊", "pos"
    elif compound <= -0.05:
        return "Negative", "😠", "neg"
    else:
        return "Neutral",  "😐", "neu"


def intensity_label(compound: float) -> tuple[str, str]:
    """Return (intensity_text, intensity_emoji) based on absolute polarity."""
    a = abs(compound)
    if a >= 0.75:   return "Overwhelming",  "🔥"
    elif a >= 0.50: return "Very Strong",    "⚡"
    elif a >= 0.30: return "Strong",         "💪"
    elif a >= 0.10: return "Moderate",       "🌤️"
    else:           return "Mild / Borderline", "🌫️"


def analyze(text: str) -> dict:
    """
    Full analysis pipeline.
    Returns a dict with all scores, labels, and metadata.
    Errors are caught and surfaced gracefully.
    """
    text = text.strip()
    if not text:
        return None  # caller handles empty input

    try:
        # ── VADER scores ────────────────────────────────────────────────────
        scores = analyzer.polarity_scores(text)
        compound = scores["compound"]
        label, emoji, css = classify(compound)
        intensity, int_emoji = intensity_label(compound)

        # ── TextBlob subjectivity (bonus) ────────────────────────────────────
        tb = TextBlob(text)
        subjectivity = tb.sentiment.subjectivity

        if subjectivity >= 0.7:   subj_tag = "🎭 Highly Opinionated"
        elif subjectivity >= 0.4: subj_tag = "🤔 Somewhat Subjective"
        else:                     subj_tag = "📰 Mostly Objective"

        # ── Sentence breakdown ───────────────────────────────────────────────
        sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
        sent_details = []
        for s in sentences:
            sc = analyzer.polarity_scores(s)
            sl, se, scs = classify(sc["compound"])
            sent_details.append({
                "sentence": s,
                "compound": round(sc["compound"], 3),
                "label": sl,
                "emoji": se,
                "css": scs,
            })

        return {
            "label":       label,
            "emoji":       emoji,
            "css":         css,
            "compound":    round(compound, 4),
            "pos":         round(scores["pos"], 3),
            "neg":         round(scores["neg"], 3),
            "neu":         round(scores["neu"], 3),
            "intensity":   intensity,
            "int_emoji":   int_emoji,
            "subjectivity": round(subjectivity, 3),
            "subj_tag":    subj_tag,
            "sentences":   sent_details,
            "word_count":  len(text.split()),
            "char_count":  len(text),
            "timestamp":   datetime.now().strftime("%H:%M:%S"),
        }

    except Exception as e:
        # Graceful error — surface to UI
        st.error(f"⚠️  Analysis failed: {e}")
        return None


# =============================================================================
#  SESSION STATE
# =============================================================================
if "history" not in st.session_state:
    st.session_state.history = []      # list of {text, result} dicts
if "input_text" not in st.session_state:
    st.session_state.input_text = ""


# =============================================================================
#  HERO HEADER
# =============================================================================
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">⚡ NLP · VADER · Real-time Analysis</div>
    <div class="hero-title">SentimentIQ</div>
    <div class="hero-sub">
        Understand the emotion behind any text — instantly.<br>
        Powered by VADER NLP · Works 100% offline.
    </div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
#  EXAMPLE FEEDBACK BUTTONS  (inject text into session state)
# =============================================================================
EXAMPLES = [
    ("😊 I love this product!", "pos-ex"),
    ("⭐ Absolutely amazing!", "pos-ex"),
    ("✅ Works great for me", "pos-ex"),
    ("😠 This is terrible", "neg-ex"),
    ("💔 Worst experience ever", "neg-ex"),
    ("👎 Not worth the price", "neg-ex"),
    ("😐 It's okay I guess", "neu-ex"),
    ("📦 Package arrived today", "neu-ex"),
    ("🤷 Nothing special", "neu-ex"),
]

st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown('<div class="section-label">⚡ Quick Examples — Click to Load</div>', unsafe_allow_html=True)

# Render example buttons (3 per row using columns)
cols = st.columns(9)
for i, (label, cls) in enumerate(EXAMPLES):
    with cols[i]:
        if st.button(label, key=f"ex_{i}"):
            # Strip the leading emoji for cleaner input text
            clean = label.split(" ", 1)[1] if label[0] in "😊⭐✅😠💔👎😐📦🤷" else label
            st.session_state.input_text = clean
            st.rerun()

st.markdown('</div>', unsafe_allow_html=True)


# =============================================================================
#  MAIN LAYOUT  (left = input + result, right = history)
# =============================================================================
left, right = st.columns([1.15, 0.85], gap="large")

# ─────────────────────────────────────────────────────────────────────────────
#  LEFT  — Input & Analysis Result
# ─────────────────────────────────────────────────────────────────────────────
with left:

    # ── Input card ────────────────────────────────────────────────────────────
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">✏️ Your Feedback</div>', unsafe_allow_html=True)

    feedback = st.text_area(
        label="",
        value=st.session_state.input_text,
        placeholder="Type or paste any text — a review, tweet, comment, message…",
        height=160,
        key="feedback_ta",
    )

    # Real-time live toggle
    realtime = st.checkbox("🔴  Live analysis (updates as you type)", value=False)

    col_analyze, col_clear = st.columns([3, 1])
    with col_analyze:
        analyze_clicked = st.button("🔍  Analyze Sentiment", key="analyze_btn")
    with col_clear:
        if st.button("🗑️ Clear", key="clear_btn"):
            st.session_state.history = []
            st.session_state.input_text = ""
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Decide whether to run analysis ───────────────────────────────────────
    should_analyze = analyze_clicked or (realtime and feedback.strip())
    result = None

    if should_analyze and feedback.strip():
        result = analyze(feedback)

        # Save to history (deduplicate consecutive identical inputs)
        if result and (
            not st.session_state.history
            or st.session_state.history[0]["text"] != feedback.strip()
        ):
            st.session_state.history.insert(0, {
                "text":   feedback.strip(),
                "result": result,
            })
            # Keep history at max 50 entries
            st.session_state.history = st.session_state.history[:50]

    elif analyze_clicked and not feedback.strip():
        st.warning("⚠️  Please enter some feedback text first.")

    # ── Render result ─────────────────────────────────────────────────────────
    if result:
        css   = result["css"]
        emoji = result["emoji"]
        label = result["label"]
        comp  = result["compound"]

        # Big result card
        st.markdown(f"""
        <div class="result-card {css}">
            <span class="result-emoji">{emoji}</span>
            <div class="result-label">{label.upper()}</div>
            <div class="result-compound">{comp:+.4f}</div>
            <div class="result-meta">Compound Score &nbsp;·&nbsp; VADER</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Gauge (polarity bar) ──────────────────────────────────────────────
        # Map compound (−1…+1) → fill width (0…50%) from center
        fill_pct = abs(comp) * 50  # max 50% each side
        if css == "neg":
            fill_style = f"width:{fill_pct:.1f}%; right:50%;"
        else:
            fill_style = f"width:{fill_pct:.1f}%; left:50%;"

        st.markdown(f"""
        <div class="glass-card" style="padding:1.2rem 1.4rem;">
            <div class="section-label">📊 Polarity Gauge</div>
            <div class="gauge-wrap">
                <div class="gauge-track">
                    <div class="gauge-fill {css}" style="{fill_style}"></div>
                    <div class="gauge-center"></div>
                </div>
                <div class="gauge-labels">
                    <span>−1.0 Very Negative</span>
                    <span>0 Neutral</span>
                    <span>Very Positive +1.0</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── VADER breakdown pills ─────────────────────────────────────────────
        st.markdown(f"""
        <div class="glass-card" style="padding:1.2rem 1.4rem;">
            <div class="section-label">🔬 VADER Breakdown</div>
            <div class="score-grid">
                <div class="score-pill pos-pill">
                    <span class="score-pill-val">{result['pos']:.3f}</span>
                    <span class="score-pill-key">😊 Positive</span>
                </div>
                <div class="score-pill neg-pill">
                    <span class="score-pill-val">{result['neg']:.3f}</span>
                    <span class="score-pill-key">😠 Negative</span>
                </div>
                <div class="score-pill neu-pill">
                    <span class="score-pill-val">{result['neu']:.3f}</span>
                    <span class="score-pill-key">😐 Neutral</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Intensity + Subjectivity ──────────────────────────────────────────
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="glass-card" style="padding:1rem;text-align:center;">
                <div style="font-size:2.2rem">{result['int_emoji']}</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.6rem;letter-spacing:2px;color:var(--muted);text-transform:uppercase;margin:0.3rem 0">Intensity</div>
                <div style="font-weight:600;color:var(--text);font-size:0.88rem">{result['intensity']}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="glass-card" style="padding:1rem;text-align:center;">
                <div style="font-size:2.2rem">🎭</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.6rem;letter-spacing:2px;color:var(--muted);text-transform:uppercase;margin:0.3rem 0">Subjectivity</div>
                <div style="font-weight:600;color:var(--text);font-size:0.88rem">{result['subj_tag']}</div>
            </div>
            """, unsafe_allow_html=True)

        # ── Sentence breakdown ────────────────────────────────────────────────
        if len(result["sentences"]) > 1:
            with st.expander(f"🔍  Sentence-by-Sentence ({len(result['sentences'])} sentences)", expanded=False):
                for s in result["sentences"]:
                    st.markdown(f"""
                    <div class="hist-row" style="border-radius:10px;margin-bottom:0.4rem;">
                        <span class="hist-emoji">{s['emoji']}</span>
                        <span class="hist-text" style="white-space:normal">{s['sentence']}</span>
                        <span class="badge {s['css']}">{s['label']}</span>
                        <span class="hist-score" style="color:var(--subtext)">{s['compound']:+.3f}</span>
                    </div>
                    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  RIGHT  — History & Stats
# ─────────────────────────────────────────────────────────────────────────────
with right:

    total = len(st.session_state.history)
    pos_n = sum(1 for h in st.session_state.history if h["result"]["label"] == "Positive")
    neg_n = sum(1 for h in st.session_state.history if h["result"]["label"] == "Negative")
    neu_n = sum(1 for h in st.session_state.history if h["result"]["label"] == "Neutral")

    # Summary stats
    st.markdown(f"""
    <div class="section-label">📈 Session Stats — {total} Analyzed</div>
    <div class="stat-row">
        <div class="stat-pill pos-stat">
            <span class="stat-val">{pos_n}</span>
            <span class="stat-key">😊 Pos</span>
        </div>
        <div class="stat-pill neg-stat">
            <span class="stat-val">{neg_n}</span>
            <span class="stat-key">😠 Neg</span>
        </div>
        <div class="stat-pill neu-stat">
            <span class="stat-val">{neu_n}</span>
            <span class="stat-key">😐 Neu</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # History list
    st.markdown('<div class="section-label">🕐 Analysis History</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.markdown("""
        <div style="background:var(--surface);border:1px dashed var(--border2);border-radius:16px;
                    padding:3rem 1.5rem;text-align:center;color:var(--muted);">
            <div style="font-size:2.5rem;margin-bottom:0.8rem">🫙</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;letter-spacing:2px;">
                NO HISTORY YET
            </div>
            <div style="font-size:0.8rem;margin-top:0.5rem;color:var(--muted)">
                Analyze some feedback to see it here
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for entry in st.session_state.history:
            r = entry["result"]
            trunc = entry["text"][:70] + ("…" if len(entry["text"]) > 70 else "")
            st.markdown(f"""
            <div class="hist-row">
                <span class="hist-emoji">{r['emoji']}</span>
                <span class="hist-text" title="{entry['text']}">{trunc}</span>
                <span class="badge {r['css']}">{r['label']}</span>
                <span class="hist-score" style="color:var(--subtext)">{r['compound']:+.3f}</span>
            </div>
            """, unsafe_allow_html=True)

        # ── Export ────────────────────────────────────────────────────────────
        st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)

        rows = []
        for entry in st.session_state.history:
            r = entry["result"]
            rows.append({
                "Feedback":     entry["text"],
                "Sentiment":    r["label"],
                "Emoji":        r["emoji"],
                "Compound":     r["compound"],
                "Positive":     r["pos"],
                "Negative":     r["neg"],
                "Neutral_Score": r["neu"],
                "Intensity":    r["intensity"],
                "Subjectivity": r["subjectivity"],
                "Words":        r["word_count"],
                "Time":         r["timestamp"],
            })
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️  Export History as CSV",
            data=csv_bytes,
            file_name="sentimentiq_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # Average compound for session
        avg = sum(h["result"]["compound"] for h in st.session_state.history) / total
        avg_label, avg_emoji, _ = classify(avg)
        st.markdown(f"""
        <div class="glass-card" style="margin-top:0.8rem;padding:1rem 1.2rem;text-align:center;">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.6rem;letter-spacing:3px;
                        color:var(--muted);text-transform:uppercase;margin-bottom:0.4rem">
                Session Average
            </div>
            <div style="font-size:1.8rem">{avg_emoji}</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:1rem;font-weight:600;
                        color:var(--text)">{avg:+.3f} &nbsp; {avg_label}</div>
        </div>
        """, unsafe_allow_html=True)


# =============================================================================
#  FOOTER
# =============================================================================
st.markdown("<hr style='margin-top:3rem'>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;font-family:'JetBrains Mono',monospace;
            font-size:0.6rem;color:#2a2d40;letter-spacing:3px;padding-bottom:1.5rem;">
    SENTIMENTIQ &nbsp;·&nbsp; VADER NLP + TEXTBLOB &nbsp;·&nbsp; 100% OFFLINE &nbsp;·&nbsp; 😊 😐 😠
</div>
""", unsafe_allow_html=True)
