import streamlit as st
import joblib
import numpy as np
import re
import os
import json
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Analisis Sentimen DPR",
    page_icon="🏛️",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg: #0d0f14;
    --surface: #161a23;
    --surface2: #1e2330;
    --border: #2a3045;
    --accent: #4f8ef7;
    --accent2: #7c6af5;
    --neg: #f75050;
    --neg-bg: #1f0e0e;
    --neg-border: #5c1a1a;
    --pos: #4fd17a;
    --pos-bg: #0c1f14;
    --pos-border: #1a5c32;
    --text: #e8ecf4;
    --text-muted: #6b7699;
    --text-dim: #9aa3bf;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp { background-color: var(--bg); }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 720px; }

.hero {
    text-align: center;
    padding: 2.5rem 1rem 2rem;
    margin-bottom: 1.5rem;
}
.hero-badge {
    display: inline-block;
    background: linear-gradient(135deg, #1e2a4a, #1a2035);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.3rem 1rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 1.2rem;
}
.hero h1 {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #e8ecf4 0%, #7c8db5 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.2;
    margin-bottom: 0.6rem;
}
.hero p {
    color: var(--text-muted);
    font-size: 0.92rem;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.6;
}

.stTextArea textarea {
    background-color: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 1rem !important;
    resize: vertical !important;
    transition: border-color 0.2s;
}
.stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(79, 142, 247, 0.12) !important;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    margin-top: 0.5rem;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(79, 142, 247, 0.3) !important;
}

.result-card {
    border-radius: 16px;
    padding: 2rem;
    margin-top: 1.5rem;
    text-align: center;
    animation: fadeUp 0.4s ease;
}
.result-card.negatif {
    background: var(--neg-bg);
    border: 1px solid var(--neg-border);
}
.result-card.positif {
    background: var(--pos-bg);
    border: 1px solid var(--pos-border);
}
.result-emoji { font-size: 2.8rem; margin-bottom: 0.6rem; }
.result-label {
    font-size: 1.8rem;
    font-weight: 800;
    margin-bottom: 0.3rem;
}
.result-card.negatif .result-label { color: var(--neg); }
.result-card.positif .result-label { color: var(--pos); }
.result-desc {
    font-size: 0.85rem;
    color: var(--text-muted);
    margin-top: 0.4rem;
}

.conf-section {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    margin-top: 1rem;
}
.conf-title {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    margin-bottom: 1.2rem;
}
.conf-row { margin-bottom: 1rem; }
.conf-row-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.4rem;
}
.conf-name {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--text-dim);
}
.conf-pct {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem;
    font-weight: 600;
}
.conf-bar-bg {
    background: var(--surface2);
    border-radius: 999px;
    height: 8px;
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
}

.info-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    font-size: 0.83rem;
    color: var(--text-dim);
    line-height: 1.6;
    margin-top: 1rem;
}

/* FIX: model grid is now rendered as a standalone block */
.model-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 1rem;
    margin-top: 0;
}
.model-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.2rem;
    animation: fadeUp 0.4s ease;
}
.model-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.8rem;
}
.model-name {
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text);
}
.model-badge {
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.model-badge.negatif {
    background: var(--neg-bg);
    color: var(--neg);
    border: 1px solid var(--neg-border);
}
.model-badge.positif {
    background: var(--pos-bg);
    color: var(--pos);
    border: 1px solid var(--pos-border);
}
.model-bar-row {
    margin-bottom: 0.6rem;
}
.model-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: var(--text-dim);
    margin-bottom: 0.25rem;
}
.model-bar-bg {
    background: var(--bg);
    border-radius: 999px;
    height: 6px;
    overflow: hidden;
}
.model-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
}

/* Section wrapper used for tiap-model and rata-rata */
.section-wrap {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    margin-top: 1rem;
}
.section-title {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    margin-bottom: 1.2rem;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)

# ── Load model & preprocessing tools ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_all():
    base = os.path.join(BASE_DIR, 'models')
    all_models = {}
    for i in range(1, 6):  # Changed from range(2, 6) to range(1, 6)
        name = f'pengujian{i}'
        model = joblib.load(os.path.join(base, f'model_{name}.pkl'))
        tfidf = joblib.load(os.path.join(base, f'tfidf_{name}.pkl'))
        le    = joblib.load(os.path.join(base, f'label_encoder_{name}.pkl'))
        all_models[f'Pengujian {i}'] = (model, tfidf, le)

    with open(os.path.join(BASE_DIR, 'lexicon/dict.json'), 'r', encoding='utf-8') as f:
        norm_dict = json.load(f)

    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

    factory = StemmerFactory()
    stemmer = factory.create_stemmer()

    stop_words = set(stopwords.words('indonesian'))
    stop_words.update([
        'yg','nya','gak','ga','udah','aja','dong','sih','nih','loh','deh',
        'kah','lah','pun','tuh','juga','buat','sama','kayak','kaya','emang',
        'banget','bgt','dgn','utk','yuk','wkwk','haha','hehe','tp','tapi',
        'krn','karna','karena','jd','jadi','sdh','sudah','itu','ini','ada',
        'yang','dengan','untuk','dari','ke','di','dan','atau','bisa','akan',
        'lebih','para','agar','saat','saja','kalau','seperti','namun','bahwa',
        'oleh','pada','hingga','setelah','bila'
    ])
    kata_negasi = {'tidak','bukan','jangan','belum','tanpa','tak','tiada','tidaklah','bukanlah'}
    stop_words = stop_words - kata_negasi

    return all_models, norm_dict, stemmer, stop_words

all_models, norm_dict, stemmer, stop_words = load_all()

# ── Preprocessing ─────────────────────────────────────────────────────────────
kamus_khusus = {
    '17+8': 'tuntutan rakyat dpr',
    '17 + 8': 'tuntutan rakyat dpr',
    '17 +8': 'tuntutan rakyat dpr',
    '17+ 8': 'tuntutan rakyat dpr',
}

TEST_SAMPLES = [
    ("dukung demo rakyat yang menuntut keadilan tunjangan DPR", "Positif"),
    ("tuntutan 17+8 bukan soal siapa yang menang tapi tentang membangun preseden bahwa rakyat tidak bisa terus dibungkam", "Positif"),
    ("yusril meyakini parlemen akan memberikan respons yang positif pula terhadap tuntutan rakyat", "Positif"),
    ("siapapun yg masih percaya perubahan bisa datang dari bawah harusnya dukung tuntutan 17+8 ini", "Positif"),
    ("tuntutan rakyat soal tunjangan DPR tidak pernah didengar", "Negatif"),
    ("tuntutan 17+8 yang tidak disertai rencana implementasi hanya akan jadi teriakan kosong di udara", "Negatif"),
    ("agustus bisa aja membuat judulmasih byk tuntutan lain blm dimasukan", "Negatif"),
]

def remove_emoji(text):
    return re.compile("["
                      u"\U0001F600-\U0001F64F"
                      u"\U0001F300-\U0001F5FF"
                      u"\U0001F680-\U0001F6FF"
                      u"\U0001F1E0-\U0001F1FF"
                      u"\U00002702-\U000027B0"
                      u"\U000024C2-\U0001F251"
                      "]+", flags=re.UNICODE).sub(r'', text)

def preprocess(text):
    if not isinstance(text, str): return ''
    for k, v in kamus_khusus.items(): text = text.replace(k, v)
    text = remove_emoji(text)
    text = re.sub(r'@\w+|http\S+|https\S+|www\S+|#\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    result = []
    for w in tokens:
        rep = norm_dict.get(w, w)
        result.append(rep[0] if isinstance(rep, list) else rep)
    tokens = [stemmer.stem(w) for w in result]
    return ' '.join(tokens)

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">🏛️ NLP · Skripsi · DPR RI</div>
    <h1>Analisis Sentimen<br>Tunjangan Rumah DPR</h1>
    <p>Klasifikasi sentimen tweet menggunakan Decision Tree + TF-IDF.<br>
    Masukkan teks untuk memprediksi sentimen Positif atau Negatif.</p>
</div>
""", unsafe_allow_html=True)

text_input = st.text_area(
    "Masukkan teks tweet",
    placeholder="Contoh: rakyat mendukung tuntutan 17+8 kepada DPR...",
    height=130,
    label_visibility="collapsed",
)

c1, c2 = st.columns([4, 1])
with c1:
    predict_btn = st.button("🔍  Prediksi Sentimen", use_container_width=True)
with c2:
    auto_test_btn = st.button("🧪 Auto Test", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if predict_btn:
    if not text_input.strip():
        st.warning("Masukkan teks terlebih dahulu.")
    else:
        clean = preprocess(text_input)
        results = []

        for name, (model, tfidf, le) in all_models.items():
            vec = tfidf.transform([clean])
            pred = model.predict(vec)[0]
            label = le.inverse_transform([pred])[0]

            if hasattr(model, 'predict_proba'):
                proba   = model.predict_proba(vec)[0]
                classes = le.inverse_transform(np.arange(len(proba)))
                conf    = {c: float(p) for c, p in zip(classes, proba)}
            else:
                conf = {label: 1.0}

            results.append({
                'name': name,
                'label': label,
                'conf': conf
            })

        # ── Overall consensus (majority vote) ──
        labels = [r['label'] for r in results]
        overall = max(set(labels), key=labels.count)

        is_neg     = overall == 'Negatif'
        emoji      = "😡" if is_neg else "😊"
        card_class = "negatif" if is_neg else "positif"
        desc       = "Mayoritas model mengidentifikasi sentimen negatif terhadap topik." if is_neg \
                     else "Mayoritas model mengidentifikasi sentimen positif terhadap topik."

        st.markdown(f"""
        <div class="result-card {card_class}">
            <div class="result-emoji">{emoji}</div>
            <div class="result-label">Sentimen {overall}</div>
            <div class="result-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Per-model scores ──
        cards_html = ""
        for r in results:
            name    = r['name']
            label   = r['label']
            neg_pct = r['conf'].get('Negatif', 0) * 100
            pos_pct = r['conf'].get('Positif', 0) * 100
            badge_cls = "negatif" if label == 'Negatif' else "positif"

            cards_html += f"""
            <div class="model-card">
                <div class="model-card-header">
                    <span class="model-name">{name}</span>
                    <span class="model-badge {badge_cls}">{label}</span>
                </div>
                <div class="model-bar-row">
                    <div class="model-bar-label">
                        <span>Negatif</span>
                        <span style="color:#f75050">{neg_pct:.1f}%</span>
                    </div>
                    <div class="model-bar-bg">
                        <div class="model-bar-fill" style="width:{neg_pct}%;background:linear-gradient(90deg,#f75050,#c43030)"></div>
                    </div>
                </div>
                <div class="model-bar-row">
                    <div class="model-bar-label">
                        <span>Positif</span>
                        <span style="color:#4fd17a">{pos_pct:.1f}%</span>
                    </div>
                    <div class="model-bar-bg">
                        <div class="model-bar-fill" style="width:{pos_pct}%;background:linear-gradient(90deg,#4fd17a,#2da857)"></div>
                    </div>
                </div>
            </div>
            """

        cards = f"""
        <div class="section-wrap">
            <div class="section-title">📊 Hasil Tiap Model</div>
            <div class="model-grid">
                {cards_html}
            </div>
        </div>
        """
        st.html(cards)

        # ── Aggregated confidence (average across models) ──
        avg_neg = sum(r['conf'].get('Negatif', 0) for r in results) / len(results) * 100
        avg_pos = sum(r['conf'].get('Positif', 0) for r in results) / len(results) * 100

        st.html(f"""
        <div class="section-wrap">
            <div class="section-title">📈 Rata-Rata Confidence</div>
            <div class="conf-row">
                <div class="conf-row-header">
                    <span class="conf-name">😡 Negatif</span>
                    <span class="conf-pct" style="color:#f75050">{avg_neg:.1f}%</span>
                </div>
                <div class="conf-bar-bg">
                    <div class="conf-bar-fill" style="width:{avg_neg}%;background:linear-gradient(90deg,#f75050,#c43030)"></div>
                </div>
            </div>
            <div class="conf-row">
                <div class="conf-row-header">
                    <span class="conf-name">😊 Positif</span>
                    <span class="conf-pct" style="color:#4fd17a">{avg_pos:.1f}%</span>
                </div>
                <div class="conf-bar-bg">
                    <div class="conf-bar-fill" style="width:{avg_pos}%;background:linear-gradient(90deg,#4fd17a,#2da857)"></div>
                </div>
            </div>
        </div>
        """)

        st.markdown(f"""
        <div class="info-box">
        ℹ️ <strong>Teks setelah preprocessing:</strong><br>
        <code style="font-family:'JetBrains Mono',monospace;font-size:0.82rem;color:#9aa3bf">{clean if clean else '(kosong setelah cleaning)'}</code>
        </div>
        """, unsafe_allow_html=True)

elif auto_test_btn:
    model_scores = {name: {"correct": 0, "total": len(TEST_SAMPLES)} for name in all_models}
    detail_rows = []

    for text, true_label in TEST_SAMPLES:
        clean = preprocess(text)
        row_preds = {"Teks": text, "Label Benar": true_label}
        for name, (model, tfidf, le) in all_models.items():
            vec = tfidf.transform([clean])
            pred = model.predict(vec)[0]
            pred_label = le.inverse_transform([pred])[0]
            row_preds[name] = pred_label
            if pred_label.lower() == true_label.lower():
                model_scores[name]["correct"] += 1
        detail_rows.append(row_preds)

    model_cards_html = ""
    for name, scores in model_scores.items():
        acc = scores["correct"] / scores["total"] * 100
        model_cards_html += f"""
        <div class="model-card">
            <div class="model-card-header">
                <span class="model-name">{name}</span>
                <span class="model-badge positif">{acc:.1f}%</span>
            </div>
            <div class="model-bar-row">
                <div class="model-bar-label">
                    <span>Benar</span>
                    <span style="color:#4fd17a">{scores["correct"]}/{scores["total"]}</span>
                </div>
                <div class="model-bar-bg">
                    <div class="model-bar-fill" style="width:{acc}%;background:linear-gradient(90deg,#4fd17a,#2da857)"></div>
                </div>
            </div>
        </div>
        """

    avg_acc = sum(s["correct"] / s["total"] for s in model_scores.values()) / len(model_scores) * 100

    st.html(f"""
    <div class="section-wrap">
        <div class="section-title">🧪 Hasil Auto Test</div>
        <div style="text-align:center;margin-bottom:1.5rem;">
            <div style="font-size:2.5rem;font-weight:800;background:linear-gradient(135deg, #4f8ef7, #7c6af5);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">{avg_acc:.1f}%</div>
            <div style="color:#6b7699;font-size:0.9rem;">Rata-rata Akurasi Semua Model</div>
        </div>
        <div class="model-grid">
            {model_cards_html}
        </div>
    </div>
    """)

    table_html = '<div class="section-wrap"><div class="section-title">📋 Detail Per Sampel</div><div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;font-size:0.82rem;">'
    table_html += '<thead><tr style="border-bottom:1px solid #2a3045;">'
    table_html += '<th style="text-align:left;padding:0.6rem;color:#9aa3bf;">Teks</th>'
    table_html += '<th style="text-align:center;padding:0.6rem;color:#9aa3bf;">Benar</th>'
    for name in all_models:
        table_html += f'<th style="text-align:center;padding:0.6rem;color:#9aa3bf;">{name}</th>'
    table_html += '</tr></thead><tbody>'

    for row in detail_rows:
        table_html += '<tr style="border-bottom:1px solid #2a3045;">'
        table_html += f'<td style="padding:0.6rem;color:#e8ecf4;max-width:300px;word-wrap:break-word;">{row["Teks"]}</td>'
        table_html += f'<td style="padding:0.6rem;text-align:center;font-weight:700;">{row["Label Benar"]}</td>'
        for name in all_models:
            pred = row[name]
            color = "#4fd17a" if pred.lower() == row["Label Benar"].lower() else "#f75050"
            table_html += f'<td style="padding:0.6rem;text-align:center;color:{color};font-weight:600;">{pred}</td>'
        table_html += '</tr>'
    table_html += '</tbody></table></div></div>'

    st.html(table_html)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:3rem;color:#3a4260;font-size:0.78rem;">
    Analisis Sentimen · Decision Tree + TF-IDF · Bahasa Indonesia
</div>
""", unsafe_allow_html=True)