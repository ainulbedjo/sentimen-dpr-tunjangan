import json
import os

OUT = '/Users/mochammadainulyaqin/Documents/project/fira/skripsi_augmentasi_syafira_optimized.ipynb'

cells = []

def add_md(src: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [src]})

def add_code(src: str):
    parts = src.split('\n')
    source = [line + '\n' for line in parts[:-1]] + ([parts[-1]] if parts else [])
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source})

# ===================== 1. Setup =====================
add_md("# **1. Setup \u0026 Imports**")
add_code("""\
# Install dependencies (quiet)
!pip install -q deep-translator stanza swifter PySastrawi

# Core
import os, re, json, random, time, ast, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# NLP
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import stanza
from deep_translator import GoogleTranslator

# ML
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib

# Config
np.random.seed(42)
random.seed(42)
pd.set_option('max_colwidth', 300)

# Download models once
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
stanza.download('id', quiet=True)
nlp_stanza = stanza.Pipeline('id', processors='tokenize,pos', use_gpu=False)

# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

BASE = ''
os.makedirs(BASE, exist_ok=True)
print("Setup complete.")
""")

# ===================== 2. Globals \u0026 Helpers =====================
add_md("# **2. Global Dictionaries \u0026 Helper Functions**")
add_code("""\
# --- Special term mappings ---
KAMUS_KHUSUS = {
    '17+8': 'tuntutan rakyat dpr',
    '17 + 8': 'tuntutan rakyat dpr',
    '17 +8': 'tuntutan rakyat dpr',
    '17+ 8': 'tuntutan rakyat dpr',
}

# --- Normalization dictionary (manual base) ---
NORMALISASI_DICT = {
    "gw": "saya", "gue": "saya", "lu": "kamu", "lo": "kamu", "bgt": "banget",
    "nggak": "tidak", "ngga": "tidak", "gak": "tidak", "ga": "tidak",
    "udah": "sudah", "udh": "sudah", "blm": "belum", "yg": "yang",
    "dgn": "dengan", "utk": "untuk", "krn": "karena", "karna": "karena",
    "sy": "saya", "km": "kamu", "sdh": "sudah", "jd": "jadi", "tp": "tapi",
    "emg": "memang", "emang": "memang", "dpt": "dapat", "bkn": "bukan",
    "skrg": "sekarang", "trs": "terus", "aja": "saja", "doang": "saja",
    "hrs": "harus", "jgn": "jangan", "sampe": "sampai", "klo": "kalau",
    "klu": "kalau", "org": "orang", "brp": "berapa", "ttg": "tentang",
    "lg": "lagi", "lagi": "lagi", "nih": "ini", "tuh": "itu",
    "beneran": "benar", "bener": "benar", "gimana": "bagaimana",
    "gmn": "bagaimana", "kenapa": "mengapa", "knp": "mengapa",
    "banget": "sangat", "abis": "habis", "bikin": "membuat",
    "nyari": "mencari", "minta": "meminta", "bilang": "berkata",
    "ngomong": "berbicara", "ngerasa": "merasa", "ngeliat": "melihat",
    "nyatain": "menyatakan",
}

# Merge with CSV lexicon if available
slang_path = os.path.join(BASE, 'colloquial-indonesian-lexicon.csv')
if os.path.exists(slang_path):
    data_slang = pd.read_csv(slang_path)
    dict_slang_csv = dict(zip(data_slang['slang'], data_slang['formal']))
    NORMALISASI_DICT = {**dict_slang_csv, **NORMALISASI_DICT}
    print(f"Merged slang CSV. Total entries: {len(NORMALISASI_DICT)}")
else:
    print(f"Warning: {slang_path} not found. Using manual dict only.")

# --- Stemming exceptions ---
EXCEPTION_WORDS = {
    "seneng": "seneng", "setuju": "setuju", "desakan": "desakan",
    "diterlantarkan": "terlantar", "tuntutan": "tuntutan",
    "kecewa": "kecewa", "bangga": "bangga", "sengsara": "sengsara",
    "marah": "marah", "kesal": "kesal", "geram": "geram", "sedih": "sedih",
    "khawatir": "khawatir", "benci": "benci", "suka": "suka", "kagum": "kagum",
    "miskin": "miskin", "abai": "abai", "tolak": "tolak", "dukung": "dukung",
    "rampas": "rampas", "jarah": "jarah", "korupsi": "korupsi",
    "mewah": "mewah", "serakah": "serakah", "rakus": "rakus",
}

# --- Stopwords (preserve negation) ---
STOP_WORDS = set(stopwords.words('indonesian'))
STOP_WORDS.update([
    'yg', 'nya', 'gak', 'ga', 'udah', 'aja', 'dong', 'sih', 'nih', 'loh', 'deh',
    'kah', 'lah', 'pun', 'tuh', 'juga', 'buat', 'sama', 'kayak', 'kaya', 'emang',
    'banget', 'bgt', 'dgn', 'utk', 'yuk', 'wkwk', 'haha', 'hehe', 'tp', 'tapi',
    'krn', 'karna', 'karena', 'jd', 'jadi', 'sdh', 'sudah', 'itu', 'ini', 'ada',
    'yang', 'dengan', 'untuk', 'dari', 'ke', 'di', 'dan', 'atau', 'bisa', 'akan',
    'lebih', 'para', 'agar', 'saat', 'saja', 'kalau', 'seperti', 'namun', 'bahwa',
    'oleh', 'pada', 'hingga', 'setelah', 'bila'
])
KATA_NEGASI = {
    'tidak', 'bukan', 'jangan', 'belum', 'tanpa', 'tak', 'tiada',
    'tidaklah', 'bukanlah', 'janganlah, gak, nggak, ga'
}
STOP_WORDS = STOP_WORDS - KATA_NEGASI

# --- Synonym dictionary ---
dict_path = os.path.join(BASE, 'dict.json')
if os.path.exists(dict_path):
    with open(dict_path, 'r', encoding='utf-8') as f:
        SINONIM_DICT = json.load(f)
else:
    SINONIM_DICT = {}

manual_syn = {
    "wakil rakyat": ["anggota dpr", "dewan rakyat"],
    "anggota dpr": ["wakil rakyat", "legislator"],
    "legislator": ["anggota dpr", "dewan"],
    "gaji": ["upah", "penghasilan"],
    "gaji besar": ["penghasilan tinggi", "gaji tinggi"],
    "fasilitas mewah": ["kemewahan", "fasilitas berlebihan"],
    "makan uang rakyat": ["menguras anggaran", "merugikan rakyat"],
    "duit rakyat": ["uang rakyat", "uang publik"],
    "uang negara": ["anggaran negara", "uang rakyat"],
    "parasit": ["benalu", "beban negara"],
    "beban negara": ["parasit", "penguras anggaran"],
    "nggak masuk akal": ["tidak logis", "tidak wajar"],
    "keterlaluan": ["berlebihan", "tidak pantas"],
    "kebangetan": ["keterlaluan", "parah"],
    "parah": ["kacau", "gila", "tidak masuk akal"],
    "gila": ["tidak masuk akal", "kacau"],
    "kacau": ["berantakan", "tidak teratur"],
    "ngeles": ["mengelak", "berkilah"],
    "sok": ["pura-pura"],
    "malu": ["aib", "memalukan"],
    "kesal": ["jengkel", "sebel"],
    "sebel": ["kesal", "jengkel"],
    "jengkel": ["kesal", "geram"],
    "muak": ["bosan", "jenuh"],
    "capek": ["lelah", "bosan"],
    "demo": ["unjuk rasa", "aksi"],
    "aksi": ["demo", "protes"],
    "teriak rakyat": ["suara rakyat", "aspirasi rakyat"],
    "rumah mewah": ["hunian mewah", "rumah mahal"],
    "rumah dinas": ["hunian dinas", "fasilitas rumah"],
    "tidak perlu": ["tidak penting", "tidak mendesak"],
    "tidak penting": ["tidak perlu", "tidak prioritas"],
    "prioritas": ["kepentingan utama"],
    "jelas salah": ["keliru", "tidak benar"],
    "sudah benar": ["tepat", "sesuai"]
}
SINONIM_DICT.update(manual_syn)

# --- Sastrawi stemmer ---
_stemmer = StemmerFactory().create_stemmer()

print("Globals ready.")
""")

add_code("""\
def remove_emoji(text):
    emoji = re.compile("["
        u"\U0001F600-\U0001F64F"
        u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF"
        u"\U0001F1E0-\U0001F1FF"
        u"\U00002702-\U000027B0"
        u"\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE)
    return emoji.sub(r'', text)

def cleaning(text):
    if not isinstance(text, str):
        return ''
    for k, v in KAMUS_KHUSUS.items():
        text = text.replace(k, v)
    text = remove_emoji(text)
    text = re.sub(r'\bheadline news\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|https\S+|www\S+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def tokenize(text):
    if not isinstance(text, str) or text.strip() == '':
        return []
    return word_tokenize(text)

def normalize(tokens):
    if not isinstance(tokens, list):
        return []
    return [NORMALISASI_DICT.get(w, w) for w in tokens]

def remove_stopwords(tokens):
    if not isinstance(tokens, list):
        return []
    return [w for w in tokens if w not in STOP_WORDS]

def apply_stemming(series_token_lists):
    term_dict = {}
    for tokens in series_token_lists:
        if isinstance(tokens, str):
            try:
                tokens = ast.literal_eval(tokens)
            except:
                continue
        if isinstance(tokens, list):
            for t in tokens:
                if t not in term_dict:
                    term_dict[t] = EXCEPTION_WORDS.get(t, _stemmer.stem(t))
    def _apply(tokens):
        if isinstance(tokens, str):
            try:
                tokens = ast.literal_eval(tokens)
            except:
                return []
        return [term_dict.get(t, t) for t in tokens]
    return series_token_lists.apply(_apply)

def full_pipeline(df, text_col='full_text'):
    df = df.copy()
    df['cleaning'] = df[text_col].apply(cleaning)
    df['case_folding'] = df['cleaning'].str.lower()
    df['tokenisasi'] = df['case_folding'].apply(tokenize)
    df['normalisasi'] = df['tokenisasi'].apply(normalize)
    df['stopword_removal'] = df['normalisasi'].apply(remove_stopwords)
    df['stemming'] = apply_stemming(df['stopword_removal'])
    df['text_final'] = df['stemming'].apply(lambda x: ' '.join(x) if isinstance(x, list) else '')
    return df
""")

add_code("""\
def synonym_replacement_pos(text, prop=0.2, allowed_pos=('NOUN', 'VERB', 'ADJ')):
    doc = nlp_stanza(text)
    words = []
    eligible = []
    for sent in doc.sentences:
        for word in sent.words:
            words.append(word.text)
            wl = word.text.lower()
            if (wl in SINONIM_DICT and word.upos in allowed_pos and
                isinstance(SINONIM_DICT[wl], list) and any(s.strip() for s in SINONIM_DICT[wl])):
                eligible.append(len(words) - 1)
    if not eligible:
        return text
    n = max(1, int(len(words) * prop))
    n = min(n, len(eligible))
    idxs = random.sample(eligible, n)
    new_words = words.copy()
    for i in idxs:
        wl = words[i].lower()
        syns = [s for s in SINONIM_DICT[wl] if s.strip()]
        if syns:
            new_words[i] = random.choice(syns)
    return ' '.join(new_words)

def back_translate(text, src='id', mid='zh-CN'):
    try:
        t1 = GoogleTranslator(source=src, target=mid).translate(text)
        time.sleep(1)
        t2 = GoogleTranslator(source=mid, target=src).translate(t1)
        time.sleep(1)
        return t2
    except Exception as e:
        print(f"Error: {e} - Text: {text[:50]}...")
        return text

def run_experiment(df, text_col, label_col, name, base_path=BASE):
    X_raw = df[text_col].astype(str)
    y_raw = df[label_col]
    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)

    tfidf = TfidfVectorizer(
        max_features=8000, ngram_range=(1, 2), min_df=1, max_df=0.90, sublinear_tf=True
    )
    X_tfidf = tfidf.fit_transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    split_df = pd.DataFrame({
        'Dataset': ['Total', 'Training', 'Testing'],
        'Jumlah Data': [X_tfidf.shape[0], X_train.shape[0], X_test.shape[0]],
        'Persentase': ['100%', '80%', '20%']
    })
    split_df.to_csv(os.path.join(base_path, f'hasil-split-{name}.csv'), index=False, encoding='utf-8-sig')

    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [4, 5, 6, 7, 8, 9],
        'min_samples_split': [2, 3, 4, 5, 6, 7, 8, 9],
        'min_samples_leaf': [2, 3, 4, 5, 6, 7, 8]
    }
    dt = DecisionTreeClassifier(random_state=42, class_weight='balanced')
    gs = GridSearchCV(dt, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)

    best = gs.best_estimator_
    best.fit(X_train, y_train)
    y_pred = best.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1s = f1_score(y_test, y_pred, average='weighted')

    joblib.dump(best, os.path.join(base_path, f'model_{name}.pkl'))
    joblib.dump(tfidf, os.path.join(base_path, f'tfidf_{name}.pkl'))
    joblib.dump(le, os.path.join(base_path, f'label_encoder_{name}.pkl'))

    results_df = pd.DataFrame(gs.cv_results_)
    results_df = results_df[[
        'param_criterion', 'param_max_depth', 'param_min_samples_split',
        'param_min_samples_leaf', 'mean_test_score', 'std_test_score', 'rank_test_score'
    ]].sort_values('rank_test_score')
    results_df.to_csv(os.path.join(base_path, f'hasil-gridsearch-{name}.csv'), index=False, encoding='utf-8-sig')

    eval_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Score': [acc, prec, rec, f1s],
        'Persentase': [f"{acc*100:.2f}%", f"{prec*100:.2f}%", f"{rec*100:.2f}%", f"{f1s*100:.2f}%"]
    })
    eval_df.to_csv(os.path.join(base_path, f'hasil-dt-{name}.csv'), index=False, encoding='utf-8-sig')

    print(f"\n{'='*50}")
    print(f"HASIL EVALUASI - {name.upper()}")
    print(f"{'='*50}")
    print(f"Best params: {gs.best_params_}")
    print(f"Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision: {prec:.4f} ({prec*100:.2f}%)")
    print(f"Recall   : {rec:.4f} ({rec*100:.2f}%)")
    print(f"F1-Score : {f1s:.4f} ({f1s*100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    return {
        'name': name, 'le': le, 'tfidf': tfidf, 'model': best,
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1s,
        'y_test': y_test, 'y_pred': y_pred,
        'cm': confusion_matrix(y_test, y_pred),
        'feature_names': tfidf.get_feature_names_out()
    }
""")

# ===================== 3. Load \u0026 EDA =====================
add_md("# **3. Load Dataset \u0026 EDA**")
add_code("""\
df = pd.read_csv('dataset.csv', encoding='utf-8-sig')
negatif_df = df[df['Labeling'] == 'Negatif']
positif_df = df[df['Labeling'] == 'Positif']
final_df = df.sample(frac=1, random_state=42).reset_index(drop=True)
final_df.to_csv('dataset.csv', index=False, encoding='utf-8-sig')

print("Class distribution:")
print(final_df['Labeling'].value_counts())

# Pie
sentimen_counts = final_df['Labeling'].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(sentimen_counts, labels=sentimen_counts.index,
        autopct=lambda p: '{:.1f}%\n({:.0f})'.format(p, p * sum(sentimen_counts) / 100),
        startangle=140)
plt.legend(sentimen_counts.index, title='Sentimen', loc='center', bbox_to_anchor=(1, 0.5))
plt.title('Diagram Pie Sentimen')
plt.savefig('diagram_sentimen-pie.png')
plt.show()
plt.close()

# Bar
plt.figure(figsize=(8, 6))
sentimen_counts.plot(kind='bar', color='skyblue')
plt.xlabel('Sentimen'); plt.ylabel('Jumlah')
plt.title('Diagram Batang Sentimen'); plt.xticks(rotation=45)
for index, value in enumerate(sentimen_counts):
    plt.text(index, value + 0.1, str(value), ha='center')
plt.savefig('diagram_sentimen-batang.png')
plt.show()
plt.close()

# Length
final_df['text_length'] = final_df['full_text'].astype(str).apply(lambda x: len(x.split()))
plt.figure(figsize=(8, 4))
sns.histplot(final_df['text_length'], bins=20, kde=True)
plt.title('Distribusi Panjang Komentar')
plt.xlabel('Jumlah Kata'); plt.ylabel('Frekuensi')
plt.show()
print(f"Rata-rata panjang komentar: {final_df['text_length'].mean():.2f} kata")

# WordClouds
for label, title in [('positif', 'Positif'), ('negatif', 'Negatif')]:
    txt = " ".join(final_df[final_df['Labeling'].str.lower() == label]['full_text'].dropna())
    if txt.strip():
        wc = WordCloud(width=800, height=400, background_color='white').generate(txt)
        plt.figure(figsize=(10, 5)); plt.imshow(wc, interpolation='bilinear')
        plt.axis('off'); plt.title(f'WordCloud - Komentar {title}'); plt.show()
    else:
        print(f"Tidak ada data {label} untuk divisualisasikan.")
""")

# ===================== 4. Augmentation =====================
add_md("# **4. Text Augmentation**")
add_md("## **4.1 Synonym Replacement (SR)**")
add_code("""\
TARGET_POSITIF = len(negatif_df)
jumlah_positif_awal = len(positif_df)
jumlah_augmentasi = TARGET_POSITIF - jumlah_positif_awal
print(f"Target positif: {TARGET_POSITIF} | Perlu augmentasi: {jumlah_augmentasi}")

ckpt_sr = os.path.join(BASE, 'checkpoint_synonym.csv')
if os.path.exists(ckpt_sr):
    df_ckpt = pd.read_csv(ckpt_sr, encoding='utf-8-sig')
    all_aug = [df_ckpt]
    sudah = len(df_ckpt[df_ckpt['source'] == 'augmented_synonym'])
    print(f"Resume dari checkpoint: {sudah}")
else:
    all_aug = []
    sudah = 0

sisa = jumlah_augmentasi - sudah
BATCH_SIZE = 50

if sisa > 0:
    df_pool = pd.concat([positif_df] * (sisa // len(positif_df) + 2), ignore_index=True)
    df_to_aug = df_pool.sample(n=sisa, random_state=42).reset_index(drop=True)
    batch_buffer = []
    for idx, row in df_to_aug.iterrows():
        prop = random.choice([0.15, 0.2, 0.25, 0.3])
        aug_text = synonym_replacement_pos(row['full_text'], prop=prop)
        batch_buffer.append({
            'full_text': aug_text, 'original_text': row['full_text'],
            'Labeling': row['Labeling'], 'source': 'augmented_synonym'
        })
        if len(batch_buffer) % BATCH_SIZE == 0:
            all_aug.append(pd.DataFrame(batch_buffer))
            batch_buffer = []
            pd.concat(all_aug, ignore_index=True).to_csv(ckpt_sr, index=False, encoding='utf-8-sig')
            print(f"Checkpoint saved: {len(pd.concat(all_aug))}/{jumlah_augmentasi}")
    if batch_buffer:
        all_aug.append(pd.DataFrame(batch_buffer))
        pd.concat(all_aug, ignore_index=True).to_csv(ckpt_sr, index=False, encoding='utf-8-sig')

df_aug_sr = pd.concat(all_aug, ignore_index=True)
df_aug_sr = df_aug_sr[df_aug_sr['source'] == 'augmented_synonym'].head(jumlah_augmentasi)
print(f"Total SR augmented: {len(df_aug_sr)}")

df['original_text'] = df['full_text']
df['source'] = 'original'
df_final_sr = pd.concat([df, df_aug_sr], ignore_index=True)
df_final_sr.to_csv(os.path.join(BASE, 'hasil-synonym_replacement_kelas_positif.csv'),
                   index=False, encoding='utf-8-sig')
print("SR file saved.")
""")

add_md("## **4.2 Back Translation (BT)**")
add_code("""\
ckpt_bt = os.path.join(BASE, 'checkpoint_backtrans.csv')
if os.path.exists(ckpt_bt):
    df_ckpt_bt = pd.read_csv(ckpt_bt, encoding='utf-8-sig')
    all_aug_bt = [df_ckpt_bt]
    sudah_bt = len(df_ckpt_bt[df_ckpt_bt['source'] == 'augmented'])
    print(f"Resume BT dari checkpoint: {sudah_bt}")
else:
    all_aug_bt = []
    sudah_bt = 0

iteration = 100
while sudah_bt < jumlah_augmentasi:
    iteration += 1
    current_batch = min(jumlah_positif_awal, jumlah_augmentasi - sudah_bt)
    batch = positif_df.sample(n=current_batch, random_state=iteration).copy()
    batch['back_translation'] = batch['full_text'].apply(back_translate)
    batch['original_text'] = batch['full_text']
    batch['full_text'] = batch['back_translation']
    batch = batch.drop('back_translation', axis=1)
    batch['source'] = 'augmented'
    all_aug_bt.append(batch)
    sudah_bt = sum(len(b[b['source'] == 'augmented']) for b in all_aug_bt)
    pd.concat(all_aug_bt, ignore_index=True).to_csv(ckpt_bt, index=False, encoding='utf-8-sig')
    print(f"BT checkpoint: {sudah_bt}/{jumlah_augmentasi}")
    if sudah_bt >= jumlah_augmentasi:
        print("Target BT tercapai!")
        break

df_aug_bt = pd.concat(all_aug_bt, ignore_index=True)
df_aug_bt = df_aug_bt[df_aug_bt['source'] == 'augmented'].head(jumlah_augmentasi)
print(f"Total BT augmented: {len(df_aug_bt)}")

df_final_bt = pd.concat([df, df_aug_bt], ignore_index=True)
df_final_bt.to_csv(os.path.join(BASE, 'hasil-back_translation_kelas_positif.csv'),
                   index=False, encoding='utf-8-sig')
print("BT file saved.")
""")

add_md("## **4.3 Combined \u0026 50/50 Mix**")
add_code("""\
df_sr_full = pd.read_csv(os.path.join(BASE, 'hasil-synonym_replacement_kelas_positif.csv'),
                         encoding='utf-8-sig')
df_bt_full = pd.read_csv(os.path.join(BASE, 'hasil-back_translation_kelas_positif.csv'),
                         encoding='utf-8-sig')

df_original = df_sr_full[df_sr_full['source'] == 'original'].copy()
df_sr_aug_only = df_sr_full[df_sr_full['source'] == 'augmented_synonym'].copy()
df_bt_aug_only = df_bt_full[df_bt_full['source'] == 'augmented'].copy()

kolom = ['full_text', 'Labeling', 'source']
df_combined = pd.concat([df_original[kolom], df_sr_aug_only[kolom], df_bt_aug_only[kolom]],
                        ignore_index=True)
df_combined.to_csv(os.path.join(BASE, 'hasil-combined-baru.csv'), index=False, encoding='utf-8-sig')
print(f"Combined: {df_combined['source'].value_counts().to_dict()}")

df_sr_50 = df_sr_aug_only.sample(frac=0.5, random_state=42)
df_bt_50 = df_bt_aug_only.sample(frac=0.5, random_state=42)
df_mix = pd.concat([df_original[kolom], df_sr_50[kolom], df_bt_50[kolom]], ignore_index=True)
df_mix.to_csv(os.path.join(BASE, 'hasil-mix-50-50.csv'), index=False, encoding='utf-8-sig')
print(f"50/50 mix: {df_mix['source'].value_counts().to_dict()}")
""")

# ===================== 5. EDA After Augmentation =====================
add_md("# **5. EDA Setelah Augmentasi**")
add_code("""\
positif_sebelum = len(positif_df)
width = 0.35
x_pos = np.array([0])

# SR bar
fig, ax = plt.subplots(figsize=(6, 6))
ax.bar(x_pos - width/2, [positif_sebelum], width, label='Sebelum SR', color='red')
ax.bar(x_pos + width/2, [len(df_final_sr[df_final_sr['Labeling'] == 'Positif'])],
       width, label='Sesudah SR', color='skyblue')
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            str(int(bar.get_height())), ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_xticks(x_pos); ax.set_xticklabels(['Positif']); ax.legend()
ax.set_title('Distribusi Label Sebelum dan Sesudah SR'); plt.tight_layout()
plt.savefig(os.path.join(BASE, 'diagram_batang_sr.png')); plt.show(); plt.close()

# BT bar
fig, ax = plt.subplots(figsize=(6, 6))
ax.bar(x_pos - width/2, [positif_sebelum], width, label='Sebelum BT', color='red')
ax.bar(x_pos + width/2, [len(df_final_bt[df_final_bt['Labeling'] == 'Positif'])],
       width, label='Sesudah BT', color='skyblue')
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            str(int(bar.get_height())), ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_xticks(x_pos); ax.set_xticklabels(['Positif']); ax.legend()
ax.set_title('Distribusi Label Sebelum dan Sesudah BT'); plt.tight_layout()
plt.savefig(os.path.join(BASE, 'diagram_batang_bt.png')); plt.show(); plt.close()

# Pie composition
sr_pos = len(df_sr_aug_only)
bt_pos = len(df_bt_aug_only)
plt.figure(figsize=(8, 6))
plt.pie([sr_pos, bt_pos], labels=['Synonym Replacement', 'Back Translation'],
        autopct='%1.1f%%', colors=['#FF69B4', '#FFB6C1'], startangle=90,
        wedgeprops={'edgecolor': 'grey', 'linewidth': 1.5})
plt.title('Komposisi Data Augmentasi Positif'); plt.tight_layout()
plt.savefig(os.path.join(BASE, 'diagram_pie_kombinasi.png')); plt.show(); plt.close()
""")

# ===================== 6. Preprocessing =====================
add_md("# **6. Pre-Processing Semua Dataset**")
add_code("""\
datasets = {
    'original': final_df,
    'synonym_replacement': df_final_sr,
    'back_translation': df_final_bt,
    'combined': df_combined,
    'mix_50_50': df_mix,
}

processed = {}
for name, d in datasets.items():
    print(f"\n>>> Preprocessing {name} ...")
    proc = full_pipeline(d, text_col='full_text')
    out_path = os.path.join(BASE, f'hasil-preprocessing-{name}.csv')
    proc.to_csv(out_path, index=False, encoding='utf-8-sig')
    processed[name] = proc
    print(f"Saved {out_path} | shape={proc.shape}")

# Verify important sentiment words
kata_penting = {
    'kecewa': 'Negatif', 'tolak': 'Negatif', 'sengsara': 'Negatif', 'miskin': 'Negatif',
    'abai': 'Negatif', 'serakah': 'Negatif', 'rampas': 'Negatif', 'jarah': 'Negatif',
    'dukung': 'Positif', 'bangga': 'Positif', 'setuju': 'Positif', 'seneng': 'Positif', 'kagum': 'Positif'
}
for name, proc in processed.items():
    print(f"\n--- {name} ---")
    for kata, expected in kata_penting.items():
        jumlah = proc['text_final'].str.contains(r'\b' + kata + r'\b', na=False, regex=True).sum()
        print(f"  {kata:12s} ({expected}) -> {jumlah:4d} docs")
""")

# ===================== 7. Modeling =====================
add_md("# **7. Klasifikasi Decision Tree (5 Pengujian)**")
add_md("## **Pengujian 1: Data Original**")
add_code("res1 = run_experiment(processed['original'], 'text_final', 'Labeling', 'pengujian1')")

add_md("## **Pengujian 2: Combined (SR + BT)**")
add_code("res2 = run_experiment(processed['combined'], 'text_final', 'Labeling', 'pengujian2')")

add_md("## **Pengujian 3: Synonym Replacement**")
add_code("res3 = run_experiment(processed['synonym_replacement'], 'text_final', 'Labeling', 'pengujian3')")

add_md("## **Pengujian 4: Back Translation**")
add_code("res4 = run_experiment(processed['back_translation'], 'text_final', 'Labeling', 'pengujian4')")

add_md("## **Pengujian 5: 50% SR + 50% BT**")
add_code("res5 = run_experiment(processed['mix_50_50'], 'text_final', 'Labeling', 'pengujian5')")

# ===================== 8. Comparison =====================
add_md("# **8. Perbandingan Hasil Evaluasi**")
add_code("""\
results = [res1, res2, res3, res4, res5]
metric_keys = ['accuracy', 'precision', 'recall', 'f1']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

rows = []
for i, label in enumerate(metric_labels):
    key = metric_keys[i]
    row = {
        'Metric': label,
        'P1 (Original)': f"{results[0][key]*100:.2f}%",
        'P2 (Combined)': f"{results[1][key]*100:.2f}%",
        'P3 (SR)': f"{results[2][key]*100:.2f}%",
        'P4 (BT)': f"{results[3][key]*100:.2f}%",
        'P5 (50/50)': f"{results[4][key]*100:.2f}%",
        'Selisih P1 & P2': f"{(results[1][key]-results[0][key])*100:.2f}%",
    }
    rows.append(row)
comp_df = pd.DataFrame(rows)
print("="*70)
print("PERBANDINGAN HASIL EVALUASI DECISION TREE CART")
print("="*70)
print(comp_df.to_string(index=False))
comp_df.to_csv(os.path.join(BASE, 'hasil-perbandingan.csv'), index=False, encoding='utf-8-sig')

# Bar chart comparison
x = np.arange(len(metric_labels))
bar_width = 0.15
fig, ax = plt.subplots(figsize=(15, 8))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
labels = ['P1 Original', 'P2 Combined', 'P3 SR', 'P4 BT', 'P5 50/50']
for i, (r, c, l) in enumerate(zip(results, colors, labels)):
    scores = [r['accuracy'], r['precision'], r['recall'], r['f1']]
    ax.bar(x + (i - 2) * bar_width, scores, bar_width, label=l, color=c)
    for j, s in enumerate(scores):
        ax.text(x[j] + (i - 2) * bar_width, s + 0.005,
                f"{s*100:.2f}%", ha='center', va='bottom', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1.1); ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.set_title('Perbandingan Hasil Evaluasi Decision Tree CART'); plt.tight_layout(); plt.show()

# Confusion matrices side-by-side (P1 vs P2)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax_, r, title, cmap in [
    (axes[0], res1, 'Data Original', 'Blues'),
    (axes[1], res2, 'Data Augmentasi (Combined)', 'Oranges')
]:
    sns.heatmap(r['cm'], annot=True, fmt='d', cmap=cmap,
                xticklabels=r['le'].classes_, yticklabels=r['le'].classes_, ax=ax_)
    ax_.set_title(title); ax_.set_xlabel('Predicted'); ax_.set_ylabel('True')
plt.suptitle('Perbandingan Confusion Matrix', fontsize=14, fontweight='bold')
plt.tight_layout(); plt.show()
""")

add_md("## **Feature Importance Analysis**")
add_code("""\
for r in results:
    fitur = r['tfidf'].get_feature_names_out()
    imp = r['model'].feature_importances_
    idx = np.argsort(imp)[::-1][:15]
    neg_words, pos_words = [], []
    for i in idx:
        if imp[i] > 0:
            vec = r['tfidf'].transform([fitur[i]])
            pred = r['model'].predict(vec)
            hasil = r['le'].inverse_transform(pred)[0]
            (neg_words if hasil == 'Negatif' else pos_words).append(f"{fitur[i]} ({imp[i]:.3f})")
    print(f"{'='*55}")
    print(r['name'].upper())
    print(f"NEGATIF ({len(neg_words)}): {', '.join(neg_words)}")
    print(f"POSITIF ({len(pos_words)}): {', '.join(pos_words)}")
    print()
""")

# ===================== 9. Custom Tree Viz =====================
add_md("# **9. Visualisasi Pohon Keputusan (Optional)**")
add_code("""\
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from sklearn.tree import _tree

r = res2  # change to another result if desired
model = r['model']
le_viz = r['le']
tfidf_viz = r['tfidf']
class_names = list(le_viz.classes_)
feature_names = tfidf_viz.get_feature_names_out().tolist()
tree_ = model.tree_

def weighted_gini(node):
    left = tree_.children_left[node]
    right = tree_.children_right[node]
    if left == _tree.TREE_UNDEFINED:
        return None
    n = tree_.n_node_samples[node]
    n_l = tree_.n_node_samples[left]
    n_r = tree_.n_node_samples[right]
    return (n_l/n)*tree_.impurity[left] + (n_r/n)*tree_.impurity[right]

MAX_DEPTH = 3
NODE_W = 4.0
NODE_H = 1.8
Y_GAP = 3.6

CLASS_COLORS = {
    cls: plt.cm.RdBu_r(i / max(len(class_names)-1, 1))
    for i, cls in enumerate(sorted(class_names))
}

positions = {}
def assign_positions(node, depth, x_left, x_right):
    if depth > MAX_DEPTH:
        return
    x = (x_left + x_right) / 2
    y = -depth * Y_GAP
    positions[node] = (x, y)
    left = tree_.children_left[node]
    right = tree_.children_right[node]
    if left != _tree.TREE_UNDEFINED and depth < MAX_DEPTH:
        mid = (x_left + x_right) / 2
        assign_positions(left, depth+1, x_left, mid)
        assign_positions(right, depth+1, mid, x_right)

total_width = (2 ** MAX_DEPTH) * NODE_W * 1.6
assign_positions(0, 0, 0, total_width)

fig_w = max(28, total_width * 0.55)
fig_h = (MAX_DEPTH + 1) * Y_GAP * 1.15
fig, ax = plt.subplots(figsize=(fig_w, fig_h))
ax.set_aspect('equal')
ax.axis('off')

def draw_edges(node, depth):
    if depth >= MAX_DEPTH or node not in positions:
        return
    left = tree_.children_left[node]
    right = tree_.children_right[node]
    if left == _tree.TREE_UNDEFINED:
        return
    px, py = positions[node]
    for child, label in [(left, 'True'), (right, 'False')]:
        if child in positions:
            cx, cy = positions[child]
            ax.plot([px, cx], [py - NODE_H/2, cy + NODE_H/2], 'k-', lw=1.2, zorder=1)
            mx, my = (px+cx)/2, (py - NODE_H/2 + cy + NODE_H/2)/2
            ax.text(mx, my, label, ha='center', va='center', fontsize=8.5, color='#333',
                    bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none'))
    draw_edges(left, depth+1)
    draw_edges(right, depth+1)

draw_edges(0, 0)

def node_color(node):
    vals = tree_.value[node][0]
    dom_idx = np.argmax(vals)
    purity = vals[dom_idx] / vals.sum()
    alpha = 0.25 + 0.65 * (purity - 0.5) / 0.5
    base = CLASS_COLORS[sorted(class_names)[dom_idx]]
    return (*base[:3], alpha)

def draw_node(node, depth):
    if node not in positions:
        return
    x, y = positions[node]
    left = tree_.children_left[node]
    right = tree_.children_right[node]
    is_leaf = (left == _tree.TREE_UNDEFINED) or (depth == MAX_DEPTH)
    gini = tree_.impurity[node]
    n = tree_.n_node_samples[node]
    dom = class_names[np.argmax(tree_.value[node][0])]
    wg = weighted_gini(node)
    color = node_color(node)
    vals_raw = tree_.value[node][0]
    total = vals_raw.sum()
    val_str = ' | '.join([
        f"{class_names[i]}: {vals_raw[i]/total*100:.1f}%"
        for i in range(len(class_names))
    ])
    fancy = FancyBboxPatch(
        (x - NODE_W/2, y - NODE_H/2), NODE_W, NODE_H,
        boxstyle='round,pad=0.08',
        facecolor=color, edgecolor='#333', linewidth=1.4, zorder=2
    )
    ax.add_patch(fancy)
    lines = [f"Depth : {depth}"]
    if not is_leaf and tree_.feature[node] != _tree.TREE_UNDEFINED:
        feat = feature_names[tree_.feature[node]]
        thr = tree_.threshold[node]
        feat_short = feat if len(feat) <= 22 else feat[:20] + '...'
        lines.append(f"Feature  : {feat_short}")
        lines.append(f"Threshold: {thr:.4f}")
    else:
        lines.append('[ LEAF NODE ]')
    lines.append(f"Gini     : {gini:.4f}")
    if wg is not None and not is_leaf:
        lines.append(f"W. Gini  : {wg:.4f}")
    lines.append(f"Samples  : {n}")
    lines.append(f"Values   : {val_str}")
    lines.append(f"Class    : {dom}")
    ax.text(x, y, '\n'.join(lines),
            ha='center', va='center', fontsize=7.5,
            fontfamily='monospace', zorder=3, linespacing=1.5,
            bbox=dict(boxstyle='round,pad=0.0', fc='none', ec='none'))
    if not is_leaf and left != _tree.TREE_UNDEFINED:
        draw_node(left, depth+1)
        draw_node(right, depth+1)

draw_node(0, 0)

patches = [mpatches.Patch(color=CLASS_COLORS[c], label=c) for c in sorted(class_names)]
ax.legend(handles=patches, title='Kelas Dominan', loc='upper right', fontsize=9, title_fontsize=9, framealpha=0.9)
ax.set_title(
    f"Decision Tree - {r['name'].upper()} | Visualisasi Depth <= 3\n"
    f"Best params: criterion={model.criterion} | max_depth={model.max_depth} | "
    f"min_samples_leaf={model.min_samples_leaf} | min_samples_split={model.min_samples_split}",
    fontsize=12, fontweight='bold', pad=14
)
ax.autoscale_view()
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'visualisasi_tree_final.png'), dpi=180, bbox_inches='tight')
plt.show()
print("Tree visualization saved.")
""")

# ===================== Write Notebook =====================
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "cells": cells
}

with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Optimized notebook written to: {OUT}")
print(f"Total cells: {len(cells)}")
