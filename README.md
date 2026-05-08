# DPR Sentiment Analysis — DPR RI Housing Allowance

A [Streamlit](https://streamlit.io/) web application for classifying tweet sentiments related to the **DPR RI Housing Allowance** issue using the **Decision Tree + TF-IDF** method. The application runs ensemble inference across 5 previously trained test models.

---

## Key Features

- **Real-time Sentiment Prediction**
  Enter tweet text to get a *Positive* or *Negative* prediction based on the majority vote from 5 models.
- **Per-Model Confidence Visualization**
  Displays the confidence percentage (*Negative* vs *Positive*) for each individual model.
- **Ensemble Average Confidence**
  Shows the average confidence across all models in a progress bar format.
- **Sample Predictions Demo**
  Illustrates how each of the 5 models classifies 7 hand-picked example sentences. This is for demonstration only; rigorous evaluation is reported below using the full stratified test split.
- **Custom Dark Theme UI**
  A modern dark interface with custom CSS and hidden default Streamlit navigation bars.

---

## Tech Stack

| Category | Library / Tool |
|----------|----------------|
| Web App | Streamlit |
| Machine Learning | scikit-learn, joblib |
| NLP / Preprocessing | NLTK, Sastrawi (Indonesian Stemmer) |
| Utility | NumPy, regex, JSON |

---

## Important Directory Structure

```
.
├── index.py                  # Streamlit application entry point
├── models/
│   ├── model_pengujian1.pkl  # Decision Tree model
│   ├── tfidf_pengujian1.pkl  # TF-IDF vectorizer
│   ├── label_encoder_pengujian1.pkl
│   └── ... (models 2–5)
├── lexicon/
│   └── dict.json             # Indonesian normalization dictionary
└── README.md
```

---

## How to Run

Ensure Python 3.9+ is installed, then install the required dependencies:

```bash
pip install streamlit scikit-learn numpy joblib nltk Sastrawi
```

Run the application:

```bash
streamlit run index.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Preprocessing Pipeline

1. **Custom Dictionary** — Replaces specific tokens (`17+8`) with their full semantic phrase.
2. **Cleaning** — Removes emojis, mentions, URLs, hashtags, numbers, punctuation, and non-ASCII characters.
3. **Tokenization** — Uses `nltk.word_tokenize`.
4. **Stopword Removal** — Indonesian stopword list (NLTK + custom additions) with **negation word protection** (*tidak, bukan, jangan, belum, tanpa, tak, tiada, tidaklah, bukanlah*).
5. **Normalization** — Maps informal words to standard forms via `lexicon/dict.json`.
6. **Stemming** — Uses the Indonesian stemmer from **Sastrawi**.

---

## Evaluation Results

Models are evaluated on the **20% stratified test split** using weighted Precision, Recall, and F1-Score.

| Metric | Pengujian 1 (Original) | Pengujian 2 (SR) | Pengujian 3 (BT) | Pengujian 4 (SR+BT) | Pengujian 5 (50%SR+50%BT) | Selisih P1 & P4 |
|--------|------------------------|------------------|------------------|---------------------|---------------------------|-----------------|
| Accuracy  | 71.93% | 78.65% | 79.81% | **81.93%** | 77.06% | 10.00% |
| Precision | 76.78% | 79.21% | 80.69% | **82.03%** | 77.81% | 5.25% |
| Recall    | 71.93% | 78.65% | 79.81% | **81.93%** | 77.06% | 10.00% |
| F1-Score  | 73.32% | 78.55% | 79.67% | **81.97%** | 76.91% | 8.65% |

---

## Notes

- Models and vectorizers are saved using `joblib` and loaded via `@st.cache_resource` to avoid reloading on every interaction.
- This application is part of a thesis/research project regarding public opinion sentiment analysis on social media towards DPR RI policies.
