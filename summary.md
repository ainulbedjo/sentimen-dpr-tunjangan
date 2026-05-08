# Summary: `skripsi_augmentasi_syafira.ipynb`

## Overview
This Jupyter notebook is an end-to-end machine learning pipeline for an Indonesian-language sentiment analysis thesis (skripsi). It explores the effect of text augmentation techniques on a highly imbalanced dataset of public comments (likely regarding legislative/DPR issues), using a **Decision Tree (CART)** classifier.

The notebook is written for **Google Colab** and stores intermediate/final results on Google Drive under ``.

---

## Dataset
- **Source**: `dataset.csv` (loaded from local Colab or Drive)
- **Columns**: `full_text` (comment text), `Labeling` (`Positif` / `Negatif`)
- **Imbalance**: The dataset is heavily skewed toward the `Negatif` class. The negative class count is used as the target to balance the positive class (target = 3453 positive samples).

---

## Pipeline Steps

### 1. Import Libraries
Loads core Python libraries for data manipulation (`pandas`, `numpy`), NLP (`nltk`, `stanza`, `Sastrawi`), translation (`deep-translator`), visualization (`matplotlib`, `seaborn`, `wordcloud`), and machine learning (`scikit-learn`).

### 2. Exploratory Data Analysis (EDA)
- Displays class distribution with **pie charts** and **bar charts**.
- Analyzes **comment length distribution**.
- Generates **WordClouds** for positive and negative sentiments to identify dominant terms.

### 3. Text Augmentation
The core experiment: generate synthetic data for the minority (`Positif`) class until it matches the majority class count.

| Technique | Description |
|-----------|-------------|
| **Synonym Replacement (SR)** | Uses **Stanza** POS tagging (Indonesian) to identify nouns, verbs, and adjectives, then replaces ~15-30% of eligible words with synonyms from a custom dictionary (`dict.json` + manual entries). |
| **Back Translation (BT)** | Translates text from **Indonesian → Chinese (zh-CN) → Indonesian** using `GoogleTranslator` (`deep-translator`) to create paraphrased versions. |
| **Combined (SR + BT)** | Merges original data, fully augmented SR data, and fully augmented BT data. |
| **50% SR + 50% BT** | Mixes half of the SR augmented samples with half of the BT augmented samples. |

> **Checkpointing**: Both SR and BT processes save progress every 50 items to CSV checkpoints on Google Drive to prevent data loss during long-running translation/stanza processing.

### 4. Pre-Processing (applied to all data variants)
A comprehensive Indonesian text cleaning pipeline:
1. **Cleaning**: Remove URLs, hashtags, mentions, emojis, numbers, non-ASCII characters, and normalize special terms (e.g., `17+8` → `tuntutan rakyat dpr`).
2. **Case Folding**: Convert all text to lowercase.
3. **Tokenizing**: Split text into tokens using NLTK `word_tokenize`.
4. **Normalisasi**: Convert slang/abbreviations to formal words using the `colloquial-indonesian-lexicon.csv` and a manual dictionary (e.g., `gak` → `tidak`, `udah` → `sudah`).
5. **Stopword Removal**: Remove Indonesian stopwords, but **preserve negation words** (`tidak`, `bukan`, `jangan`, `belum`, etc.) to maintain sentiment polarity.
6. **Stemming**: Use **Sastrawi** stemmer with a strict **exception list** to prevent critical sentiment words from being over-stemmed (e.g., `kecewa`, `bangga`, `korupsi`, `miskin`, `seneng`, `setuju`).

### 5. TF-IDF Vectorization
- Converts pre-processed text into numerical features using `TfidfVectorizer`.
- Parameters: `max_features=8000`, `ngram_range=(1, 2)`, `min_df=1`, `max_df=0.90`.
- Produces a document-term matrix for model training.

### 6. Data Splitting
- **80% Training / 20% Testing**
- **Stratified split** to maintain class proportions in both sets.

### 7. Classification: Decision Tree (CART)
Five separate experiments are conducted and compared:

| Test | Data Used |
|------|-----------|
| **Pengujian 1** | Original data only |
| **Pengujian 2** | Combined (Original + SR + BT) |
| **Pengujian 3** | Original + Synonym Replacement only |
| **Pengujian 4** | Original + Back Translation only |
| **Pengujian 5** | Original + 50% SR + 50% BT |

- **Hyperparameter Tuning**: `GridSearchCV` with 5-fold cross-validation searches over:
  - `criterion`: `['gini', 'entropy']`
  - `max_depth`: `[4, 5, 6, 7, 8, 9]`
  - `min_samples_split`: `[2..9]`
  - `min_samples_leaf`: `[2..8]`
- Uses `class_weight='balanced'` to handle residual imbalance.
- **Outputs**: Best model, TF-IDF vectorizer, and label encoder are saved as `.pkl` files.

### 8. Evaluation & Comparison
- Metrics: **Accuracy, Precision, Recall, F1-Score** (weighted average).
- **Confusion Matrices** and **Decision Tree visualizations** are generated for each test.
- A final comparison table and bar chart visualize performance across all 5 tests.
- An analysis of **top feature importances** per test is performed to see which words most influence the Decision Tree splits.

---

## Expected Goals
1. **Balance the dataset** by augmenting the minority (`Positif`) class to equal the majority (`Negatif`) class count (3,453 each).
2. **Evaluate the impact of text augmentation** on classification performance, specifically measuring whether SR, BT, or a combination improves the Decision Tree model compared to using original imbalanced data.
3. **Identify the best augmentation strategy** (SR only, BT only, full combined, or 50/50 mix) for Indonesian sentiment analysis on political/social commentary text.
4. **Produce reproducible artifacts**: models, vectorizers, evaluation CSVs, and visualizations saved to Google Drive.

---

## Key External Dependencies / Files Expected
- `dataset.csv` (source data)
- `dict.json` (synonym dictionary)
- `colloquial-indonesian-lexicon.csv` (slang normalization lexicon)
- Google Colab environment with access to Google Drive
