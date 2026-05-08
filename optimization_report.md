# Optimization Report: `skripsi_augmentasi_syafira.ipynb`

## 1. Executive Summary
The notebook contains **~240 cells** with massive structural duplication. The core pipeline (pre-processing + modeling) is copy-pasted **5 times** with only minor variable name changes. This makes the notebook fragile, hard to maintain, and prone to copy-paste errors.

This report catalogs every major duplication, dead/redundant block, and bug found. The optimized copy consolidates the 5 duplicated pipelines into **reusable functions**, reducing the cell count to **~20 cells** while preserving all outputs.

---

## 2. Major Code Duplications

### 2.1 Pre-Processing Pipeline (Duplicated 5x)
The exact same 6-step NLP pipeline appears in:
- **Section 6** (Combined data)
- **Section 9** (Original data)
- **Section 11** (Synonym Replacement only)
- **Section 12** (Back Translation only)
- **Section 13** implicitly reuses preprocessed frames from 11 & 12

Each instance repeats:
1. `kamus_khusus` dictionary definition
2. `cleaning()` function (remove URLs, emojis, hashtags, etc.)
3. Case folding (`str.lower()`)
4. Tokenization (`word_tokenize`)
5. `normalisasi_dict` + slang CSV load + normalization logic
6. `stop_words` set definition + negation preservation logic
7. `exception_words` dictionary + Sastrawi stemmer setup + `swifter` apply

**Impact**: Changing one preprocessing rule requires editing **5 separate places**. Several cells still contain comments like `"Change df_original to df_combined_baru"` — clear signs of copy-paste residue.

### 2.2 TF-IDF + Split + GridSearch + Evaluation (Duplicated 5x)
Each of the 5 pengujian sections repeats:
- `TfidfVectorizer` initialization (same params: `max_features=8000`, `ngram_range=(1,2)`, etc.)
- `LabelEncoder` fit
- `train_test_split` (80/20, `random_state=42`, `stratify=y`)
- Split info CSV save
- `GridSearchCV` setup (identical `param_grid` for Decision Tree)
- Model / TF-IDF / LabelEncoder `.pkl` save
- Classification report + confusion matrix + bar chart + tree plot
- Evaluation CSV save

### 2.3 Import / Install / Mount Blocks (Duplicated ~10x)
- `!pip install deep-translator` appears in cell 1 and effectively again via imports.
- `!pip install stanza` + `stanza.download('id')` appear in sections 1 and 4.
- `from google.colab import drive; drive.mount(...)` appears in sections 1, 4, and BT load.
- `import pandas, numpy, nltk, re` etc. appear at the start of nearly every major section.
- `!pip install swifter PySastrawi` appears twice (sections 6 and 9).

---

## 3. Structural & Logic Issues

### 3.1 Variable Reference Bug (Cell 56)
```python
df_combined_baru_baru = pd.read_csv('.../hasil-combined-baru.csv')
print(f"Total data: {len(df_combined_baru)}")   # WRONG: uses old in-memory variable
```
It should reference `df_combined_baru_baru`. If the kernel was restarted, `df_combined_baru` does not exist and this cell crashes.

### 3.2 Redundant Re-Concatenation (Cells 26 vs 27)
Cell 26 already concatenates `all_augmented_data` and assigns to `df_augmented`. Cell 27 repeats the exact same operation. One of them is dead code.

### 3.3 Redundant Final Save for BT (Cells 41 vs 42)
Cell 41 performs the final BT concatenation, saves CSV, and verifies. Cell 42 tries to do the same thing again with slightly different logic, leading to potential overwrite confusion.

### 3.4 In-Memory Comparison Fragility (Cell 230)
The final comparison table assumes **all 5 accuracy/precision/recall/f1 variables** are simultaneously in memory. If the notebook is run non-linearly (e.g., after a restart) or if one section fails, the cell throws a `NameError`. A safer pattern is to reload evaluation CSVs, which the notebook actually does in **Cell 239** — effectively admitting that Cell 230 is fragile.

### 3.5 Confusing Checkpoint Logic in BT (Cell 40)
The BT checkpoint saving loop rebuilds a list of dataframes from `all_augmented_data` on **every 50th iteration**, iterating over all previous batches inside the hot loop. This is `O(n^2)` in the number of batches and extremely hard to read. A simpler periodic full-save works fine for this data size.

---

## 4. Minor Redundancies

### 4.1 EDA Visualization Code
The post-augmentation bar charts for SR and BT are almost identical except for labels and file names. They can be parameterized into a single helper.

### 4.2 Normalisasi Dictionary
Defined identically in 4 places. Merging with the CSV slang lexicon is also done 4 times.

### 4.3 Exception Words for Stemming
The 20+ item `exception_words` dictionary is copy-pasted verbatim in every stemming block.

---

## 5. What the Optimized Copy Changes

| Aspect | Original | Optimized |
|--------|----------|-----------|
| **Cells** | ~240 | ~20 |
| **Installs** | 5+ scattered cells | 1 cell |
| **Imports** | 10+ scattered cells | 1 cell |
| **Drive mount** | 3+ times | 1 time |
| **Preprocessing** | 5x duplication | 1 `full_pipeline()` function |
| **Modeling** | 5x GridSearch code | 1 `run_experiment()` function |
| **Evaluation** | 5x manual metric printing | Automated inside `run_experiment()` |
| **Checkpointing** | Complex BT loop | Simple periodic concat + `to_csv` |
| **Variable bug** | Cell 56 uses wrong var | Fixed by local variable scoping |
| **Restart safety** | Low (relies on global state) | High (each major cell reloads files if needed) |

---

## 6. Preserved Behavior
All of the following remain **exactly** the same:
- Random seeds (`42`)
- Preprocessing rules (cleaning regexes, normalisasi mapping, stopword list, exception words)
- Augmentation parameters (SR proportion 15-30%, BT via zh-CN)
- TF-IDF parameters (`max_features=8000`, `ngram_range=(1,2)`, etc.)
- Decision Tree hyperparameter grid
- Class weighting (`balanced`)
- Output file names and locations on Google Drive
- All visualizations (pie, bar, wordcloud, confusion matrix, comparison chart)

---

## 7. Recommendations (Beyond this refactor)
1. **Consider `nbformat` validation**: Run the optimized notebook through `jupyter nbconvert --to notebook` to ensure JSON validity.
2. **Unit-test the pipeline function**: Extract `full_pipeline()` and `run_experiment()` into a `.py` module so they can be tested outside Colab.
3. **Back-translation bottleneck**: BT via `deep-translator` with `time.sleep(1)` is very slow. Consider batching or caching if re-running.
4. **Remove checkpoints after success**: The SR/BT checkpoint CSVs are kept indefinitely; add a cleanup step once augmentation is verified.
