import json
import os

NOTEBOOK = 'skripsi_augmentasi_syafira.ipynb'

with open(NOTEBOOK, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# longer strings first to avoid partial replacements
replacements = [
    # base contexts (exact multi-line matches)
    ("base = ''\n\nfor no in [1, 2, 3, 4, 5]:", "base = 'models/'\n\nfor no in [1, 2, 3, 4, 5]:"),
    ("base = ''\n\ndf = pd.read_csv(base + 'hasil-preprocessing.csv'", "base = 'results/'\n\ndf = pd.read_csv(base + 'hasil-preprocessing.csv'"),
    ("base = ''\n\ndf = pd.read_csv(base + 'hasil-preprocessing-data-original.csv'", "base = 'results/'\n\ndf = pd.read_csv(base + 'hasil-preprocessing-data-original.csv'"),

    # Results - longer filenames first
    ("'hasil-preprocessing-data-augmentasi-back-translation.csv'", "'results/hasil-preprocessing-data-augmentasi-back-translation.csv'"),
    ("'hasil-preprocessing-data-synonym-replacement.csv'", "'results/hasil-preprocessing-data-synonym-replacement.csv'"),
    ("'hasil-preprocessing-data-original.csv'", "'results/hasil-preprocessing-data-original.csv'"),
    ("'hasil-tfidf-augmentasi-synonym-replacement.csv'", "'results/hasil-tfidf-augmentasi-synonym-replacement.csv'"),
    ("'hasil-tfidf-augmentasi-back-translation.csv'", "'results/hasil-tfidf-augmentasi-back-translation.csv'"),
    ("'hasil-split-data-augmentasi-synonym-replacement.csv'", "'results/hasil-split-data-augmentasi-synonym-replacement.csv'"),
    ("'hasil-split-data-augmentasi-back-translation.csv'", "'results/hasil-split-data-augmentasi-back-translation.csv'"),
    ("'hasil-gridsearch-augmentasi-synonym-replacement.csv'", "'results/hasil-gridsearch-augmentasi-synonym-replacement.csv'"),
    ("'hasil-gridsearch-augmentasi-back-translation.csv'", "'results/hasil-gridsearch-augmentasi-back-translation.csv'"),
    ("'hasil-gridsearch-pengujian-combination.csv'", "'results/hasil-gridsearch-pengujian-combination.csv'"),
    ("'hasil-synonym_replacement_kelas_positif.csv'", "'results/hasil-synonym_replacement_kelas_positif.csv'"),
    ("'hasil-back_translation_kelas_positif.csv'", "'results/hasil-back_translation_kelas_positif.csv'"),
    ("'hasil-tfidf-augmentasi.csv'", "'results/hasil-tfidf-augmentasi.csv'"),
    ("'hasil-tfidf-original.csv'", "'results/hasil-tfidf-original.csv'"),
    ("'hasil-split-data-augmentasi.csv'", "'results/hasil-split-data-augmentasi.csv'"),
    ("'hasil-split-data-original.csv'", "'results/hasil-split-data-original.csv'"),
    ("'hasil-gridsearch-original.csv'", "'results/hasil-gridsearch-original.csv'"),
    ("'hasil-gridsearch.csv'", "'results/hasil-gridsearch.csv'"),
    ("'hasil-dt-synonym-replacement.csv'", "'results/hasil-dt-synonym-replacement.csv'"),
    ("'hasil-dt-back-translation.csv'", "'results/hasil-dt-back-translation.csv'"),
    ("'hasil-dt-combination.csv'", "'results/hasil-dt-combination.csv'"),
    ("'hasil-dt-original.csv'", "'results/hasil-dt-original.csv'"),
    ("'hasil-decision-tree.csv'", "'results/hasil-decision-tree.csv'"),
    ("'hasil-perbandingan.csv'", "'results/hasil-perbandingan.csv'"),
    ("'hasil-combined-baru.csv'", "'results/hasil-combined-baru.csv'"),
    ("'hasil-preprocessing.csv'", "'results/hasil-preprocessing.csv'"),

    # Models
    ("'model_pengujian5.pkl'", "'models/model_pengujian5.pkl'"),
    ("'model_pengujian4.pkl'", "'models/model_pengujian4.pkl'"),
    ("'model_pengujian3.pkl'", "'models/model_pengujian3.pkl'"),
    ("'model_pengujian2.pkl'", "'models/model_pengujian2.pkl'"),
    ("'model_pengujian1.pkl'", "'models/model_pengujian1.pkl'"),
    ("'tfidf_pengujian5.pkl'", "'models/tfidf_pengujian5.pkl'"),
    ("'tfidf_pengujian4.pkl'", "'models/tfidf_pengujian4.pkl'"),
    ("'tfidf_pengujian3.pkl'", "'models/tfidf_pengujian3.pkl'"),
    ("'tfidf_pengujian2.pkl'", "'models/tfidf_pengujian2.pkl'"),
    ("'tfidf_pengujian1.pkl'", "'models/tfidf_pengujian1.pkl'"),
    ("'label_encoder_pengujian5.pkl'", "'models/label_encoder_pengujian5.pkl'"),
    ("'label_encoder_pengujian4.pkl'", "'models/label_encoder_pengujian4.pkl'"),
    ("'label_encoder_pengujian3.pkl'", "'models/label_encoder_pengujian3.pkl'"),
    ("'label_encoder_pengujian2.pkl'", "'models/label_encoder_pengujian2.pkl'"),
    ("'label_encoder_pengujian1.pkl'", "'models/label_encoder_pengujian1.pkl'"),

    # Diagrams (add .png to the batang one)
    ("'visualisasi_tree_pengujian2_final.png'", "'generated-diagrams/visualisasi_tree_pengujian2_final.png'"),
    ("'diagram_batang_bt_fix.png'", "'generated-diagrams/diagram_batang_bt_fix.png'"),
    ("'diagram_batang_sr_fix.png'", "'generated-diagrams/diagram_batang_sr_fix.png'"),
    ("'diagram_batang_bt_sebelum_sesudah.png'", "'generated-diagrams/diagram_batang_bt_sebelum_sesudah.png'"),
    ("'diagram_batang_sr_sebelum_sesudah.png'", "'generated-diagrams/diagram_batang_sr_sebelum_sesudah.png'"),
    ("'diagram_pie_kombinasi.png'", "'generated-diagrams/diagram_pie_kombinasi.png'"),
    ("'diagram_sentimen-pie.png'", "'generated-diagrams/diagram_sentimen-pie.png'"),
    ("'diagram_sentimen-batang'", "'generated-diagrams/diagram_sentimen-batang.png'"),

    # Checkpoints
    ("'checkpoint_synonym.csv'", "'checkpoints/checkpoint_synonym.csv'"),
    ("'checkpoint_backtrans.csv'", "'checkpoints/checkpoint_backtrans.csv'"),

    # Lexicon / dict
    ("'colloquial-indonesian-lexicon.csv'", "'lexicon/colloquial-indonesian-lexicon.csv'"),
    ("'dict.json'", "'lexicon/dict.json'"),

    # Dataset
    ('"dataset.csv"', '"dataset/dataset.csv"'),
    ("'dataset.csv'", "'dataset/dataset.csv'"),
]

changed = 0
for cell in nb.get('cells', []):
    if cell.get('cell_type') != 'code':
        continue
    source = cell.get('source', [])
    if isinstance(source, list):
        source_str = ''.join(source)
    else:
        source_str = source

    orig = source_str
    for old, new in replacements:
        source_str = source_str.replace(old, new)

    if source_str != orig:
        changed += 1
        if isinstance(cell['source'], list):
            # Normalize back to list of lines
            cell['source'] = source_str.splitlines(keepends=True)
        else:
            cell['source'] = source_str

with open(NOTEBOOK, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Updated {changed} code cells.")
