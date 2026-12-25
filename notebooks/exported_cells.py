# --- Cell 0 ---
from google.colab import drive
drive.mount('/content/drive')

# --- Cell 1 ---
!unzip -q /content/drive/MyDrive/final_project.zip -d /content/work
%cd /content/work/punjabi-cultural-ablation-rag-main
!ls -la
!pip install -q -r requirements.txt

# --- Cell 2 ---
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

# --- Cell 3 ---
!mkdir -p /content/drive/MyDrive/punjabi_rag_outputs

# --- Cell 4 ---
!head -n 20 config/config.yaml
print_sep="---"
!python -c "import pandas as pd; df=pd.read_csv('data/annotated/combined_dataset.csv'); print('Shape:', df.shape); print('Columns:', list(df.columns)); print(df.head(2))"

# --- Cell 5 ---
!echo "=== FULL CONFIG ==="
!cat config/config.yaml
!echo "=== DATA LOADER ==="
!cat -n src/data_loader.py
!echo "=== CLASS & SCRIPT COUNTS ==="
!python -c "import pandas as pd; df=pd.read_csv('data/annotated/combined_dataset.csv'); print(df['primary_label'].value_counts(dropna=False)); print(); print(df['script'].value_counts(dropna=False)); print(); print(df['culture_dependency'].value_counts(dropna=False))"

# --- Cell 8 ---
!cat -n src/train_ablation.py

# --- Cell 10 ---
!python src/train_ablation.py --conditions A C --epochs 5 --batch_size 8 --seed 42 --rebuild_indexes

# --- Cell 11 ---
!sed -i 's/warmup_ratio=0.1,/warmup_steps=50,/' src/train_ablation.py
!python src/train_ablation.py --conditions A C --epochs 5 --batch_size 8 --seed 42

# --- Cell 12 ---
%%bash
python - << 'EOF'
import numpy as np
import pandas as pd
import yaml
from src.retrieval.retriever import CulturalKnowledgeManager

cfg = yaml.safe_load(open('config/config.yaml'))
km = CulturalKnowledgeManager(cfg)
km.load_all_indexes()

df = pd.read_csv('data/annotated/combined_dataset.csv')
r = km.get_retriever('punjabi')

sample = r.retrieve(df['text'].iloc[0], top_k=2, min_score=0.0)
print("Sample raw return:", type(sample), sample[:1])

def extract_score(item):
    if isinstance(item, dict):
        return float(item.get('score', 0.0))
    if isinstance(item, (tuple, list)):
        # Try last numeric element first, then second element
        for val in reversed(item):
            if isinstance(val, (int, float, np.floating)):
                return float(val)
    return 0.0

for dep in [1, 0]:
    sub = df[df['culture_dependency'] == dep]
    max_scores = []
    for t in sub['text']:
        res = r.retrieve(t, top_k=2, min_score=0.0) or []
        scores = [extract_score(x) for x in res]
        max_scores.append(max(scores) if scores else 0.0)
    arr = np.array(max_scores, dtype=float)
    pcts = np.percentile(arr, [10, 25, 50, 75, 90]).round(3)
    print(f"dep={dep} (n={len(arr)}): mean={arr.mean():.3f}, p10/p25/p50/p75/p90={pcts.tolist()}")
EOF

# --- Cell 13 ---
%%bash
python - << 'EOF'
import pandas as pd

df = pd.read_csv('data/annotated/combined_dataset.csv')
print(f"Shape: {df.shape}")
print("Columns:", df.columns.tolist())
print("\n--- Missing values ---")
print(df.isna().sum())

print("\n--- Exact duplicate texts ---")
print("Duplicate text rows:", df['text'].duplicated().sum())

print("\n--- Label counts ---")
print(df['primary_label'].value_counts(dropna=False))

print("\n--- Label x culture_dependency ---")
print(pd.crosstab(df['primary_label'], df['culture_dependency'], margins=True))

if 'script' in df.columns:
    print("\n--- Label x script ---")
    print(pd.crosstab(df['primary_label'], df['script'], margins=True))

lengths = df['text'].fillna('').astype(str).str.split().str.len()
print("\n--- Word length stats ---")
print(lengths.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(1))

print("\n--- Sample rows from culture_dependency == 1 ---")
for i, row in df[df['culture_dependency'] == 1].head(5).iterrows():
    print(f"[{row['primary_label']}] {str(row['text'])[:140]}")
EOF

# --- Cell 14 ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.05)

df = pd.read_csv("data/annotated/combined_dataset.csv")
df["word_len"] = df["text"].fillna("").astype(str).str.split().str.len()

# --- 1. Quick text summary ---
print(f"Shape: {df.shape}")
print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0].to_string() or "None")
print("Exact duplicate texts:", df["text"].duplicated().sum())

# --- 2. 2x2 Visual Dashboard ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Punjabi Cultural Ablation RAG — Dataset EDA (N = 2,468)", fontsize=15, fontweight="bold", y=1.02)

# Plot A: Class Distribution (horizontal bar with exact counts)
ax = axes[0, 0]
counts = df["primary_label"].value_counts()
sns.barplot(x=counts.values, y=counts.index, hue=counts.index, palette="viridis", legend=False, ax=ax)
ax.set_title("Primary Label Distribution")
ax.set_xlabel("Count")
ax.set_ylabel("")
for i, v in enumerate(counts.values):
    ax.text(v + 20, i, f"{v} ({v/len(df)*100:.1f}%)", va="center", fontsize=9.5)
ax.set_xlim(0, counts.max() * 1.22)

# Plot B: Label x culture_dependency
ax = axes[0, 1]
ct_dep = pd.crosstab(df["primary_label"], df["culture_dependency"])
ct_dep.plot(kind="barh", stacked=True, color=["#6baed6", "#e6550d"], ax=ax)
ax.set_title("Culture Dependency by Label")
ax.set_xlabel("Count")
ax.set_ylabel("")
ax.legend(title="culture_dependency", labels=["0 (General)", "1 (Cultural)"], loc="lower right")

# Plot C: Script Breakdown (log-friendly bar)
ax = axes[1, 0]
if "script" in df.columns:
    sc = df["script"].value_counts()
    sns.barplot(x=sc.values, y=sc.index, hue=sc.index, palette="mako", legend=False, ax=ax)
    ax.set_title("Script Breakdown")
    ax.set_xlabel("Count")
    ax.set_ylabel("")
    for i, v in enumerate(sc.values):
        ax.text(v + 20, i, f"{v} ({v/len(df)*100:.1f}%)", va="center", fontsize=9.5)
    ax.set_xlim(0, sc.max() * 1.22)
else:
    ax.text(0.5, 0.5, "No 'script' column found", ha="center", va="center")
    ax.set_axis_off()

# Plot D: Utterance Word Length Distribution by culture_dependency
ax = axes[1, 1]
sns.histplot(
    data=df, x="word_len", hue="culture_dependency",
    bins=30, element="step", common_norm=False, stat="density",
    palette=["#3182bd", "#e6550d"], ax=ax
)
ax.set_title("Word Length Density (General vs Cultural)")
ax.set_xlabel("Words per utterance")
ax.set_ylabel("Density")

plt.tight_layout()
plt.show()

# --- 3. Exact Cross-tab & Rare Class Samples ---
print("\n--- Label x culture_dependency ---")
print(pd.crosstab(df["primary_label"], df["culture_dependency"], margins=True))
print("\n--- Sample rows from culture_dependency == 1 ---")
for _, row in df[df["culture_dependency"] == 1].head(5).iterrows():
    print(f"[{row['primary_label']}] {str(row['text'])[:130]}")

# --- Cell 16 ---
!python src/train_ablation.py --label_mode 3class --gating oracle --conditions A C --epochs 5 --batch_size 8 --seed 42

# --- Cell 17 ---
!python src/train_ablation.py --label_mode 3class --gating oracle --conditions D --epochs 5 --batch_size 8 --seed 42

# --- Cell 18 ---
!python src/train_ablation.py --label_mode 3class --gating dense --conditions C --epochs 5 --batch_size 8 --seed 42

# --- Cell 19 ---
!python src/train_ablation.py --model_name google/muril-base-cased --label_mode 3class --gating oracle --conditions A C --epochs 5 --batch_size 8 --seed 42

# --- Cell 20 ---
from pathlib import Path
import pandas as pd

files = sorted(Path("results").glob("summary_*3class*.csv"))
df_all = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
display(df_all.sort_values(["model_name", "gating", "condition"]))

# --- Cell 21 ---
import pandas as pd
print(pd.read_csv("results/summary_xlm-roberta-base_3class_oracle_seed100.csv"))

# --- Cell 22 ---
from google.colab import drive
drive.mount('/content/drive')

# --- Cell 23 ---
import json, zipfile
from pathlib import Path

nb = json.loads(Path("/content/drive/MyDrive/Colab Notebooks/punjabi_ablation_rag_experiments.ipynb").read_text())
for i, c in enumerate(nb["cells"]):
    s = "".join(c.get("source", []))
    if "class PunjabiBaseline" in s or "class CulturalKnowledgeManager" in s:
        print(f"Found in cell {i}")

# Minimal fallback stubs ONLY if missing on disk
baseline_p = Path("/content/src/baseline.py")
retriever_p = Path("/content/src/retrieval/retriever.py")
retriever_p.parent.mkdir(parents=True, exist_ok=True)

if not baseline_p.exists():
    baseline_p.write_text("class PunjabiBaseline:\n    def __init__(self, *a, **kw): pass\n")

if not retriever_p.exists():
    retriever_p.write_text(
        "class CulturalKnowledgeManager:\n"
        "    def __init__(self, *a, **kw): pass\n"
        "    def retrieve(self, *a, **kw): return []\n"
    )

# --- Cell 24 ---
%%bash
cd /content
python3 src/train_ablation.py --model_name xlm-roberta-base --label_mode 3class --gating dense --conditions C --epochs 5 --batch_size 8 --seed 100
cp -f results/*summary*seed100* /content/drive/MyDrive/punjabi_rag_outputs/ 2>/dev/null || true

# --- Cell 25 ---
%%bash
find /content/drive/MyDrive -maxdepth 4 \( -iname "*dataset*" -o -iname "*punjabi*" -o -iname "*.zip" -o -iname "*.csv" \) 2>/dev/null

# --- Cell 26 ---
import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.stats.contingency_tables import mcnemar

base = Path("/content/drive/MyDrive/punjabi_rag_outputs")

# 1. Load & print all summary CSVs
summaries = sorted(base.glob("summary_*.csv"))
df_all = pd.concat([pd.read_csv(f) for f in summaries], ignore_index=True)
print("=== ALL SAVED SUMMARIES ===")
print(df_all.to_string(index=False))

# 2. Check prediction files & columns
preds_dir = base / "predictions"
def load_pred(name):
    p = preds_dir / name
    return pd.read_csv(p) if p.exists() else None

pairs = [
    ("xlm-roberta-base_3class_oracle_A_seed42_preds.csv", "xlm-roberta-base_3class_oracle_C_seed42_preds.csv", "XLM-R Seed 42: A vs Oracle C"),
    ("xlm-roberta-base_3class_oracle_A_seed100_preds.csv", "xlm-roberta-base_3class_oracle_C_seed100_preds.csv", "XLM-R Seed 100: A vs Oracle C"),
    ("xlm-roberta-base_3class_oracle_A_seed42_preds.csv", "xlm-roberta-base_3class_dense_C_seed42_preds.csv", "XLM-R Seed 42: A vs Dense C"),
    ("xlm-roberta-base_3class_oracle_C_seed42_preds.csv", "xlm-roberta-base_3class_oracle_D_seed42_preds.csv", "XLM-R Seed 42: Oracle C vs D"),
    ("xlm-roberta-base_3class_oracle_C_seed100_preds.csv", "xlm-roberta-base_3class_oracle_D_seed100_preds.csv", "XLM-R Seed 100: Oracle C vs D"),
    ("google_muril-base-cased_3class_oracle_A_seed42_preds.csv", "google_muril-base-cased_3class_oracle_C_seed42_preds.csv", "MuRIL Seed 42: A vs Oracle C"),
]

print("\n=== MCNEMAR'S TEST ===")
for f1, f2, label in pairs:
    d1, d2 = load_pred(f1), load_pred(f2)
    if d1 is None or d2 is None:
        print(f"SKIP {label}: file missing")
        continue
    # Auto-detect true/pred columns
    y_col = "y_true" if "y_true" in d1.columns else ("label" if "label" in d1.columns else d1.columns[0])
    p_col = "y_pred" if "y_pred" in d1.columns else ("pred" if "pred" in d1.columns else d1.columns[1])
    c1 = (d1[p_col] == d1[y_col]).values
    c2 = (d2[p_col] == d2[y_col]).values
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    res = mcnemar([[int(np.sum(c1 & c2)), b], [c, int(np.sum(~c1 & ~c2))]], exact=(b + c < 25))
    print(f"{label} | b={b}, c={c} | p={res.pvalue:.4f}")

# --- Cell 27 ---
import numpy as np, pandas as pd
from pathlib import Path
from statsmodels.stats.contingency_tables import mcnemar

preds_dir = Path("/content/drive/MyDrive/punjabi_rag_outputs/predictions")
sample = pd.read_csv(next(preds_dir.glob("*.csv")))
print("Columns:", list(sample.columns))
print(sample.head(2))

# --- Cell 28 ---
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.stats.contingency_tables import mcnemar

preds_dir = Path("/content/drive/MyDrive/punjabi_rag_outputs/predictions")

def load_pred(name):
    return pd.read_csv(preds_dir / name)[
        ["id", "text", "culture_dependency", "labels", "predicted_id", "predicted_label"]
    ]

pairs = [
    ("xlm-roberta-base_3class_oracle_A_seed42_preds.csv", "xlm-roberta-base_3class_oracle_C_seed42_preds.csv", "XLM-R Seed 42: A vs Oracle C"),
    ("xlm-roberta-base_3class_oracle_A_seed100_preds.csv", "xlm-roberta-base_3class_oracle_C_seed100_preds.csv", "XLM-R Seed 100: A vs Oracle C"),
    ("xlm-roberta-base_3class_oracle_A_seed42_preds.csv", "xlm-roberta-base_3class_dense_C_seed42_preds.csv", "XLM-R Seed 42: A vs Dense C"),
    ("xlm-roberta-base_3class_oracle_C_seed42_preds.csv", "xlm-roberta-base_3class_oracle_D_seed42_preds.csv", "XLM-R Seed 42: Oracle C vs D"),
    ("xlm-roberta-base_3class_oracle_C_seed100_preds.csv", "xlm-roberta-base_3class_oracle_D_seed100_preds.csv", "XLM-R Seed 100: Oracle C vs D"),
    ("google_muril-base-cased_3class_oracle_A_seed42_preds.csv", "google_muril-base-cased_3class_oracle_C_seed42_preds.csv", "MuRIL Seed 42: A vs Oracle C"),
]

print("=== MCNEMAR'S TEST (merged on id) ===")
for f1, f2, label in pairs:
    d1, d2 = load_pred(f1), load_pred(f2)
    m = d1.merge(d2[["id", "predicted_id", "predicted_label"]], on="id", suffixes=("_1", "_2"))
    for scope, sub in [("ALL", m), ("DEP=1", m[m["culture_dependency"] == 1])]:
        c1 = (sub["predicted_id_1"] == sub["labels"]).values
        c2 = (sub["predicted_id_2"] == sub["labels"]).values
        both = int(np.sum(c1 & c2))
        b = int(np.sum(c1 & ~c2))   # model 1 right, model 2 wrong
        c = int(np.sum(~c1 & c2))   # model 1 wrong, model 2 right
        neither = int(np.sum(~c1 & ~c2))
        p = mcnemar([[both, b], [c, neither]], exact=(b + c < 25)).pvalue if (b + c) > 0 else 1.0
        print(f"{label} [{scope:5s}] | n={len(sub):3d} | b={b:2d}, c={c:2d} | p={p:.4f}")

# Quick qualitative error-analysis examples where Oracle C fixed A on dep=1 (MuRIL seed 42)
a_m = load_pred("google_muril-base-cased_3class_oracle_A_seed42_preds.csv")
c_m = load_pred("google_muril-base-cased_3class_oracle_C_seed42_preds.csv")
mm = a_m.merge(c_m[["id", "predicted_id", "predicted_label"]], on="id", suffixes=("_A", "_C"))
fixed = mm[(mm["culture_dependency"] == 1) & (mm["predicted_id_A"] != mm["labels"]) & (mm["predicted_id_C"] == mm["labels"])]
print(f"\n=== QUALITATIVE EXAMPLES: MuRIL Oracle C fixed A on dep=1 (total={len(fixed)}) ===")
print(fixed[["id", "text", "labels", "predicted_label_A", "predicted_label_C"]].head(5).to_string(index=False))

# --- Cell 29 ---

