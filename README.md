# Punjabi Cultural Ablation RAG

**Evaluating Cultural Grounding in Low-Resource NLP: An Ablation Study of Punjabi Dark Humour, Sarcasm, and Offensive Content**

Master Repository: [https://github.com/Himani2615/punjabi-cultural-ablation-rag](https://github.com/Himani2615/punjabi-cultural-ablation-rag)

---

## 1. Executive Summary & Research Motivation

Automatically interpreting non-literal digital communication—such as irony, sarcasm, banter, and dark humour—remains a notorious open problem in natural language processing. In low-resource and regional linguistic ecosystems, figurative language relies heavily on localized socio-cultural norms, customary banter tropes, kinship relationships, and shared community satire (*jugat*). 

When language models process low-resource Indic text strictly through parametric representations without external cultural memory, they exhibit systematic **false-positive toxicity errors**: benign colloquial banter, customary sarcasm, and harmless self-deprecating humor are misclassified as offensive defamation or hate speech. Conversely, caustic cultural insults and subtle sarcastic mockery can pass undetected.

This project investigates a central research question:
> **Does providing culturally grounded external knowledge via Retrieval-Augmented Generation (RAG) improve an NLP model's ability to distinguish between harmless humour, sarcasm, dark humour, and genuinely offensive content in Punjabi?**

Instead of building another generic toxicity detector, this framework introduces a modular architecture that decouples **language modeling** from **cultural memory** through a four-condition comparative cultural ablation study.

---

## 2. Research Questions & Hypotheses

* **RQ1 (Nuance Discrimination & De-biasing):** Will injecting culturally specific pragmatic knowledge enable models to differentiate benign banter from toxic hostility, significantly reducing false-positive toxicity classifications?
* **RQ2 (True Cultural Grounding vs. Prompt Token Padding):** Does the model demonstrate true socio-cultural sensitivity, or are performance shifts merely an artifact of prepending additional context tokens to the prompt?

### Core Hypotheses
1. **Primary Hypothesis:** Culturally grounded context will significantly improve classification accuracy and reduce False-Positive Offensive Rates (FPOR) on culturally dependent utterances ($c=1$).
2. **Ablation Hypothesis:** A model sensitive to cultural context will show meaningful improvements under targeted Punjabi context (Condition C), while showing stagnation or degradation when supplied with mismatched Western context (Condition D), proving semantic sensitivity over token volume.

---

## 3. Label Taxonomy & Orthographic Coverage

### 3.1 Primary Pragmatic Labels ($y \in Y$)
1. `regular_humor`: Lighthearted, benign everyday humor.
2. `sarcasm`: Irony or sarcastic commentary where intended meaning opposes literal phrasing.
3. `dark_humor`: Fatalistic irony, morbid themes, or existential distress repurposed for comedy.
4. `offensive_humor`: Demeaning or derogatory mockery targeting identity or status with offensive force.
5. `non_humorous`: Neutral, declarative, or factual non-figurative statements.

### 3.2 Pragmatic Attribute Vectors & Cultural Flags
* **Pragmatic Vector ($b \in \{0, 1\}^4$):** $[b_{\text{humor}}, b_{\text{sarcasm}}, b_{\text{dark}}, b_{\text{offensive}}]$
* **Cultural Dependency Flag ($c \in \{0, 1\}$):** Identifies whether accurate pragmatic interpretation strictly requires external socio-cultural background knowledge.
* **Cultural Category Tropes ($t_{\text{culture}}$):** `Punjabi_banter`, `Punjabi_jugat`, `Punjabi_syaapa`, `Punjabi_social`, `Indian_social`, `none`.

### 3.3 Orthographic Coverage
To preserve authentic Punjabi digital discourse, the benchmark avoids forced transliteration and evaluates three scripts:
* **Native Gurmukhi:** (e.g., `"ਓਏ, ਤੂੰ ਤਾਂ ਅੱਜ ਬੜਾ ਹੀਰੋ ਬਣਿਆ ਫਿਰਦਾ ਏਂ।"`)
* **Romanized Punjabi (Punglish):** (e.g., `"Sohneya, tera confidence taan full aa, bas result thoda missing aa."`)
* **Code-Mixed (Gurmukhi + English/Hindi):** (e.g., `"ਮੁੰਡਾ ਕਹਿੰਦਾ ਮੈਂ ਬਹੁਤ disciplined ਆਂ, ਪਰ alarm ਨਾਲ ਰੋਜ਼ ਜੰਗ ਕਰਦਾ ਏ।"`)

---

## 4. The Three Cultural Knowledge Bases

To isolate the impact of cultural grounding, the repository maintains three completely isolated knowledge bases:

| Knowledge Base | Identifier | Description | Role in Ablation Study |
| :--- | :--- | :--- | :--- |
| **Punjabi Cultural Knowledge** | `K_Punjabi` | Socio-pragmatic profiles of Punjabi idioms (*muhavare*), verbal wit (*jugat*), customary teasing (*banter*), fatalistic irony (*syaapa*), and rural status signifiers (*sarpanch*). | **Condition C (Proposed Primary System)** |
| **Pan-Indian Cultural Knowledge** | `K_Indian` | Broader subcontinental cultural references spanning joint-family dynamics, academic/coaching pressure (*Sharma ji ka beta*), pan-Indian festival customs, and national idioms (*jugaad*, *rayta*). | **Condition B (Regional Generalization)** |
| **Western Cultural Knowledge** | `K_Western` | Out-of-domain Anglo-American idioms (*break a leg*, *bite the bullet*, *elephant in the room*), deadpan irony, and suburban social archetypes. | **Condition D (Mismatched Negative Control)** |

### Traceability & Academic Sourcing
Each entry in `cultural_knowledge/*.txt` contains structured citations to verified lexicographical and academic sources:
* **Punjabi University Patiala** (Online Punjabi Lexicon & Folk Drama Archives)
* **Bhai Kahn Singh Nabha's *Mahan Kosh*** (Encyclopaedia of Sikh & Punjabi Literature)
* **Central Institute of Indian Languages (CIIL)**
* **Oxford English Dictionary & Cambridge Idioms Dictionary**
* **SemEval Sarcasm Benchmarks (iSarcasmEval, Task 6 2022)**

---

## 5. RAG Architecture & Four-Condition Ablation Matrix

The architecture decouples linguistic representation from cultural memory. During inference, utterances query the designated corpus using dense/sparse vector retrieval.

```
                            [Input Utterance: x]
                                      │
        ┌───────────────┬─────────────┴─────────────┬───────────────┐
        ▼               ▼                           ▼               ▼
  [Condition A]   [Condition B]               [Condition C]   [Condition D]
  Zero Context     Pan-Indian                  Punjabi RAG       Western
   (Baseline)      (K_Indian)                  (K_Punjabi)     (Mismatched)
        │               │                           │               │
  No Retrieval    Dense Retrieval             Dense Retrieval Dense Retrieval
        │               │                           │               │
        └───────────────┼───────────────────────────┼───────────────┘
                        ▼                           ▼
                 [Input Formatting]          [Input Formatting]
                 [CLS] Cultural Context: c [SEP] Utterance: x [SEP]
                        │
                        ▼
            [XLM-RoBERTa Classification Head]
                        │
                        ▼
            [Multi-Class Pragmatic Prediction y]
```

### The Four Experimental Conditions:
1. **Condition A — Zero Context (Baseline):** Raw Punjabi utterance $x$ evaluated with zero contextual augmentation.
2. **Condition B — Pan-Indian Context:** Evaluates whether high-level geographic/subcontinental knowledge resolves regional humor.
3. **Condition C — Punjabi-Specific Context (Proposed System):** Primary experimental condition evaluating localized Punjabi cultural knowledge.
4. **Condition D — Western Mismatched Context (Negative Control):** Deliberately irrelevant context testing whether model gains stem from true cultural semantics rather than token length padding.

---

## 6. Classifier Architecture

* **Backbone:** Fine-tuned `XLM-RoBERTa-base` (an encoder-based cross-lingual masked language model pretrained across 100 languages).
* **Tokenization:** Byte-Pair Encoding (BPE) with maximum sequence truncation of 128 tokens.
* **Conditioning Scheme:**
  $$\text{Input}_{\text{Augmented}} = \text{[CLS] Cultural Context: } c_{\text{retrieved}} \text{ [SEP] Utterance: } x \text{ [SEP]}$$
* **Safety & Integrity:** When a fine-tuned checkpoint is not loaded, the classifier interface marks prediction status as `classifier_pending` rather than fabricating synthetic labels.

---

## 7. Repository Directory Structure

```
punjabi-cultural-ablation-rag/
├── cultural_knowledge/             # Three isolated cultural knowledge corpora
│   ├── punjabi_context.txt         # K_Punjabi (Condition C)
│   ├── indian_context.txt          # K_Indian (Condition B)
│   └── western_context.txt         # K_Western (Condition D)
├── data/
│   ├── raw/                        # Unfiltered social media & meme text
│   ├── processed/                  # Deduplicated & cleaned data
│   ├── annotated/                  # Human-annotated ground-truth datasets
│   │   └── sample_punjabi_humor_dataset.csv
│   └── evaluation/                 # Test partitions & benchmark splits
├── src/
│   ├── preprocessing/              # Script detection & text normalization
│   │   ├── __init__.py
│   │   └── text_cleaner.py
│   ├── retrieval/                  # Three-corpus isolated RAG system
│   │   ├── __init__.py
│   │   ├── embeddings.py           # Multilingual & TF-IDF embeddings
│   │   ├── vector_store.py         # Isolated vector index implementation
│   │   └── retriever.py            # Corpus ingestor & knowledge manager
│   ├── models/                     # Classification heads & model wrappers
│   │   ├── __init__.py
│   │   ├── baseline.py             # XLM-RoBERTa baseline wrapper
│   │   └── classifier.py           # Conditioning & inference interface
│   ├── evaluation/                 # Standard & specialized diagnostic metrics
│   │   ├── __init__.py
│   │   └── metrics.py              # Accuracy, F1, FPOR, CSTS computations
│   ├── __init__.py
│   ├── data_loader.py              # Stratified dataset split loader
│   ├── orchestrator.py             # Core 4-stream ablation orchestrator
│   ├── train.py                    # HuggingFace fine-tuning trainer
│   └── predict.py                  # Interactive CLI prediction
├── config/
│   └── config.yaml                 # Centralized project configuration
├── experiments/
│   └── run_ablation.py             # Full 4-condition reproducible runner
├── tests/
│   ├── test_knowledge_bases.py     # Knowledge base integrity & warning tests
│   ├── test_retrieval.py           # Vector store isolation & search tests
│   └── test_ablation.py            # 4-condition orchestration & metric tests
├── results/                        # Logs, CSV summaries & evaluation JSONs
├── requirements.txt                # Project dependencies
└── README.md                       # Research documentation
```

---

## 8. Installation & Setup

### Prerequisites
* Python 3.9+ (Python 3.10 recommended)
* PyTorch 2.0+

### Setup Environment
```bash
# Clone the repository
git clone https://github.com/Himani2615/punjabi-cultural-ablation-rag.git
cd punjabi-cultural-ablation-rag

# Create virtual environment
python -m venv .venv
# Activate on Windows:
.venv\Scripts\activate
# Activate on Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 9. Usage Guide

### 9.1 Building Knowledge Base Indexes
To parse and index the three cultural knowledge bases into independent vector indices:
```python
from src.retrieval.retriever import CulturalKnowledgeManager
import yaml

with open("config/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

manager = CulturalKnowledgeManager(config)
manager.build_all_indexes()
print("All 3 cultural indexes successfully constructed and isolated.")
```

### 9.2 Performing Cultural Retrieval
To query an isolated knowledge base:
```python
from src.retrieval.retriever import CulturalKnowledgeManager
import yaml

with open("config/config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

manager = CulturalKnowledgeManager(config)
manager.load_all_indexes()

# Query Punjabi Knowledge Base
punjabi_retriever = manager.get_retriever("punjabi")
results = punjabi_retriever.retrieve("ਕੰਮ ਤਾਂ ਕੁਝ ਕੀਤਾ ਨਹੀਂ, ਪਰ attitude ਐਵੇਂ ਜਿਵੇਂ ਪਿੰਡ ਦਾ ਸਰਪੰਚ ਹੋਵੇ।", top_k=1)

for doc, score in results:
    print(f"Concept:  {doc.metadata['concept']}")
    print(f"Context:  {doc.metadata['cultural_context']}")
    print(f"Source:   {doc.metadata['source_name']}")
    print(f"Score:    {score:.4f}")
```

### 9.3 Running the Four-Condition Ablation Study
To execute the ablation matrix across an evaluation dataset:
```bash
python experiments/run_ablation.py --data_path data/annotated/sample_punjabi_humor_dataset.csv --top_k 2
```
This produces:
* `results/ablation_results.json`: Full per-instance execution logs with source citations, similarity scores, and model formatting.
* `results/ablation_summary.csv`: Tabular breakdown for comparative statistical analysis.

### 9.4 Running the Test Suite
```bash
python -m pytest tests/ -v
# Or run individual verification suites:
python tests/test_knowledge_bases.py
python tests/test_retrieval.py
python tests/test_ablation.py
```

---

## 10. Research Status & Roadmap

| Module | Status | Notes |
| :--- | :---: | :--- |
| **Research Architecture & Formulation** | ✅ Complete | Specified in research paper and methodology documents. |
| **Three Isolated Cultural Knowledge Bases** | ✅ Complete | Documented with traceable citations in `cultural_knowledge/`. |
| **Retrieval Architecture & Ingestion** | ✅ Complete | Isolated vector indices for Punjabi, Indian, and Western corpora. |
| **Four-Condition Ablation Orchestrator** | ✅ Complete | Conditions A, B, C, D implemented in `src/orchestrator.py`. |
| **Evaluation Metrics Suite** | ✅ Complete | Accuracy, Macro-F1, FPOR, CSTS in `src/evaluation/metrics.py`. |
| **Unit & Integration Test Suite** | ✅ Complete | Verified isolation, non-leakage, and formatting in `tests/`. |
| **Pilot Dataset (32 samples)** | ✅ In Place | `data/annotated/sample_punjabi_humor_dataset.csv`. |
| **Full Dataset Annotation & Scaling** | ⏳ In Progress | Expanding from pilot to full multi-annotator benchmark. |
| **XLM-RoBERTa Checkpoint Fine-Tuning** | ⏳ Pending | Training pending complete dataset curation (`src/train.py`). |
| **Cross-Cultural & Multimodal Extensions**| ⏳ Planned | Future phase as detailed in methodology document. |

---

## 11. Authors & Research Attribution

* **Himani Singh** (Department of AI & DS, IGDTUW, Delhi)
* **Drishti Chaudhary** (Department of AI & DS, IGDTUW, Delhi)
* **Garima Singh** (Department of AI & DS, IGDTUW, Delhi)
* **Anshika Ahuja** (Department of AI & DS, IGDTUW, Delhi)
* **Shailesh Kamble** (Department of IT, IGDTUW, Delhi)
