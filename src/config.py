"""Single owner of paths, constants and feature contracts for VeriGuard AI.

Every module imports from here so a path or column name changes in exactly one place.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FRONTEND_DIR = ROOT / "frontend"
REPORTS_DIR = MODELS_DIR / "reports"

# These are training and report-output locations; the request path only reads
# them. A serverless image mounts the application read-only, so creating them
# must be skipped there instead of failing at import.
if os.access(ROOT, os.W_OK):
    for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR):
        _d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------ versions
APP_NAME = "VeriGuard AI"
APP_VERSION = "2.0.0"
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_FEATURES_ESSAY = 3000
MAX_FEATURES_CODE = 2500
SELECT_K = 400          # chi2 feature selection keeps this many TF-IDF terms
CODE_SELECT_K = 1200    # code needs more terms: identifiers + character n-grams
TOPK_FEATURES = 8       # terms surfaced in the UI / report
DEFAULT_PER_CLASS_CAP = 8000
MIN_ESSAY_CHARS = 120
MIN_CODE_CHARS = 40
# A score needs enough sentences to mean anything. Below 30 words the stylometric
# features are dominated by one or two clauses, so the tool refuses instead of
# returning a confident-looking number.
MIN_ESSAY_WORDS = 30
# Short submissions routed to code are only accepted when the router is actually
# sure it is code. A five-word greeting lands just over the 0.5 boundary because
# there is no evidence either way; that is not a code classification.
SHORT_TEXT_CODE_BYPASS = 0.75

# --------------------------------------------------------------------- label space
LABEL_HUMAN = 0
LABEL_AI = 1
LABEL_NAMES = {LABEL_HUMAN: "HUMAN", LABEL_AI: "AI"}

VERDICT_THRESHOLDS = {"human_max": 0.65, "ai_min": 0.80}

# Human-side relief (Wikipedia §11 "Signs of human writing"). The page lists
# these as more common in human text; they were measured on the held-out split
# before being given any authority. Global multipliers were tested and rejected
# (recall 66.7 -> 61.6% for 0.5pt of FPR). This form is bounded three ways: a
# saturation point, a relative cap, and an absolute cap, and it is only applied
# below the high band with zero paste artifacts present.
# Calibration and measured cost: models/tell_measurements.json.
HUMAN_RELIEF = {
    "full_at_per_100": 2.0,   # hits per 100 words that saturate the boost
    "max_relative": 0.40,     # maximum fraction of the score removed
    "max_absolute": 0.05,     # maximum probability points removed
}

# ---------------------------------------------------------------- dense feature sets
# Order matters: it is the contract shared by train, predict and the frontend table.
ESSAY_DENSE_FEATURES = [
    "sentence_count",
    "avg_sentence_length",
    "burstiness_std",
    "type_token_ratio",
    "hapax_legomena_ratio",
    "avg_word_length",
    "punctuation_density",
    "ai_buzzword_score",
    # Georgiou (2025) feature families — measured, not thresholded.
    "avg_syllables_per_word",
    "polysyllable_ratio",
    "flesch_reading_ease",
    "function_word_ratio",
    "pronoun_ratio",
    "auxiliary_ratio",
    "coord_conjunction_ratio",
    "preposition_ratio",
]

CODE_DENSE_FEATURES = [
    "comment_to_code_ratio",
    "avg_line_length",
    "blank_line_ratio",
    "indentation_consistency",
]

FEATURE_LABELS = {
    "sentence_count": "Sentence Count",
    "avg_sentence_length": "Avg Sentence Length",
    "burstiness_std": "Burstiness (Sentence StdDev)",
    "type_token_ratio": "Type-Token Ratio",
    "hapax_legomena_ratio": "Hapax Legomena Ratio",
    "avg_word_length": "Avg Word Length",
    "punctuation_density": "Punctuation Density",
    "ai_buzzword_score": "LLM Buzzword Density",
    "avg_syllables_per_word": "Avg Syllables per Word",
    "polysyllable_ratio": "Polysyllable Ratio",
    "flesch_reading_ease": "Flesch Reading Ease",
    "function_word_ratio": "Function-Word Ratio",
    "pronoun_ratio": "Pronoun Ratio",
    "auxiliary_ratio": "Auxiliary Ratio",
    "coord_conjunction_ratio": "Coord. Conjunction Ratio",
    "preposition_ratio": "Preposition Ratio",
    "comment_to_code_ratio": "Comment-to-Code Ratio",
    "avg_line_length": "Avg Line Length",
    "blank_line_ratio": "Blank Line Ratio",
    "indentation_consistency": "Indent Alignment",
}

# ------------------------------------------------------------------------- buzzwords
# Weighted LLM tells. Multi-word phrases are matched on the lowercased text.
AI_BUZZWORDS: dict[str, float] = {
    "delve": 2.0,
    "delves": 2.0,
    "delving": 2.0,
    "crucial": 1.2,
    "testament": 2.0,
    "moreover": 1.0,
    "furthermore": 0.8,
    "tapestry": 2.5,
    "landscape": 0.8,
    "paradigm": 1.6,
    "holistic": 1.6,
    "foster": 1.0,
    "fostering": 1.2,
    "leveraging": 1.6,
    "leverage": 1.0,
    "underscore": 1.6,
    "underscores": 1.6,
    "pivotal": 1.8,
    "intricate": 1.4,
    "meticulous": 1.4,
    "multifaceted": 2.0,
    "nuanced": 1.4,
    "profound": 1.2,
    "realm": 1.4,
    "myriad": 1.6,
    "plethora": 1.8,
    "embark": 1.2,
    "navigating": 1.2,
    "in conclusion": 0.8,
    "it is important to note": 1.4,
    "it is worth noting": 1.2,
    "plays a vital role": 1.4,
    "plays a crucial role": 1.4,
    "in today's fast-paced": 2.0,
    "ever-evolving": 1.6,
    "cutting-edge": 1.0,
    "seamless": 0.8,
    "robust": 0.6,
}

# --------------------------------------------------------------------- model registry
# Five estimators, no projection between the text and the classifier: each model
# reads a representation it can actually use (sparse hybrid, raw TF-IDF, or the
# scaled stylometric block).
MODEL_SPECS = [
    {
        "key": "logreg",
        "name": "Logistic Regression (L2)",
        "short": "LogReg",
        "unit": "Unit 4.1 — Regularized Linear Model",
        "view": "hybrid",
        "distance": None,
    },
    {
        "key": "tree",
        "name": "Decision Tree",
        "short": "Tree",
        "unit": "Unit 4.2 — Recursive Partitioning",
        "view": "hybrid",
        "distance": None,
    },
    {
        "key": "nb",
        "name": "Naive Bayes (Multinomial)",
        "short": "NB",
        "unit": "Unit 4.3 — Probabilistic Classifier",
        "view": "tfidf",
        "distance": None,
    },
    {
        "key": "gnb",
        "name": "Naive Bayes (Gaussian)",
        "short": "GNB",
        "unit": "Unit 4.4 — Gaussian Variant",
        "view": "dense",
        "distance": None,
    },
    {
        "key": "knn",
        "name": "K-Nearest Neighbors",
        "short": "KNN",
        "unit": "Unit 4.5 — Instance-Based Learner",
        "view": "hybrid",
        "distance": "cosine",
    },
]

MODEL_KEYS = [m["key"] for m in MODEL_SPECS]

# ------------------------------------------------------------------ dataset provenance
DATASET_SOURCES = {
    "train_essays.csv": {
        "url": "https://raw.githubusercontent.com/iamjr15/Ensemble-AI-Text-Detection/master/train_essays.csv",
        "origin": "Kaggle LLM Detect AI Generated Text (DAIGT) — train_essays.csv",
        "modality": "essay",
        "expected": "id,prompt_id,text,generated",
    },
    "daigt_external.csv": {
        "url": "https://raw.githubusercontent.com/iamjr15/Ensemble-AI-Text-Detection/master/train_v2_drcat_02.csv",
        "origin": "DAIGT v2 external — PERSUADE human essays + Llama/Mistral/Falcon generations",
        "modality": "essay",
        "expected": "text,label,prompt_name,source,model",
    },
    "daigt_v4_magic.csv": {
        "url": "https://huggingface.co/datasets/ramensoft/daigt_v4/resolve/main/daigt_magic_generations.csv",
        "origin": "DAIGT v4 magic generations (Hugging Face)",
        "modality": "essay",
        "expected": "text,label,prompt_name,source,model",
    },
    "aig_codeset.csv": {
        "url": "https://huggingface.co/datasets/basakdemirok/AIGCodeSet",
        "origin": "AIGCodeSet — AI-written (Gemini/GPT) vs human Codeforces submissions",
        "modality": "code",
        "expected": "code,label",
    },
}

BENCH_2026_BASE = "https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026/resolve/main/data"
BENCH_2026_FILES = [
    "ai_generated_2026-09-29.jsonl",
    "human_literature_publicdomain.jsonl",
    "human_pmc_ccby_nonanglophone.jsonl",
    "human_wikipedia_pre2022.jsonl",
]

AIGCODE_FILES = {
    "ai": "https://huggingface.co/datasets/basakdemirok/AIGCodeSet/resolve/main/data/created_dataset_with_llms.csv",
    "human": "https://huggingface.co/datasets/basakdemirok/AIGCodeSet/resolve/main/data/human_selected_dataset.csv",
}

# ------------------------------------------------------------------ artifact filenames
def artifact(name: str) -> Path:
    """Resolve a model artifact path by filename."""
    return MODELS_DIR / name


EVAL_REPORT = artifact("evaluation_report.json")
HOLDOUT_REPORT = artifact("holdout_report.json")
PROVENANCE_JSON = DATA_PROCESSED / "provenance.json"
ESSAY_TRAIN_CSV = DATA_PROCESSED / "essays.csv"
CODE_TRAIN_CSV = DATA_PROCESSED / "code.csv"
# Holdout sets written by src/data_loader.py; never merged into training.
FPR_HOLDOUT_CSV = DATA_PROCESSED / "fpr_holdout.csv"
FPR_UNITS_CSV = DATA_PROCESSED / "fpr_units.csv"
OOD_2026_CSV = DATA_PROCESSED / "ood_2026_ai.csv"

# Grouped-split policy (Phase 0). `StratifiedGroupKFold` gives the same 20%
# held-out share while keeping all rows of a prompt/problem on one side.
SPLIT_FOLDS = 5
SPLIT_STRATEGY = "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), fold 0 held out"
BOOTSTRAP_RESAMPLES = 1000

# Report-parity policy (Phase 1, docs/turnitin-parity-guide.md §5).
# A sentence counts as flagged at 0.80; the numeric report percent is only
# shown when at least 20% of prose sentences are flagged, otherwise "*%".
RELIABLE_ESSAY_WORDS = 300
RELIABLE_CODE_LINES = 12
SEGMENT_WINDOW = 3          # prose sentences either side averaged per sentence
SEGMENT_FLAG_AT = 0.80
SEGMENT_DOC_RULE = 0.20

# ------------------------------------------------------------------------ text router
CODE_EXTENSIONS = {".py", ".java", ".cpp", ".cc", ".c", ".js", ".ts", ".cs", ".go", ".rs"}


def short_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())
