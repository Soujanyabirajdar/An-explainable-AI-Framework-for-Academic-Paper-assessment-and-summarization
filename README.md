# Explainable AI Framework for Academic Assessment & Summarization

A Streamlit application that assesses, scores, and gives feedback on three kinds
of academic material, with every score backed by a transparent, SHAP-based
explanation:

1. **Research papers** — quality score + abstractive (BART) / extractive (BERT) summary
2. **Subjective / descriptive student answers** — graded against a model answer
   or rubric, with feedback on missing concepts (BERT semantic similarity)
3. **MCQ answer sheets** — objective auto-grading against an answer key, with
   three input methods: typed text, OCR of printed/typed sheets, or true
   **bubble-sheet (OMR) detection** for filled-in circle answer sheets

All three modes support **scanning**: upload a scanned PDF (auto-OCR'd
page-by-page) or scan a physical page live with your camera. The app is
gated behind a simple **login/signup** system with a self-service
**forgot-password** flow (security question, since there's no email
server), and you can pick from several **color themes**.

## Tech stack

- **Python 3.10+**
- **Streamlit** — UI (theming in `.streamlit/config.toml`)
- **SQLite** — storage (`database.py`), including a `users` table for auth
- **scikit-learn** — RandomForest assessment/grading models
- **SHAP** — model explainability
- **HuggingFace Transformers (DistilBART, BERT)** — abstractive summarization,
  extractive summarization, and semantic similarity
- **pdfplumber, textstat** — PDF parsing & readability metrics
- **Tesseract OCR (via pytesseract)** — text-based scanning support
- **OpenCV** — bubble-sheet (OMR) mark detection

## Setup

### 1. Install the Tesseract OCR engine (required for scanning)

`pytesseract` is just a Python wrapper — the actual OCR engine must be
installed separately on your machine:

- **Windows**: download and run the installer from
  [UB-Mannheim's Tesseract build](https://github.com/UB-Mannheim/tesseract/wiki).
  During install, note the install path (default
  `C:\Program Files\Tesseract-OCR\tesseract.exe`). If `streamlit run` can't find
  it automatically, set an environment variable before launching:
  ```powershell
  $env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
  streamlit run app.py
  ```
- **macOS**: `brew install tesseract`
- **Linux (Debian/Ubuntu)**: `sudo apt install tesseract-ocr`

If Tesseract isn't installed, the rest of the app still works — the scanner
features will just show a warning and you can type/paste text instead.

### 2. Install Python dependencies and train the models

```bash
pip install -r requirements.txt

# Train the two ML models (takes ~10-30s each, no internet needed —
# they train on synthetic data generated locally)
python train_model.py
python train_subjective_model.py

# Launch the app
streamlit run app.py
```

The first time you generate a research-paper summary or grade a subjective
answer, `transformers` will download DistilBART (~250MB) and BERT (~440MB)
from HuggingFace Hub — this requires an internet connection on first run only;
after that both are cached locally.

### 3. Create an account

On first launch you'll land on a login screen. Use the **"Create account"**
tab to sign up — username, password, optional full name, a role (teacher/
student/researcher, currently just a label with no permission differences
yet), and a **security question + answer** (this is what lets you reset
your password later, since there's no email server). Then log in from the
**"Log in"** tab.

**Forgot your password?** Use the **"Forgot password"** tab on the login
screen: enter your username, answer your security question, and set a new
password. Accounts created before this feature existed won't have a
security question on file — in that case, reset manually by editing
`data/paper_ai.db` directly (e.g. with the `sqlite3` CLI or DB Browser for
SQLite) or by deleting that user's row and re-signing up.

### 4. Pick a color theme

There's a **🎨 Theme** dropdown at the top of the sidebar (visible even on
the login screen) with several palettes: Purple Twilight (default), Ocean
Blue, Forest Green, Sunset, and Slate Light. It applies instantly, no
restart needed, and covers the background, cards, buttons, badges, tabs,
and form inputs. Note: a few of Streamlit's own deep-internal widget
chromes (e.g. some dropdown menus) keep their base dark styling regardless
of the selected theme, since Streamlit's core theme engine is set once at
server start via `.streamlit/config.toml`, not per-session — this is a
Streamlit platform limitation, not something the app can fully override.

## Project structure

```
app.py                      Streamlit UI (login gate, theming, all three modes)
auth.py                     Username/password auth (salted PBKDF2 hashing)
database.py                 SQLite schema + CRUD (papers, assessments,
                             summaries, subjective_submissions, mcq_submissions, users)
.streamlit/config.toml      Custom theme (colors, font)

# Scanning / OCR / OMR
ocr_processor.py             Scanned-PDF OCR fallback (per-page) + camera-image OCR (text)
omr_processor.py              Bubble-sheet (OMR) detection via OpenCV — for
                               filled-in circle answer sheets (not typed text)

# Research papers
pdf_processor.py             PDF text extraction + IMRaD section detection
feature_extractor.py         Interpretable feature extraction for papers
synthetic_data.py            Synthetic training data + heuristic sub-scores
train_model.py                Trains the paper quality model
summarizer.py                 Abstractive summarization (chunked, map-reduce)
highlight.py                  BERT-based sentence highlighting for summary evidence

# Subjective answers
subjective_features.py        Interpretable feature extraction for answers
subjective_synthetic.py       Synthetic training data for grading
train_subjective_model.py     Trains the subjective-answer grading model
subjective_grader.py          End-to-end grading + feedback generation

# MCQ exams
mcq_grader.py                 Objective answer-key comparison + feedback

# BERT (semantic similarity, shared across the above)
bert_utils.py                  Shared bert-base-uncased embedding + cosine similarity
bert_extractive_summarizer.py  BERT-based extractive summarization (research papers)

# Shared
model_utils.py                Shared RandomForest + SHAP training routine
explainability.py             Generic SHAP explanation wrapper (used by both
                               the paper model and the subjective-answer model)

models/                       Saved .joblib models + SHAP explainers
data/                         SQLite database file
```


## How the explainability works

Every ML-based score (research papers, subjective answers) is produced by a
`RandomForestRegressor` trained on **interpretable, human-readable features**
(e.g. "citation density", "keyword coverage", "structure completeness" — never
opaque embeddings). A SHAP `TreeExplainer` then decomposes each individual
prediction into per-feature contributions, shown as a waterfall chart plus a
plain-English sentence naming the top factors that raised or lowered the score.

MCQ grading needs no ML — correctness against an answer key is unambiguous, so
that path is fully rule-based and 100% transparent by construction.

## Bubble sheet (OMR) scanning

For MCQ answer sheets where students fill in **bubbles/circles** (rather than
writing "1. A"), `omr_processor.py` detects marks directly from a photo using
OpenCV — not text OCR, since OCR can't read "which circle is colored in".

How it works: it perspective-corrects the photo, finds circular bubble
contours, groups them into question rows (and question-column blocks, for
sheets with multiple side-by-side blocks like Q1–25 / Q26–50), and measures
how "filled" each bubble is. I validated this against synthetic test sheets
(single-column and 2-column layouts, including a deliberately blank
question) and it correctly detected 100% of marks and correctly flagged the
blank one as unanswered.

To use it: in **MCQ Exam**, choose **"🔵 Scan a bubble sheet (OMR)"**, enter
how many questions/choices/columns the sheet has, take a photo, then click
"Detect answers". You'll see an annotated image (green = detected mark) and
any flagged questions (unanswered / ambiguous / row-mismatch) for manual
review — always check flagged rows before grading, and the detected answers
are shown in an editable text box so you can hand-correct anything.

**Limitations to know about:**
- Works best on clean, well-lit, evenly-spaced bubble grids with the sheet
  reasonably flat and fully in frame.
- It's a general-purpose detector, not tuned to one specific commercial
  answer-sheet template — unusual layouts may need the flagged rows
  corrected manually.
- Very light pencil marks may fall under the fill-confidence threshold and
  register as "unanswered" — darker marks work best.

## BERT integration

`bert_utils.py` provides shared `bert-base-uncased` mean-pooled sentence
embeddings, used for **semantic** (not just lexical/word-overlap) similarity
in four places:

1. **Subjective-answer grading** (`subjective_features.py`) — the
   `similarity_to_model_answer` feature now uses BERT embeddings, so answers
   that paraphrase correctly (different words, same meaning) score fairly.
2. **Extractive summarization** (`bert_extractive_summarizer.py`) — a new,
   separate summary mode alongside BART: it embeds every sentence, finds the
   document centroid, and returns the actual sentences most central to the
   paper's content. Every sentence is a verbatim quote, so there's zero risk
   of the factual drift possible with generated (abstractive) text.
3. **Supporting-evidence highlighting** (`highlight.py`) — finds which
   source sentences best support a generated summary using BERT similarity.
4. **Abstract–body coherence feature** (`feature_extractor.py`) — measures
   how well a paper's abstract reflects its body using BERT similarity.

All four fall back to TF-IDF cosine similarity automatically if BERT can't be
loaded (e.g. no internet on first run to download `bert-base-uncased`), so the
app never breaks — it just degrades to lexical similarity.

**Note:** BERT cosine similarities tend to run higher overall than TF-IDF's
(a known anisotropy effect in un-fine-tuned BERT embeddings), so if you
retrain the models on real labeled data, re-check the feature distributions
in `synthetic_data.py`/`subjective_synthetic.py` against real BERT-derived
values before retraining, for best calibration.

## Important limitation — synthetic training data

No labeled dataset of real graded papers/answers was available, so both
ML models are trained on **synthetic data** generated from transparent,
domain-informed scoring heuristics (see `synthetic_data.py` and
`subjective_synthetic.py`) plus noise. This means:

- Scores should be treated as a **writing-quality / concept-coverage proxy**,
  not an authoritative grade or peer-review verdict.
- To improve accuracy, replace the synthetic data generator with a loader over
  real labeled examples (features via the same `*_features.py` module, targets
  = real grades/scores) and rerun the corresponding `train_*.py` script —
  no other code changes are needed; the app, UI, and explainability pipeline
  stay exactly the same.

## Extending

- **Real datasets**: swap `generate_synthetic_dataset()` / `generate_subjective_dataset()`
  for real data loaders.
- **More MCQ formats**: `mcq_grader.parse_answers()` handles `1. A`, `1: A`,
  `1,A`, `1 - A`; extend the regex for other formats (e.g. CSV upload).
- **Different summarization model**: change `MODEL_NAME` in `summarizer.py`
  (e.g. `facebook/bart-large-cnn` for higher quality, more compute).
