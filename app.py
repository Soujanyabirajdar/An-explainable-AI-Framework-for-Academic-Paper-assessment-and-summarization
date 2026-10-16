"""
app.py
------
Explainable AI Framework for Academic Assessment & Summarization.

Three assessment modes, each explainable in its own way:
  1. Research Paper    -> quality score (SHAP-explained) + abstractive/extractive summary
  2. Subjective Answer  -> grading vs a model answer/rubric (SHAP-explained) + feedback
  3. MCQ Exam           -> objective auto-grading vs an answer key

All three support a document "scanner" (camera capture + OCR) in addition
to typing/uploading, and the app is gated behind a simple login.

Run with:
    streamlit run app.py
"""

import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

import database as db
import pdf_processor as pdfp
import feature_extractor as fx
import synthetic_data as sd
import auth
from explainability import get_explainer, generate_explanation_text
from mcq_grader import parse_answers, grade_mcq, generate_mcq_feedback
from subjective_grader import grade_subjective_answer
from ocr_processor import extract_text_with_ocr, ocr_uploaded_image, tesseract_available

st.set_page_config(page_title="Explainable Academic Assessment AI", page_icon="🎓", layout="wide")
db.init_db()

# --------------------------------------------------------------------------
# Theming
# --------------------------------------------------------------------------

THEMES = {
    "Purple Twilight": {
        "bg_start": "#0F1116", "bg_end": "#14161D",
        "card_bg": "#1A1C24", "card_border": "#2A2D3A",
        "primary": "#6C5CE7", "primary_end": "#341f97",
        "text": "#E8E9ED", "input_bg": "#1E212B",
    },
    "Ocean Blue": {
        "bg_start": "#0B1220", "bg_end": "#0F1B2E",
        "card_bg": "#152238", "card_border": "#22344F",
        "primary": "#2E9CFF", "primary_end": "#0B5FA8",
        "text": "#E6F0FA", "input_bg": "#152238",
    },
    "Forest Green": {
        "bg_start": "#0D1512", "bg_end": "#111C17",
        "card_bg": "#16221C", "card_border": "#243B31",
        "primary": "#2ECC71", "primary_end": "#0E6B3C",
        "text": "#E8F5EC", "input_bg": "#16221C",
    },
    "Sunset": {
        "bg_start": "#1A0F0F", "bg_end": "#241212",
        "card_bg": "#2A1616", "card_border": "#452222",
        "primary": "#FF7849", "primary_end": "#B33A1F",
        "text": "#FBE9E2", "input_bg": "#2A1616",
    },
    "Slate Light": {
        "bg_start": "#F5F6FA", "bg_end": "#EDEFF5",
        "card_bg": "#FFFFFF", "card_border": "#E1E4EC",
        "primary": "#5B6EF5", "primary_end": "#3446C4",
        "text": "#1F2430", "input_bg": "#FFFFFF",
    },
}
DEFAULT_THEME = "Purple Twilight"


def inject_theme_css(theme_name: str):
    t = THEMES.get(theme_name, THEMES[DEFAULT_THEME])
    st.markdown(f"""
    <style>
        .stApp {{ background: linear-gradient(180deg, {t['bg_start']} 0%, {t['bg_end']} 100%); }}
        .stApp, .stApp p, .stApp li, .stApp label {{ color: {t['text']}; }}

        .hero {{
            padding: 1.75rem 2rem; border-radius: 16px; margin-bottom: 1.5rem;
            background: linear-gradient(120deg, {t['primary']} 0%, {t['primary_end']} 100%);
            color: white;
        }}
        .hero h1 {{ margin: 0; font-size: 1.9rem; color: white; }}
        .hero p {{ margin: 0.4rem 0 0 0; opacity: 0.9; font-size: 0.95rem; color: white; }}

        div[data-testid="stMetric"] {{
            background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 12px;
            padding: 0.8rem 1rem;
        }}

        .badge {{
            display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px;
            font-size: 0.8rem; font-weight: 600; margin-right: 0.3rem;
        }}
        .badge-green {{ background: #1f3a24; color: #5fd97a; }}
        .badge-yellow {{ background: #3a3520; color: #e8c547; }}
        .badge-red {{ background: #3a1f1f; color: #f07171; }}

        .section-card {{
            background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 14px;
            padding: 1.2rem 1.4rem; margin-bottom: 1rem;
        }}

        section[data-testid="stSidebar"] {{
            border-right: 1px solid {t['card_border']};
            background: {t['bg_start']};
        }}

        .stButton>button[kind="primary"] {{
            background: linear-gradient(120deg, {t['primary']} 0%, {t['primary_end']} 100%);
            border: none; color: white;
        }}

        .stTextInput input, .stTextArea textarea, .stNumberInput input {{
            background: {t['input_bg']}; color: {t['text']}; border: 1px solid {t['card_border']};
        }}
        div[data-baseweb="select"] > div {{
            background: {t['input_bg']}; border-color: {t['card_border']};
        }}
        .stTabs [data-baseweb="tab"] {{ color: {t['text']}; }}
        .stTabs [aria-selected="true"] {{ color: {t['primary']}; border-color: {t['primary']} !important; }}
        div[data-testid="stExpander"] {{
            background: {t['card_bg']}; border: 1px solid {t['card_border']}; border-radius: 10px;
        }}
    </style>
    """, unsafe_allow_html=True)


if "theme" not in st.session_state:
    st.session_state["theme"] = DEFAULT_THEME

with st.sidebar:
    st.session_state["theme"] = st.selectbox(
        "🎨 Theme", list(THEMES.keys()),
        index=list(THEMES.keys()).index(st.session_state["theme"]),
    )
inject_theme_css(st.session_state["theme"])


def hero(title: str, subtitle: str, icon: str = "🎓"):
    st.markdown(f"""
    <div class="hero">
        <h1>{icon} {title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def score_badge(score: float) -> str:
    if score >= 80:
        return '<span class="badge badge-green">Strong</span>'
    if score >= 60:
        return '<span class="badge badge-yellow">Moderate</span>'
    return '<span class="badge badge-red">Needs work</span>'


def render_score_gauge(score: float, title: str = "Score"):
    color = "#5fd97a" if score >= 80 else "#e8c547" if score >= 60 else "#f07171"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score, 1),
        title={"text": title, "font": {"size": 16}},
        number={"suffix": " / 100", "font": {"size": 30}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#888"},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 60], "color": "#2a1f22"},
                {"range": [60, 80], "color": "#2a2820"},
                {"range": [80, 100], "color": "#1f2a22"},
            ],
        },
    ))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10),
                       paper_bgcolor="rgba(0,0,0,0)", font={"color": "#E8E9ED"})
    st.plotly_chart(fig, width='stretch')


def render_shap_waterfall(explanation: dict, title: str = "Why the model gave this score"):
    contributions = sorted(explanation["contributions"], key=lambda c: abs(c["shap"]))
    labels = [c["description"] for c in contributions]
    values = [c["shap"] for c in contributions]
    colors = ["#f07171" if v < 0 else "#5fd97a" for v in values]

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:+.2f}" for v in values], textposition="outside",
    ))
    fig.update_layout(
        title=f"{title} (SHAP feature contributions)",
        xaxis_title="Contribution to score (+ raises, − lowers)",
        height=max(320, 40 * len(labels)),
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E8E9ED"},
    )
    st.plotly_chart(fig, width='stretch')


def render_scanner(key_prefix: str, label: str = "Scan with camera") -> str:
    """Camera-based scanner: capture one or more page photos, OCR them, and
    return the combined text. Accumulates pages across reruns in session_state."""
    state_key = f"{key_prefix}_scanned_pages"
    if state_key not in st.session_state:
        st.session_state[state_key] = []

    with st.expander(f"📷 {label}", expanded=False):
        if not tesseract_available():
            st.warning("Tesseract OCR engine not found on this system — install it to enable "
                       "scanning (see README.md for OS-specific instructions).")
        photo = st.camera_input("Take a photo of the page", key=f"{key_prefix}_camera")
        if photo is not None:
            if st.button("➕ Add this page", key=f"{key_prefix}_add_page"):
                with st.spinner("Running OCR on the scanned page..."):
                    text = ocr_uploaded_image(photo.getvalue())
                st.session_state[state_key].append(text)
                st.success(f"Page {len(st.session_state[state_key])} added.")
                st.rerun()

        if st.session_state[state_key]:
            st.caption(f"{len(st.session_state[state_key])} page(s) scanned so far.")
            with st.expander("Preview scanned text"):
                st.text("\n\n---\n\n".join(st.session_state[state_key]))
            if st.button("🗑️ Clear scanned pages", key=f"{key_prefix}_clear"):
                st.session_state[state_key] = []
                st.rerun()

    return "\n\n".join(st.session_state[state_key])


def render_omr_scanner(key_prefix: str) -> str:
    """Bubble-sheet (OMR) scanner: capture a photo of a filled bubble sheet,
    auto-detect which bubble is marked per question via OpenCV (not text
    OCR), and return results as 'N. X' text lines -- the same format the
    rest of the MCQ pipeline already expects."""
    state_key = f"{key_prefix}_omr_text"
    if state_key not in st.session_state:
        st.session_state[state_key] = ""

    with st.expander("🔵 Scan a bubble sheet (OMR)", expanded=False):
        st.caption("Detects which bubble is physically filled in from a photo — no typed "
                   "text needed. Works best with good lighting and the sheet flat/fully in frame.")
        col1, col2, col3 = st.columns(3)
        with col1:
            num_q = st.number_input("Number of questions", min_value=1, max_value=200, value=10,
                                     key=f"{key_prefix}_numq")
        with col2:
            num_choices = st.number_input("Choices per question", min_value=2, max_value=8,
                                           value=4, key=f"{key_prefix}_numc")
        with col3:
            num_cols = st.number_input("Question columns on sheet", min_value=1, max_value=4,
                                        value=1, key=f"{key_prefix}_numcols")

        photo = st.camera_input("Take a photo of the filled bubble sheet", key=f"{key_prefix}_camera")
        if photo is not None and st.button("🔍 Detect answers", key=f"{key_prefix}_detect"):
            from omr_processor import detect_bubble_answers, answers_to_text
            with st.spinner("Detecting filled bubbles..."):
                try:
                    result = detect_bubble_answers(photo.getvalue(), int(num_q), int(num_choices), int(num_cols))
                except Exception as e:
                    st.error(f"Could not process the image: {e}")
                    result = None

            if result:
                st.image(result["debug_image"], channels="BGR",
                         caption="Detected marks (green outline = detected answer)", width="stretch")
                if result["flags"]:
                    with st.expander(f"⚠️ {len(result['flags'])} question(s) flagged for review", expanded=True):
                        for q, flag in sorted(result["flags"].items()):
                            st.markdown(f"- Q{q}: **{flag}**")
                st.session_state[state_key] = answers_to_text(result["answers"])
                st.success("Detected — review the answers below before grading; "
                           "you can still hand-edit the text.")

        if st.session_state[state_key]:
            edited = st.text_area("Detected answers (editable)", value=st.session_state[state_key],
                                   height=150, key=f"{key_prefix}_editable")
            st.session_state[state_key] = edited

    return st.session_state[state_key]


# --------------------------------------------------------------------------
# Login gate
# --------------------------------------------------------------------------

def login_gate():
    if st.session_state.get("auth_user"):
        return True

    hero("Explainable Academic Assessment AI",
         "Sign in to assess research papers, grade subjective answers, and auto-grade MCQ exams.")

    tab_login, tab_signup, tab_forgot = st.tabs(["🔑 Log in", "🆕 Create account", "❓ Forgot password"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in", type="primary")
        if submitted:
            user = auth.verify_login(username, password)
            if user:
                st.session_state["auth_user"] = dict(user)
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with tab_signup:
        with st.form("signup_form"):
            new_username = st.text_input("Choose a username")
            new_full_name = st.text_input("Full name (optional)")
            new_password = st.text_input("Choose a password", type="password")
            new_role = st.selectbox("Role", ["teacher", "student", "researcher"])
            new_security_question = st.selectbox("Security question (used to reset your password later)",
                                                   auth.SECURITY_QUESTIONS)
            new_security_answer = st.text_input("Answer")
            signup_submitted = st.form_submit_button("Create account", type="primary")
        if signup_submitted:
            ok, msg = auth.create_user(new_username, new_password, new_full_name, new_role,
                                        new_security_question, new_security_answer)
            if ok:
                st.success(f"{msg} You can now log in from the 'Log in' tab.")
            else:
                st.error(msg)

    with tab_forgot:
        st.caption("Answer your security question to reset your password. There's no email "
                   "recovery in this self-hosted app, so this is the only reset path — choose "
                   "a memorable answer at signup.")

        forgot_username = st.text_input("Username", key="forgot_username")
        if forgot_username:
            question = auth.get_security_question(forgot_username)
            if question is None:
                st.warning("No account found with that username, or it has no security question "
                          "set (accounts created before this feature was added can't self-reset — "
                          "ask whoever manages this app's database to reset it manually).")
            else:
                with st.form("reset_form"):
                    st.markdown(f"**Security question:** {question}")
                    answer = st.text_input("Your answer")
                    new_password = st.text_input("New password", type="password")
                    confirm_password = st.text_input("Confirm new password", type="password")
                    reset_submitted = st.form_submit_button("Reset password", type="primary")
                if reset_submitted:
                    if new_password != confirm_password:
                        st.error("The two passwords don't match.")
                    elif not auth.verify_security_answer(forgot_username, answer):
                        st.error("That answer doesn't match what we have on file.")
                    else:
                        ok, msg = auth.reset_password(forgot_username, new_password)
                        if ok:
                            st.success(f"{msg}")
                        else:
                            st.error(msg)

    return False


if not login_gate():
    st.stop()


# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------

user = st.session_state["auth_user"]
st.sidebar.markdown(f"### 🎓 Explainable Academic AI")
st.sidebar.caption(f"Signed in as **{user['full_name'] or user['username']}** ({user['role']})")
if st.sidebar.button("🚪 Log out"):
    del st.session_state["auth_user"]
    st.rerun()
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Mode",
    ["Research Paper", "Subjective Answer", "MCQ Exam", "History", "About"],
)

# ==========================================================================
# MODE 1: Research Paper
# ==========================================================================

if page == "Research Paper":
    hero("Research Paper Assessment & Summarization",
         "Upload a PDF or scan a physical paper to get an interpretable quality score, "
         "a SHAP-based explanation, and an AI-generated summary.", "📄")

    input_mode = st.radio("Input method", ["📁 Upload PDF", "📷 Scan with camera"], horizontal=True)

    raw_text = ""
    title = None
    filename = None

    if input_mode == "📁 Upload PDF":
        uploaded_file = st.file_uploader("Upload a paper (PDF)", type=["pdf"], key="paper_upload")
        if uploaded_file is not None:
            file_bytes = uploaded_file.read()
            with st.spinner("Extracting text (with automatic OCR fallback for scanned pages)..."):
                extraction = extract_text_with_ocr(file_bytes)
            raw_text = extraction["text"]
            filename = uploaded_file.name
            if extraction["used_ocr"]:
                st.info(f"📷 Detected {extraction['pages_ocred']} scanned page(s) out of "
                        f"{extraction['total_pages']} — used OCR to extract their text.")
    else:
        scanned_text = render_scanner("paper", "Scan physical paper pages with your camera")
        if scanned_text:
            raw_text = scanned_text
            filename = "scanned_paper.txt"

    if raw_text.strip():
        title = pdfp.guess_title(raw_text, fallback=filename or "Untitled")
        st.success(f"Extracted **{len(raw_text.split())}** words from **{title}**")

        with st.expander("Preview extracted text"):
            st.text(raw_text[:3000] + ("..." if len(raw_text) > 3000 else ""))

        tab_assess, tab_summarize = st.tabs(["🔍 Assessment & Explanation", "📝 Summary"])

        with tab_assess:
            if st.button("Run Assessment", type="primary"):
                try:
                    sections = pdfp.split_into_sections(raw_text)
                    body_text = pdfp.get_body_text(sections)
                    features = fx.compute_features(raw_text, sections, body_text)
                    vector = fx.features_to_vector(features)
                    explanation = get_explainer().explain(vector)
                    sub_scores = sd.sub_scores_from_features(features)

                    st.session_state["paper_result"] = {
                        "sections": sections, "features": features,
                        "explanation": explanation, "sub_scores": sub_scores,
                    }
                    st.session_state["paper_title"] = title
                    st.session_state["paper_raw_text"] = raw_text
                    st.session_state["paper_filename"] = filename
                    st.session_state.pop("paper_saved_id", None)
                except Exception as e:
                    st.error("Assessment failed. If this mentions the model file, run "
                             "`python train_model.py` in the project folder and restart the app.")
                    st.exception(e)
                    st.stop()

            if "paper_result" in st.session_state:
                result = st.session_state["paper_result"]
                explanation = result["explanation"]

                gcol, bcol = st.columns([1, 2])
                with gcol:
                    render_score_gauge(explanation["score"], "Overall Quality")
                with bcol:
                    st.markdown(score_badge(explanation["score"]), unsafe_allow_html=True)
                    st.markdown("#### Explanation")
                    st.info(generate_explanation_text(explanation))

                cols = st.columns(4)
                for col, (k, label) in zip(cols, [("clarity", "Clarity"), ("structure", "Structure"),
                                                    ("novelty", "Novelty"), ("rigor", "Rigor")]):
                    col.metric(label, f"{result['sub_scores'][k]:.0f} / 100")

                render_shap_waterfall(explanation)

                with st.expander("Raw extracted features"):
                    st.dataframe(pd.DataFrame([result["features"]]).T.rename(columns={0: "value"}),
                                 width='stretch')
                with st.expander("Detected paper sections"):
                    for sec_name in result["sections"]:
                        st.markdown(f"- **{sec_name.title()}**")

                if st.button("💾 Save assessment to database"):
                    paper_id = db.insert_paper(
                        st.session_state["paper_filename"], st.session_state["paper_title"],
                        st.session_state["paper_raw_text"], result["features"]["word_count"],
                    )
                    db.insert_assessment(
                        paper_id, explanation["score"], result["sub_scores"], result["features"],
                        {"contributions": explanation["contributions"], "base_value": explanation["base_value"]},
                    )
                    st.session_state["paper_saved_id"] = paper_id
                    st.success(f"Saved. Paper ID #{paper_id}")

        with tab_summarize:
            st.caption("Uses a local BART model for abstractive summarization and BERT sentence "
                       "embeddings for extractive summarization. First run downloads both models "
                       "(~700MB combined) and may take a few minutes; subsequent runs are cached.")

            summary_mode = st.radio(
                "Summary type", ["Abstractive (BART — generated text)",
                                  "Extractive (BERT — actual sentences from the paper)"],
                horizontal=True,
            )

            if st.button("Generate Summary"):
                try:
                    sections = pdfp.split_into_sections(raw_text)
                    body_text = pdfp.get_body_text(sections)

                    if summary_mode.startswith("Abstractive"):
                        progress_bar = st.progress(0.0, text="Starting summarization...")

                        def progress_cb(done, total):
                            progress_bar.progress(done / total if total else 1.0,
                                                   text=f"Summarizing chunk {done}/{total}")

                        with st.spinner("Generating abstractive summary..."):
                            from summarizer import summarize
                            sresult = summarize(body_text, progress_callback=progress_cb)
                        progress_bar.empty()
                        st.session_state["summary_result"] = sresult
                        st.session_state["summary_kind"] = "abstractive"
                        st.session_state["summary_used_fallback"] = sresult.get("used_fallback", False)
                    else:
                        with st.spinner("Embedding sentences with BERT and selecting the most central ones..."):
                            from bert_extractive_summarizer import bert_extractive_summary
                            eresult = bert_extractive_summary(body_text, num_sentences=6)
                        st.session_state["summary_result"] = {
                            "summary": eresult["summary"], "chunk_summaries": [], "num_chunks": 0,
                            "selected_sentences": eresult["selected_sentences"],
                        }
                        st.session_state["summary_kind"] = "extractive"
                        st.session_state["summary_used_fallback"] = eresult.get("used_fallback", False)

                    st.session_state["summary_body_text"] = body_text
                except Exception as e:
                    st.error("Summary generation failed unexpectedly.")
                    st.exception(e)
                    st.stop()

            if "summary_result" in st.session_state:
                sresult = st.session_state["summary_result"]
                kind = st.session_state.get("summary_kind", "abstractive")
                if st.session_state.get("summary_used_fallback"):
                    st.warning("Couldn't reach HuggingFace to download the ML summarization model "
                              "(no internet, or it's blocked by a firewall) — used a lighter "
                              "TF-IDF extractive summary instead. Once internet access to "
                              "huggingface.co is available, this will upgrade automatically.")
                st.markdown(f"#### Generated Summary ({'BART, abstractive' if kind == 'abstractive' else 'BERT, extractive'})")
                st.write(sresult["summary"])

                if kind == "abstractive" and sresult["num_chunks"] > 1:
                    with st.expander(f"Chunk-level summaries ({sresult['num_chunks']} chunks)"):
                        for i, cs in enumerate(sresult["chunk_summaries"], 1):
                            st.markdown(f"**Chunk {i}:** {cs}")

                if kind == "extractive":
                    with st.expander("Per-sentence BERT centrality scores"):
                        for s in sresult["selected_sentences"]:
                            st.markdown(f"- *(centrality {s['score']:.2f})* {s['sentence']}")

                from highlight import find_supporting_sentences
                st.markdown("#### Supporting Evidence (Explainability)")
                st.caption("Sentences from the original paper most semantically similar to "
                           "the summary (via BERT embeddings), so you can trace claims back to the source text.")
                supports = find_supporting_sentences(st.session_state["summary_body_text"],
                                                      sresult["summary"], top_k=5)
                for s in supports:
                    st.markdown(f"- *(similarity {s['similarity']:.2f})* {s['sentence']}")

                if "paper_saved_id" in st.session_state:
                    if st.button("💾 Save summary to database"):
                        db.insert_summary(st.session_state["paper_saved_id"], sresult["summary"],
                                           "distilbart-cnn-12-6" if kind == "abstractive" else "bert-extractive")
                        st.success("Summary saved.")
                else:
                    st.caption("Save the assessment first (Assessment tab) to attach the summary "
                               "to the same paper record.")


# ==========================================================================
# MODE 2: Subjective Answer
# ==========================================================================

elif page == "Subjective Answer":
    hero("Subjective Answer Grading",
         "Grade a descriptive/written student answer against a model answer or rubric, "
         "with an explainable score and targeted feedback.", "✍️")

    answer_input_mode = st.radio("Student answer input", ["⌨️ Type / paste", "📷 Scan with camera"],
                                  horizontal=True)
    scanned_answer = ""
    if answer_input_mode == "📷 Scan with camera":
        scanned_answer = render_scanner("subj_answer", "Scan the student's answer sheet")

    with st.form("subjective_form"):
        student_name = st.text_input("Student name (optional)")
        question = st.text_area("Question", height=80,
                                 placeholder="e.g. Explain the process of photosynthesis.")
        col1, col2 = st.columns(2)
        with col1:
            model_answer = st.text_area("Model answer / reference answer", height=200,
                                         placeholder="Paste the ideal/expected answer here.")
        with col2:
            student_answer = st.text_area("Student's answer", height=200, value=scanned_answer,
                                           placeholder="Paste the student's written answer here, "
                                                        "or use the scanner above.")
        extra_keywords_raw = st.text_input(
            "Optional: rubric keywords (comma-separated) — used in addition to terms "
            "auto-extracted from the model answer"
        )
        submitted = st.form_submit_button("Grade Answer", type="primary")

    if submitted:
        if not student_answer.strip():
            st.error("Please provide the student's answer.")
        else:
            extra_keywords = [k.strip() for k in extra_keywords_raw.split(",")] if extra_keywords_raw else []
            try:
                with st.spinner("Grading..."):
                    result = grade_subjective_answer(question, model_answer, student_answer, extra_keywords)
                st.session_state["subj_result"] = result
                st.session_state["subj_inputs"] = {
                    "student_name": student_name, "question": question,
                    "model_answer": model_answer, "student_answer": student_answer,
                }
            except Exception as e:
                st.error("Grading failed. If this mentions the model file, run "
                         "`python train_subjective_model.py` in the project folder and restart the app.")
                st.exception(e)
                st.stop()

    if "subj_result" in st.session_state:
        result = st.session_state["subj_result"]
        explanation = result["explanation"]

        gcol, bcol = st.columns([1, 2])
        with gcol:
            render_score_gauge(explanation["score"], "Answer Score")
        with bcol:
            st.markdown(score_badge(explanation["score"]), unsafe_allow_html=True)
            st.markdown("#### Feedback")
            st.info(result["feedback"])

        render_shap_waterfall(explanation, title="Why the model gave this score")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Expected concepts detected**")
            st.write(", ".join(result["keywords"]) or "—")
        with col2:
            st.markdown("**Missing from the student's answer**")
            st.write(", ".join(result["missing_keywords"]) or "None — all covered!")

        with st.expander("Raw features"):
            st.dataframe(pd.DataFrame([result["features"]]).T.rename(columns={0: "value"}),
                         width='stretch')

        if st.button("💾 Save to database"):
            inputs = st.session_state["subj_inputs"]
            sid = db.insert_subjective_submission(
                inputs["student_name"], inputs["question"], inputs["model_answer"],
                inputs["student_answer"], explanation["score"], result["features"],
                {"contributions": explanation["contributions"], "base_value": explanation["base_value"]},
                result["keywords"], result["missing_keywords"], result["feedback"],
            )
            st.success(f"Saved. Submission ID #{sid}")


# ==========================================================================
# MODE 3: MCQ Exam
# ==========================================================================

elif page == "MCQ Exam":
    hero("MCQ Answer Sheet Grading",
         "Auto-grade a multiple-choice answer sheet against an answer key. "
         "One entry per line, e.g. `1. A`, `2: C`, `3,B`.", "✅")

    sheet_input_mode = st.radio(
        "Student answer sheet input",
        ["⌨️ Type / paste", "📷 Scan typed/printed text (OCR)", "🔵 Scan a bubble sheet (OMR)"],
        horizontal=True,
    )
    scanned_sheet = ""
    if sheet_input_mode == "📷 Scan typed/printed text (OCR)":
        st.caption("Best for clearly printed/typed answer sheets in the `1. A` format.")
        scanned_sheet = render_scanner("mcq_sheet", "Scan the filled answer sheet")
    elif sheet_input_mode == "🔵 Scan a bubble sheet (OMR)":
        st.caption("Best for filled-in circle/bubble answer sheets — detects the physically "
                   "marked bubble per question rather than reading text.")
        scanned_sheet = render_omr_scanner("mcq_omr")

    with st.form("mcq_form"):
        col1, col2 = st.columns(2)
        with col1:
            student_name = st.text_input("Student name (optional)")
        with col2:
            exam_title = st.text_input("Exam title (optional)")

        col_key, col_student = st.columns(2)
        with col_key:
            key_text = st.text_area("Answer key", height=250,
                                     placeholder="1. A\n2. C\n3. B\n4. D\n5. A")
        with col_student:
            student_text = st.text_area("Student's answers", height=250, value=scanned_sheet,
                                         placeholder="1. A\n2. B\n3. B\n4. D\n5. C")
        submitted = st.form_submit_button("Grade Exam", type="primary")

    if submitted:
        answer_key = parse_answers(key_text)
        student_answers = parse_answers(student_text)
        if not answer_key:
            st.error("Could not parse the answer key. Check the format (e.g. `1. A`).")
        else:
            result = grade_mcq(answer_key, student_answers)
            feedback = generate_mcq_feedback(result)
            st.session_state["mcq_result"] = result
            st.session_state["mcq_feedback"] = feedback
            st.session_state["mcq_inputs"] = {"student_name": student_name, "exam_title": exam_title}

    if "mcq_result" in st.session_state:
        result = st.session_state["mcq_result"]
        feedback = st.session_state["mcq_feedback"]

        gcol, bcol = st.columns([1, 2])
        with gcol:
            render_score_gauge(result["score_percent"], "Score %")
        with bcol:
            st.markdown(score_badge(result["score_percent"]), unsafe_allow_html=True)
            st.markdown("#### Feedback")
            st.info(feedback)

        c1, c2, c3 = st.columns(3)
        c1.metric("✅ Correct", result["correct"])
        c2.metric("❌ Incorrect", result["incorrect"])
        c3.metric("➖ Unanswered", result["unanswered"])

        df = pd.DataFrame(result["details"])
        df["is_correct"] = df["is_correct"].map({True: "✅", False: "❌"})
        df = df.rename(columns={"question": "Q#", "correct_answer": "Correct",
                                 "student_answer": "Student", "is_correct": "Result"})
        st.dataframe(df, width='stretch', hide_index=True)

        if st.button("💾 Save to database"):
            inputs = st.session_state["mcq_inputs"]
            mid = db.insert_mcq_submission(inputs["student_name"], inputs["exam_title"], result, feedback)
            st.success(f"Saved. Submission ID #{mid}")


# ==========================================================================
# History (all three types + research-paper leaderboard)
# ==========================================================================

elif page == "History":
    hero("History", "Browse and manage everything you've assessed or graded.", "🗂️")
    hist_type = st.selectbox("Select record type", ["Research Papers", "Subjective Answers", "MCQ Exams"])

    if hist_type == "Research Papers":
        papers = db.get_all_papers()
        if not papers:
            st.info("No papers saved yet.")
        else:
            options = {f"#{p['id']} — {p['title']} ({p['upload_time'][:19]})": p["id"] for p in papers}
            choice = st.selectbox("Select a paper", list(options.keys()))
            paper_id = options[choice]
            paper = db.get_paper(paper_id)
            assessments = db.get_assessments_for_paper(paper_id)
            summaries = db.get_summaries_for_paper(paper_id)

            st.subheader(paper["title"])
            st.caption(f"Filename: {paper['filename']} | Words: {paper['word_count']} | "
                       f"Uploaded: {paper['upload_time'][:19]}")

            if assessments:
                a = assessments[0]
                gcol, bcol = st.columns([1, 2])
                with gcol:
                    render_score_gauge(a["overall_score"], "Overall Quality")
                with bcol:
                    cols = st.columns(2)
                    for col, (k, label) in zip(cols * 2, [("clarity_score", "Clarity"), ("structure_score", "Structure"),
                                                        ("novelty_score", "Novelty"), ("rigor_score", "Rigor")]):
                        col.metric(label, f"{a[k]:.0f} / 100" if a[k] is not None else "—")
                shap_data = json.loads(a["shap_values_json"])
                explanation = {
                    "score": a["overall_score"], "base_value": shap_data["base_value"],
                    "contributions": shap_data["contributions"],
                    "top_positive": sorted(shap_data["contributions"], key=lambda c: c["shap"], reverse=True)[:3],
                    "top_negative": sorted(shap_data["contributions"], key=lambda c: c["shap"])[:3],
                }
                st.info(generate_explanation_text(explanation))
                render_shap_waterfall(explanation)
            else:
                st.warning("No assessment saved for this paper.")

            if summaries:
                st.markdown("#### Saved Summary")
                st.write(summaries[0]["summary_text"])

            if st.button("🗑️ Delete this paper"):
                db.delete_paper(paper_id)
                st.rerun()

        st.markdown("---")
        st.markdown("#### Leaderboard")
        rows = db.get_leaderboard()
        if rows:
            ldf = pd.DataFrame([dict(r) for r in rows]).rename(columns={
                "title": "Title", "overall_score": "Overall", "clarity_score": "Clarity",
                "structure_score": "Structure", "novelty_score": "Novelty", "rigor_score": "Rigor",
            })
            ldf.index = ldf.index + 1
            st.dataframe(ldf[["Title", "Overall", "Clarity", "Structure", "Novelty", "Rigor"]],
                         width='stretch')

    elif hist_type == "Subjective Answers":
        subs = db.get_all_subjective_submissions()
        if not subs:
            st.info("No subjective submissions saved yet.")
        else:
            options = {f"#{s['id']} — {s['student_name'] or 'Unnamed'} "
                       f"({s['created_time'][:19]}) — {s['overall_score']:.1f}/100": s["id"] for s in subs}
            choice = st.selectbox("Select a submission", list(options.keys()))
            sub = db.get_subjective_submission(options[choice])

            st.subheader(f"{sub['student_name'] or 'Unnamed student'} — {sub['overall_score']:.1f}/100")
            st.markdown(f"**Question:** {sub['question']}")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Model answer**")
                st.write(sub["model_answer"] or "—")
            with col2:
                st.markdown("**Student answer**")
                st.write(sub["student_answer"])

            st.info(sub["feedback_text"])
            shap_data = json.loads(sub["shap_values_json"])
            explanation = {
                "score": sub["overall_score"], "base_value": shap_data["base_value"],
                "contributions": shap_data["contributions"],
            }
            render_shap_waterfall(explanation)

            missing = json.loads(sub["missing_keywords_json"] or "[]")
            st.markdown("**Missing concepts:** " + (", ".join(missing) if missing else "None"))

            if st.button("🗑️ Delete this submission"):
                db.delete_subjective_submission(sub["id"])
                st.rerun()

    else:  # MCQ Exams
        subs = db.get_all_mcq_submissions()
        if not subs:
            st.info("No MCQ submissions saved yet.")
        else:
            options = {f"#{s['id']} — {s['student_name'] or 'Unnamed'} — {s['exam_title'] or 'Exam'} "
                       f"({s['score_percent']:.1f}%)": s["id"] for s in subs}
            choice = st.selectbox("Select a submission", list(options.keys()))
            sub = db.get_mcq_submission(options[choice])

            st.subheader(f"{sub['student_name'] or 'Unnamed student'} — {sub['exam_title'] or 'Exam'}")
            render_score_gauge(sub["score_percent"], "Score %")
            st.caption(f"{sub['correct']}/{sub['total']} correct")
            st.info(sub["feedback_text"])

            details = json.loads(sub["details_json"])
            ddf = pd.DataFrame(details)
            if not ddf.empty:
                ddf["is_correct"] = ddf["is_correct"].map({True: "✅", False: "❌"})
                ddf = ddf.rename(columns={"question": "Q#", "correct_answer": "Correct",
                                           "student_answer": "Student", "is_correct": "Result"})
                st.dataframe(ddf, width='stretch', hide_index=True)

            if st.button("🗑️ Delete this submission"):
                db.delete_mcq_submission(sub["id"])
                st.rerun()


# ==========================================================================
# About
# ==========================================================================

else:
    hero("About this project", "How the explainability, scanning, and auth pieces fit together.", "ℹ️")
    st.markdown("""
An **explainable AI framework** for three academic assessment tasks, all following the
same principle: every score comes with a transparent, human-readable explanation.

### 1. Research Papers
- **Feature extraction** (`feature_extractor.py`): readability, structure completeness,
  citation density, lexical diversity, abstract–body coherence (via BERT), etc.
- **Model**: `RandomForestRegressor` trained on a synthetic-but-principled dataset
  (`synthetic_data.py`) encoding reviewer heuristics — no labeled corpus was available.
- **Summarization**: local abstractive summarization (DistilBART) or extractive
  summarization (BERT sentence centrality), plus BERT-based sentence highlighting to
  trace the summary back to source text.

### 2. Subjective (Descriptive) Answers
- **Feature extraction** (`subjective_features.py`): keyword/concept coverage, BERT
  semantic similarity to a model answer, answer length appropriateness, clarity.
- **Model**: a separate `RandomForestRegressor` (`subjective_synthetic.py` +
  `train_subjective_model.py`) trained the same way, sharing the same SHAP explainability
  engine (`explainability.py`) as the paper model.
- **Feedback**: automatically generated, naming specifically which expected concepts were
  missing from the student's answer.

### 3. MCQ Exams
- **Objective, rule-based grading** (`mcq_grader.py`): no ML needed since correctness is
  unambiguous — the answer key is compared directly to student responses.

### Scanning (OCR)
- Uploaded PDFs are checked page-by-page (`ocr_processor.py`); any page without a usable
  text layer is automatically rasterized and run through Tesseract OCR.
- A live camera scanner (`st.camera_input`) lets you physically scan pages — papers,
  written answers, or filled answer sheets — directly in the browser.
- Requires the Tesseract OCR engine installed on the host machine (see README.md).

### Accounts
- Simple username/password login (`auth.py`), passwords hashed with salted PBKDF2-HMAC-SHA256,
  never stored in plain text.

### Storage
All results are persisted in SQLite (`database.py`) and browsable under **History**.

### Important caveat
The research-paper and subjective-answer models are trained on **synthetic data** encoding
plausible grading/reviewing heuristics, not real ground-truth grades. Treat their scores as a
**writing-quality / concept-coverage proxy**, not an authoritative verdict — and retrain
(`train_model.py` / `train_subjective_model.py`) on real labeled data when available, using
the exact same feature extraction and explainability pipeline.
""")

