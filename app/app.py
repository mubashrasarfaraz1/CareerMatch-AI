"""CareerMatch AI Streamlit application."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.career_engine import (
    explain_prediction,
    load_model_metadata,
    predict_careers,
)
from app.chatbot import build_analysis_summary, generate_chat_response, get_gemini_config
from app.report_generator import generate_career_report
from app.skill_engine import (
    analyze_skill_gap,
    extract_pdf_text,
    learning_priorities,
    load_career_profiles,
    load_skill_dictionary,
    load_skill_frequency,
)


MODELS_DIR = PROJECT_ROOT / "models"
STYLES_PATH = Path(__file__).with_name("styles.css")
ASSETS_DIR = Path(__file__).with_name("assets")

PAGES = [
    "Home",
    "Resume Analyzer",
    "Career Dashboard",
    "Skill Gap Analysis",
    "Explainable AI",
    "AI Career Assistant",
    "Downloadable Career Report",
    "Model Performance & About",
]

CAREERS = [
    "Business Analyst",
    "Database",
    "ETL Developer",
    "Java Developer",
    "Testing",
]

CAREER_WIDGET_KEYS = (
    "dashboard_career",
    "skill_gap_career",
    "chat_career",
    "report_career",
)

CAREER_ART = {
    "Java Developer": "java-developer.svg",
    "Database": "database.svg",
    "Business Analyst": "business-analyst.svg",
    "Testing": "testing.svg",
    "ETL Developer": "etl-developer.svg",
}

SAMPLE_RESUME = """Alex Morgan
Junior Software Developer

I build Java REST API services with Maven and Docker. I use Agile practices,
AWS cloud deployments, microservices, and CI/CD workflows while collaborating
on team projects.

Projects:
- Built and documented a Java service with Maven and Docker.
- Collaborated in an Agile team and deployed workloads to AWS.
- Supported microservices and CI/CD delivery workflows.
"""


st.set_page_config(
    page_title="CareerMatch AI",
    page_icon=str(ASSETS_DIR / "careermatch-logo.svg"),
    layout="wide",
    initial_sidebar_state="auto",
)

if STYLES_PATH.exists():
    st.markdown(f"<style>{STYLES_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "Home"
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "selected_career" not in st.session_state:
    st.session_state.selected_career = CAREERS[0]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "gemini_consent_saved" not in st.session_state:
    st.session_state.gemini_consent_saved = False


def render_header(title: str, intro: str) -> None:
    st.markdown(f'<h1 class="page-heading">{title}</h1>', unsafe_allow_html=True)
    st.markdown(f'<p class="page-intro">{intro}</p>', unsafe_allow_html=True)


def render_section_title(title: str) -> None:
    st.markdown(f'<h2 class="section-title">{title}</h2>', unsafe_allow_html=True)


def image_data_uri(name: str) -> str:
    image_path = ASSETS_DIR / name
    content = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime = "image/jpeg" if name.endswith(".jpg") else "image/svg+xml"
    return f"data:{mime};base64,{content}"


def navigate_to(page: str) -> None:
    st.session_state.page = page


def reset_career_widgets() -> None:
    for key in CAREER_WIDGET_KEYS:
        st.session_state.pop(key, None)


def sync_selected_career(source_key: str) -> None:
    st.session_state.selected_career = st.session_state[source_key]
    for key in CAREER_WIDGET_KEYS:
        if key != source_key:
            st.session_state.pop(key, None)


def sync_gemini_consent() -> None:
    st.session_state.gemini_consent_saved = st.session_state.gemini_consent_widget


def load_sample_analysis() -> None:
    state = st.session_state
    if not state.get("sample_active"):
        previous = (state.analysis, state.selected_career, state.chat_history)
        try:
            with st.spinner("Analyzing Alex Morgan’s sample resume..."):
                run_analysis(SAMPLE_RESUME)
        except Exception as exc:
            st.error(f"Could not open the sample resume: {exc}")
            st.stop()
        if previous[0] is not None:
            state.previous_results = previous
        state.sample_active = True
    navigate_to("Career Dashboard")


def restore_results() -> None:
    state = st.session_state
    state.analysis, state.selected_career, state.chat_history = state.pop("previous_results")
    state.pop("sample_active", None)
    reset_career_widgets()
    navigate_to("Career Dashboard")


@st.dialog("CareerMatch AI Help")
def show_help_dialog() -> None:
    st.markdown(
        "### Frequently asked questions\n\n"
        "**What does CareerMatch AI analyze?**\n\n"
        "It compares resume text with a saved TF-IDF/SVM career model and "
        "career skill profiles. It does not verify employment history or expertise.\n\n"
        "**Which resume formats are supported?**\n\n"
        "Text-based PDF files and pasted resume text are supported. Image-only "
        "PDFs require OCR and are not analyzed.\n\n"
        "**How is Gemini used?**\n\n"
        "Gemini is optional. The app sends only a minimized analysis summary "
        "and chat messages after you give consent."
    )


@st.dialog("Privacy & Data Handling")
def show_privacy_dialog() -> None:
    st.markdown(
        "### Your resume stays in your session\n\n"
        "Resume text and uploaded PDFs are processed locally by this Streamlit "
        "application. The original resume is not sent to Gemini.\n\n"
        "When you opt in to the AI Career Assistant, a minimized career-analysis "
        "summary and your chat messages are sent to Google Gemini. Personal "
        "contact details are excluded from that summary.\n\n"
        "The app stores analysis in Streamlit session state for the current "
        "browser session. Results are guidance, not verified career suitability."
    )


@st.dialog("Terms of Use")
def show_terms_dialog() -> None:
    st.markdown(
        "### CareerMatch AI terms\n\n"
        "CareerMatch AI provides educational career guidance based on saved "
        "machine-learning artifacts and observed skill frequencies. It does not "
        "guarantee employment, career suitability, or skill proficiency.\n\n"
        "Use results as a starting point for self-assessment and professional "
        "advice. The app does not provide legal, financial, or employment "
        "certification."
    )


def render_utility_header() -> None:
    with st.container(key="cmTools", horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
        if st.button("Help / FAQ", key="utility_help", type="tertiary"):
            show_help_dialog()
        if st.button("Privacy", key="utility_privacy", type="tertiary"):
            show_privacy_dialog()
        if st.button("Use sample", key="utility_sample"):
            load_sample_analysis()
            st.rerun()


def handle_resume_submission(resume_text: str, redirect: bool = False) -> bool:
    try:
        with st.spinner("Reading your resume and mapping your career strengths..."):
            run_analysis(resume_text)
            st.session_state.pop("sample_active", None)
            st.session_state.pop("previous_results", None)
    except ValueError as exc:
        st.error(str(exc))
        return False
    except FileNotFoundError as exc:
        st.error(f"Required backend artifact is missing: {exc}")
        return False
    except Exception as exc:
        st.error(f"Analysis could not be completed: {exc}")
        return False

    st.success("Your career analysis is ready.")
    if redirect:
        st.session_state.page = "Career Dashboard"
        st.rerun()
    return True


def render_empty_state(title: str, message: str, preview: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
          <div class="empty-state-icon" aria-hidden="true"><img width="44" src="{image_data_uri('careermatch-logo.svg')}" alt=""></div>
          <div>
            <span class="brand-chip">Demonstration preview</span>
            <h2>{html.escape(title)}</h2>
            <p>{html.escape(message)}</p>
            <p class="empty-preview">{html.escape(preview)}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    columns = st.columns(3)
    if columns[0].button("Upload Resume", key=f"empty_upload_{title}", width="stretch"):
        st.session_state.page = "Resume Analyzer"
        st.rerun()
    if columns[1].button("Try Sample Resume", key=f"empty_sample_{title}", width="stretch"):
        load_sample_analysis()
        st.rerun()
    columns[2].caption("Sample data is labeled and never replaces an existing real analysis.")


def render_skill_chips(skills: list[str], css_class: str = "") -> None:
    if not skills:
        st.caption("None")
        return
    chips = "".join(
        f'<span class="skill-chip {css_class}">{html.escape(skill)}</span>'
        for skill in skills
    )
    st.markdown(chips, unsafe_allow_html=True)


def run_analysis(resume_text: str) -> None:
    cleaned = " ".join(resume_text.split())
    if len(cleaned) < 40 or len(cleaned.split()) < 10:
        raise ValueError(
            "The resume contains too little information. Please paste at least "
            "a short summary with skills, experience, or projects."
        )
    words = re.findall(r"[a-zA-Z0-9+#.-]+", cleaned.lower())
    unique_words = set(words)
    if len(unique_words) < 8 or (
        len(unique_words) < 25 and len(unique_words) / max(len(words), 1) < 0.20
    ):
        raise ValueError(
            "The text looks too repetitive to analyze as a resume. Please paste "
            "a real summary with distinct skills, experience, or projects."
        )

    recommendations = predict_careers(cleaned, limit=3)
    profiles = load_career_profiles()
    dictionary = load_skill_dictionary()
    frequency = load_skill_frequency()
    skill_gaps = {
        career: analyze_skill_gap(cleaned, career, dictionary, profiles)
        for career in CAREERS
    }
    priorities = {
        career: learning_priorities(gap["missing_skills"], career, frequency)
        for career, gap in skill_gaps.items()
    }
    explanation = explain_prediction(cleaned, top_n=12)

    st.session_state.analysis = {
        "recommendations": recommendations,
        "skill_gaps": skill_gaps,
        "learning_priorities": priorities,
        "explanation": explanation,
    }
    st.session_state.selected_career = recommendations[0]["career"]
    reset_career_widgets()
    st.session_state.chat_history = []


def page_home() -> None:
    hero_image = image_data_uri("career-desk.jpg")
    st.markdown(
        f'<section class="landing"><div class="intro-copy">'
        f'<div class="signature"><img src="{image_data_uri("careermatch-logo.svg")}" alt="">CareerMatch AI</div>'
        '<h1>Your skills.<br>Your <em>potential.</em><br>Your future.</h1>'
        '<p>Find your top three career matches and see which skills to build next.</p></div>'
        f'<img class="portrait" src="{hero_image}" alt="Graduate reviewing her resume beside a laptop"></section>',
        unsafe_allow_html=True,
    )
    with st.container(key="cmUpload", border=True):
        st.markdown("#### Start with your resume")
        upload_tab, paste_tab = st.tabs(["Upload a PDF", "Paste resume text"])
        with upload_tab:
            home_pdf = st.file_uploader(
                "Drop a text-based PDF resume here",
                type=["pdf"],
                key="home_resume_pdf",
                help="Scanned image-only PDFs are not supported.",
            )
            if st.button("→ Analyze My Resume", type="primary", key="home_analyze_pdf"):
                try:
                    resume_text = extract_pdf_text(home_pdf)
                    handle_resume_submission(resume_text)
                except ValueError as exc:
                    st.error(str(exc))
        with paste_tab:
            if "home_resume_text" not in st.session_state:
                st.session_state.home_resume_text = ""
            if st.button("Use sample Java resume", key="home_load_sample"):
                st.session_state.home_resume_text = SAMPLE_RESUME
            st.text_area(
                "Paste your resume or professional summary",
                height=150,
                key="home_resume_text",
                placeholder="Include skills, experience, projects, and tools you have used...",
                label_visibility="collapsed",
            )
            if st.button("→ Analyze My Resume", type="primary", key="home_analyze_text"):
                handle_resume_submission(st.session_state.home_resume_text)

    if st.session_state.analysis is not None:
        primary_career = html.escape(st.session_state.analysis["recommendations"][0]["career"])
        st.markdown(
            f'<div class="notice">Latest analysis: <b>{primary_career}</b> is your top-ranked career. '
            'Your original resume is not included in the analysis summary.</div>',
            unsafe_allow_html=True,
        )
        if st.button("→ View Career Dashboard", type="primary"):
            st.session_state.page = "Career Dashboard"
            st.rerun()

    render_section_title("Explore career paths")
    career_cards = [
        ("Java Developer", "Build dependable applications and services."),
        ("Database", "Design and maintain the systems behind information."),
        ("Business Analyst", "Translate business needs into clear solutions."),
        ("Testing", "Raise product quality through thoughtful testing."),
        ("ETL Developer", "Move and transform data into useful insight."),
    ]
    tiles = "".join(
        f'<article class="path-tile"><img src="{image_data_uri(CAREER_ART[career])}" alt="">'
        f'<h3>{career}</h3><p>{description}</p></article>'
        for career, description in career_cards
    )
    st.markdown(f'<div class="path-grid">{tiles}</div>', unsafe_allow_html=True)

    render_section_title("Model performance")
    try:
        metadata = load_model_metadata()
        evaluation = pd.read_csv(MODELS_DIR / "final_model_evaluation.csv")
        svm_accuracy = evaluation.loc[evaluation["Model"] == "SVM", "Accuracy"].iloc[0]
        skill_count = len(load_skill_dictionary())
        stats = [
            (f"{metadata['total_records']:,}", "Resume records"),
            (f"{svm_accuracy:.2%}", "SVM test accuracy"),
            (str(skill_count), "Recognized skills"),
            (str(len(CAREERS)), "Career categories"),
        ]
    except (FileNotFoundError, KeyError, IndexError) as exc:
        st.error(f"Project statistics could not be loaded: {exc}")
        stats = []
    stat_items = "".join(
        f'<div class="stat-item"><strong>{html.escape(value)}</strong>'
        f'<span>{html.escape(label)}</span></div>'
        for value, label in stats
    )
    st.markdown(
        f'<div class="stats-strip">{stat_items}</div>',
        unsafe_allow_html=True,
    )

    render_section_title("A clearer path, in three steps")
    steps = [
        ("01", "Share your resume", "Upload a text-based PDF or paste your experience."),
        ("02", "Explore your matches", "Review career rankings, skill overlaps, and model explanations."),
        ("03", "Make your next move", "Prioritize learning and download a personal report."),
    ]
    step_markup = "".join(
        f'<div class="step"><b>{number}</b><div><h3>{title}</h3><p>{description}</p></div></div>'
        for number, title, description in steps
    )
    st.markdown(f'<div class="process">{step_markup}</div>', unsafe_allow_html=True)

    render_section_title("Explore your results")
    with st.container(key="cmFeatures"):
        features = [
            ("Career matches", "Compare your top three roles.", "work_outline", PAGES[2]),
            ("Skill gaps", "See which skills to build.", "checklist", PAGES[3]),
            ("Why this role?", "Explore the keywords behind your result.", "search", PAGES[4]),
            ("Career report", "Save your results as a PDF.", "description", PAGES[6]),
        ]
        for col, (title, note, icon, page) in zip(st.columns(4), features):
            col.button(title, icon=f":material/{icon}:", key="feature_" + icon,
                       on_click=navigate_to, args=(page,), width="stretch")
            col.caption(note)

    with st.container(key="cmAssistant"):
        left, right = st.columns([3, 2], vertical_alignment="center")
        with left:
            st.markdown('<h2>What should I learn next?</h2><p>Ask for a study plan, interview practice or a project idea.</p>', unsafe_allow_html=True)
            if st.button("Explore the AI Career Assistant"):
                st.session_state.page = "AI Career Assistant"
                st.rerun()
        right.markdown('<div class="assistant-note"><b>What gets shared?</b><p>With your consent, Gemini receives your messages and an analysis summary. Your original file stays out of the chat.</p></div>', unsafe_allow_html=True)


def page_resume_analyzer() -> None:
    render_header(
        "Resume Analyzer",
        "Upload a text-based PDF or paste resume text. Analysis stays in this session.",
    )
    uploaded, pasted = st.tabs(["Upload PDF", "Paste resume text"])

    with uploaded:
        pdf_file = st.file_uploader(
            "Drop your PDF here, or browse files",
            type=["pdf"],
            key="analyzer_resume_pdf",
            help="Scanned image-only PDFs cannot be analyzed without OCR.",
        )
        st.caption("PDF only · Text-based files work best · Your original file is not sent to Gemini.")
        if st.button("→ Analyze PDF Resume", type="primary", key="analyze_pdf"):
            try:
                handle_resume_submission(extract_pdf_text(pdf_file), redirect=True)
            except ValueError as exc:
                st.error(str(exc))
    with pasted:
        if "resume_text" not in st.session_state:
            st.session_state.resume_text = ""
        if st.button("Load fictional sample", key="analyzer_load_sample"):
            st.session_state.resume_text = SAMPLE_RESUME
        st.text_area(
            "Resume text",
            height=260,
            key="resume_text",
            placeholder="Paste your professional summary, experience, skills, and projects...",
        )
        if st.button("→ Analyze Pasted Resume", type="primary", key="analyze_text"):
            handle_resume_submission(st.session_state.resume_text, redirect=True)

    st.markdown(
        '<div class="notice">The original resume text is never sent to the Gemini API. '
        'Only a minimized analysis summary is sent when you opt in.</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.analysis is not None:
        if st.button("→ View Career Dashboard"):
            st.session_state.page = "Career Dashboard"
            st.rerun()


def require_analysis(
    title: str = "No analysis available yet",
    message: str = "Add a resume to unlock this feature.",
    preview: str = "A personalized dashboard will appear after resume analysis.",
) -> dict | None:
    if st.session_state.analysis is None:
        render_empty_state(
            title,
            message,
            preview,
        )
        return None
    return st.session_state.analysis


def page_career_dashboard() -> None:
    render_header(
        "Career Dashboard",
        "Review the strongest career matches and the skills behind your profile.",
    )
    analysis = require_analysis(
        "Career Dashboard Preview",
        "Upload a resume to see your top three career matches and skill snapshot.",
        "Example: Java Developer may rank first, with matched and missing reference skills shown separately.",
    )
    if analysis is None:
        return

    recommendations = analysis["recommendations"]
    primary = recommendations[0]
    st.markdown(
        f'<div class="hero" style="min-height:0"><div class="hero-copy">'
        f'<span class="brand-chip">Your leading career path</span>'
        f"<h1>{html.escape(primary['career'])}</h1>"
        f"<p>Ranked first using skill-profile overlap and the saved SVM model. This is a relative ranking, "
        f"not a probability or a measure of guaranteed suitability.</p></div>"
        f'<div class="hero-art"><div class="card"><span class="icon-tile">01</span>'
        f"<h3>Start with what you know</h3><p>Explore your skills and decide which gaps matter for your own goals.</p></div></div></div>",
        unsafe_allow_html=True,
    )

    render_section_title("Career paths to explore")
    recommendation_columns = st.columns(3)
    for column, recommendation in zip(recommendation_columns, recommendations):
        with column:
            st.markdown(
                f'<div class="card career-card"><img src="{image_data_uri(CAREER_ART[recommendation["career"]])}" alt="">'
                f'<div class="career-card-copy"><span class="brand-chip">0{recommendation["rank"]} · Career match</span>'
                f'<h3>{html.escape(recommendation["career"])}</h3>'
                '<p>One of your strongest relative matches. Review the skills behind this path.</p></div></div>',
                unsafe_allow_html=True,
            )

    render_section_title("Your skill snapshot")
    selected = st.selectbox(
        "Explore a career's skill gap",
        CAREERS,
        index=CAREERS.index(st.session_state.selected_career),
        key="dashboard_career",
        on_change=sync_selected_career,
        args=("dashboard_career",),
    )
    gap = analysis["skill_gaps"][selected]

    metric_columns = st.columns(3)
    metric_data = [
        ("◉", "Skill match", f"{gap['match_percentage']:.1f}%"),
        ("↔", "Jaccard similarity", f"{gap['jaccard_similarity']:.4f}"),
        ("✓", "Detected skills", str(len(gap["detected_skills"]))),
    ]
    for column, (icon, label, value) in zip(metric_columns, metric_data):
        with column:
            st.markdown(
                f'<div class="metric-card"><span class="icon-tile">{icon}</span>'
                f'<strong>{value}</strong><span>{label}</span></div>',
                unsafe_allow_html=True,
            )

    chart_data = pd.DataFrame(
        {
            "Category": ["Matched reference skills", "Missing reference skills"],
            "Skills": [
                len(gap["matched_skills"]),
                len(gap["missing_skills"]),
            ],
        }
    )
    chart = px.pie(
        chart_data,
        names="Category",
        values="Skills",
        hole=0.58,
        color="Category",
        color_discrete_map={
            "Matched reference skills": "#18764A",
            "Missing reference skills": "#E8862D",
        },
    )
    chart.update_layout(
        height=320,
        margin=dict(t=20, b=10, l=10, r=10),
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#000000"),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    chart.update_traces(
        textinfo="value",
        textfont=dict(color="#000000", size=14),
        hovertemplate="%{label}: %{value} skills<extra></extra>",
        sort=False,
    )
    chart.add_annotation(
        text=f"<b>{gap['match_percentage']:.1f}%</b><br><span style='font-size:11px'>matched</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=22, color="#000000"),
    )
    chart_column, skill_column = st.columns([0.85, 1.15])
    with chart_column:
        st.plotly_chart(chart, width="stretch")
        st.markdown(
            '<div class="chart-legend">'
            '<span><i class="legend-swatch matched-swatch"></i>Matched reference skills</span>'
            '<span><i class="legend-swatch missing-swatch"></i>Missing reference skills</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    skill_columns = st.columns(2)
    with skill_columns[0]:
        st.markdown("#### Matched skills")
        render_skill_chips(gap["matched_skills"], "matched")
    with skill_columns[1]:
        st.markdown("#### Skills not detected")
        render_skill_chips(gap["missing_skills"], "missing")
    with skill_column:
        st.markdown("#### Additional skills in your resume")
        render_skill_chips(gap["additional_skills"])


def page_skill_gap() -> None:
    render_header(
        "Skill Gap Analysis",
        "Compare your resume with the saved career profile and observed job skill frequencies.",
    )
    analysis = require_analysis(
        "Skill Gap Preview",
        "Upload a resume to compare detected skills with a career profile.",
        "Example: matched skills appear in green; skills not detected appear in amber.",
    )
    if analysis is None:
        return

    selected = st.selectbox(
        "Career profile",
        CAREERS,
        index=CAREERS.index(st.session_state.selected_career),
        key="skill_gap_career",
        on_change=sync_selected_career,
        args=("skill_gap_career",),
    )
    gap = analysis["skill_gaps"][selected]
    priorities = analysis["learning_priorities"][selected]

    st.markdown(
        '<div class="notice">Skills are detected through text matching, not verified '
        'proficiency. Related skills may overlap. Reference profiles represent '
        'historically mentioned skills, not universal job requirements.</div>',
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(2)
    metric_columns[0].metric("Skill match", f"{gap['match_percentage']:.1f}%")
    metric_columns[1].metric("Jaccard similarity", f"{gap['jaccard_similarity']:.3f}")

    skill_columns = st.columns(2)
    with skill_columns[0]:
        st.markdown("#### Matched skills")
        render_skill_chips(gap["matched_skills"], "matched")
    with skill_columns[1]:
        st.markdown("#### Skills not detected")
        render_skill_chips(gap["missing_skills"], "missing")

    st.markdown("#### Additional detected skills")
    render_skill_chips(gap["additional_skills"])

    if priorities:
        render_section_title("Skill frequency in the saved dataset")
        priority_frame = pd.DataFrame(priorities)
        priority_chart = px.bar(
            priority_frame.head(10),
            x="percentage",
            y="skill",
            orientation="h",
            labels={"percentage": "Observed skill frequency (%)", "skill": "Skill"},
            color_discrete_sequence=["#E6C744"],
        )
        priority_chart.update_layout(
            height=max(245, 48 * min(10, len(priorities)) + 65),
            yaxis={"categoryorder": "total ascending", "automargin": True},
            margin=dict(l=30, r=20, t=20, b=30),
            font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#000000"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(priority_chart, width="stretch")

    render_section_title("Your learning roadmap")
    if priorities:
        for index, item in enumerate(priorities[:10], start=1):
            frequency = (
                f"{item['percentage']:.2f}% of relevant postings"
                if item["percentage"] > 0
                else "No saved frequency recorded"
            )
            phase = "Start here" if index <= 3 else ("Build next" if index <= 6 else "Then explore")
            st.markdown(
                f'<div class="priority"><b>{index:02d} &nbsp; {html.escape(item["skill"])}</b>'
                f'<span>{phase}</span><span>{frequency}</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.success("No missing reference skills were identified for this profile. Keep building depth and evidence in your matched skills.")


def page_explainable_ai() -> None:
    render_header(
        "Explainable AI",
        "Understand how TF-IDF keywords and SVM coefficient differences influenced the ranking.",
    )
    analysis = require_analysis(
        "Explainable AI Preview",
        "Upload a resume to see which TF-IDF keywords support a career ranking.",
        "Example: contribution bars explain relative keyword support, not probability.",
    )
    if analysis is None:
        return

    explanation = analysis["explanation"]
    st.markdown(
        f'<div class="hero" style="min-height:0;margin-bottom:1.2rem"><div class="hero-copy">'
        f'<span class="brand-chip">A look inside the model</span>'
        f'<h1>{html.escape(explanation["top_career"])}</h1>'
        f'<p>Ranked above {html.escape(explanation["second_career"])} using skill-profile overlap and the saved SVM model. '
        f'The terms below show positive TF-IDF contributions in this top-versus-second comparison.</p>'
        f'</div><div class="hero-art"><div class="card"><span class="icon-tile">✦</span>'
        f'<h3>Not a confidence score</h3><p>Keyword contributions help explain a relative ranking; they are not probabilities.</p></div></div></div>',
        unsafe_allow_html=True,
    )

    if explanation["keywords"]:
        render_section_title("Keywords supporting the top ranking")
        keyword_frame = pd.DataFrame(explanation["keywords"])
        chart = px.bar(
            keyword_frame,
            x="contribution",
            y="keyword",
            orientation="h",
            labels={"contribution": "Contribution strength", "keyword": "Keyword"},
            color_discrete_sequence=["#E6C744"],
        )
        chart.update_layout(
            height=470,
            yaxis={"categoryorder": "total ascending"},
            margin=dict(l=30, r=20, t=20, b=30),
            font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#000000"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(chart, width="stretch")
    else:
        render_empty_state(
            "No strong keyword contributors",
            "The resume did not contain enough matching TF-IDF features to produce a clear chart.",
            "A valid resume should contain enough recognizable TF-IDF features to produce supporting keywords.",
        )

    render_section_title("How to read this")
    st.markdown(
        '<div class="card"><p>'
        "The SVM learns a coefficient for every TF-IDF feature and career. "
        "For the top two careers, the app subtracts the second career's coefficients "
        "from the first career's coefficients, then multiplies that difference by "
        'the resume\'s TF-IDF values. Larger positive values indicate stronger '
        'support from a keyword. This is a local explanation of the model ranking, '
        'not a causal claim or a probability.</p></div>',
        unsafe_allow_html=True,
    )


def practice_lines(value: str) -> str:
    parts = re.split(r"(?:^|\s+)\d{1,2}[.)]\s+|\n+", value.strip())
    return "<br>".join(html.escape(p.strip()) for p in parts if p.strip()) if len(parts) < 3 else "<br>".join(
        f"{i}. {html.escape(p)}" for i, p in enumerate((p.strip() for p in parts if p.strip()), 1)
    )


def render_chat_assistant_message(content: str) -> None:
    try:
        roadmap = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        st.markdown(content)
        return

    if not isinstance(roadmap, dict):
        st.markdown(content)
        return
    response_type = roadmap.get("response_type")
    if response_type == "conversation":
        if set(roadmap) != {"response_type", "answer"} or not isinstance(
            roadmap["answer"], str
        ):
            st.markdown(content)
            return
        st.markdown(roadmap["answer"])
        return

    roadmap_fields = {
        "response_type",
        "learning_priorities",
        "reason",
        "suggested_exercise",
        "learning_order",
        "skill_details",
    }
    if (
        response_type != "roadmap"
        or set(roadmap) != roadmap_fields
    ):
        st.markdown(content)
        return

    details = roadmap["skill_details"]
    learning_order = roadmap["learning_order"]
    detail_fields = {
        "skill",
        "why_learn",
        "what_to_practice",
        "practical_project",
    }
    if (
        not isinstance(roadmap["reason"], str)
        or not isinstance(roadmap["suggested_exercise"], str)
        or not isinstance(roadmap["learning_priorities"], list)
        or not all(
            isinstance(skill, str) for skill in roadmap["learning_priorities"]
        )
        or not isinstance(learning_order, list)
        or not all(isinstance(skill, str) for skill in learning_order)
        or not isinstance(details, list)
        or not all(
            isinstance(detail, dict)
            and set(detail) == detail_fields
            and all(isinstance(value, str) for value in detail.values())
            for detail in details
        )
    ):
        st.markdown(content)
        return

    reason = html.escape(roadmap["reason"])
    exercise = html.escape(roadmap["suggested_exercise"])
    st.markdown(
        '<div class="card chatbot-roadmap-summary">'
        "<h3>Your learning roadmap</h3>"
        f"<p><strong>Why this roadmap:</strong> {reason}</p>"
        f"<p><strong>Suggested exercise:</strong> {exercise}</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    escaped_order = " &rarr; ".join(html.escape(skill) for skill in learning_order)
    st.markdown(f"**Learning order:** {escaped_order}", unsafe_allow_html=True)

    details_by_skill = {detail["skill"]: detail for detail in details}
    ordered_details = [
        details_by_skill[skill]
        for skill in learning_order
        if skill in details_by_skill
    ]
    ordered_details.extend(
        detail for detail in details if detail["skill"] not in learning_order
    )

    for start in range(0, len(ordered_details), 2):
        columns = st.columns(2)
        for column, detail in zip(columns, ordered_details[start : start + 2]):
            with column:
                st.markdown(
                    '<div class="card chatbot-roadmap-card">'
                    f"<h3>{html.escape(detail['skill'])}</h3>"
                    f"<p><strong>Why learn it</strong><br>"
                    f"{html.escape(detail['why_learn'])}</p>"
                    f"<p><strong>What to practice</strong><br>"
                    f"{practice_lines(detail['what_to_practice'])}</p>"
                    f"<p><strong>Practical project</strong><br>"
                    f"{html.escape(detail['practical_project'])}</p>"
                    "</div>",
                    unsafe_allow_html=True,
                )


def page_chatbot() -> None:
    render_header(
        "AI Career Assistant",
        "Ask practical questions about your analysis with explicit consent before external AI use.",
    )
    analysis = require_analysis(
        "AI Career Assistant Preview",
        "Upload a resume to ask practical questions about your career analysis.",
        "Example questions: Which skills should I learn next? Create a learning roadmap for me.",
    )
    if analysis is None:
        return

    api_key, model = get_gemini_config()
    if not api_key:
        st.warning(
            "Gemini credentials are missing. Set GEMINI_API_KEY in the environment "
            "or `.streamlit/secrets.toml`. The rest of CareerMatch AI remains available."
        )

    selected = st.selectbox(
        "Career context",
        CAREERS,
        index=CAREERS.index(st.session_state.selected_career),
        key="chat_career",
        on_change=sync_selected_career,
        args=("chat_career",),
    )
    gap = analysis["skill_gaps"][selected]
    analysis_summary = build_analysis_summary(analysis, selected)
    if os.getenv("CAREERMATCH_DEBUG_SKILLS", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        with st.expander("Development debug: structured context sent to Gemini"):
            st.json(json.loads(analysis_summary))

    st.markdown("#### Skill status from your Python analysis")
    st.metric("Skill match", f"{gap['match_percentage']:.1f}%")
    skill_columns = st.columns(2)
    with skill_columns[0]:
        st.markdown("**Matched · already detected**")
        render_skill_chips(gap["matched_skills"], "matched")
    with skill_columns[1]:
        st.markdown("**Missing · not detected in this profile**")
        render_skill_chips(gap["missing_skills"], "missing")
    st.markdown("**Additional detected skills**")
    render_skill_chips(gap["additional_skills"])

    consent = st.checkbox(
        "I consent to sending a minimized analysis summary to Google Gemini.",
        value=st.session_state.gemini_consent_saved,
        key="gemini_consent_widget",
        on_change=sync_gemini_consent,
        help="The original resume and personal contact details are never sent.",
    )

    suggestions = [
        "Why was this career recommended?",
        "What skills should I learn next?",
        "Create a learning roadmap for me.",
        "How can I improve my resume?",
        "Which career is more suitable for me?",
    ]
    st.markdown(
        f'<div class="card"><span class="icon-tile">✦</span>'
        f'<h3>Career context: {html.escape(selected)}</h3>'
        '<p>Questions use your minimized analysis summary only after you opt in. '
        'The original resume and personal contact details are not sent.</p></div>',
        unsafe_allow_html=True,
    )
    render_section_title("Choose a conversation starter")
    suggestion_columns = st.columns(3)
    for index, suggestion in enumerate(suggestions):
        if suggestion_columns[index % 3].button(
            suggestion,
            key=f"chat_suggestion_{index}",
        ):
            st.session_state.pending_chat_question = suggestion

    for message in st.session_state.chat_history:
        avatar = "🤖" if message["role"] == "assistant" else None
        with st.chat_message(message["role"], avatar=avatar):
            if message["role"] == "assistant":
                render_chat_assistant_message(message["content"])
            else:
                st.markdown(message["content"])

    question = st.chat_input("Ask about your career analysis")
    if "pending_chat_question" in st.session_state:
        question = st.session_state.pop("pending_chat_question")

    if question:
        if not consent:
            st.warning("Please give consent before sending the analysis context.")
            return
        if not api_key:
            st.error("Gemini credentials are not configured.")
            return

        conversation_history = list(st.session_state.chat_history)
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Consulting Gemini..."):
                try:
                    response = generate_chat_response(
                        question,
                        analysis_summary,
                        api_key,
                        model,
                        conversation_history,
                    )
                    render_chat_assistant_message(response)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": response}
                    )
                except RuntimeError as exc:
                    st.error(str(exc))


def page_report() -> None:
    render_header(
        "Downloadable Career Report",
        "Generate a professional PDF containing recommendations, skill gaps, and priorities.",
    )
    analysis = require_analysis(
        "Career Report Preview",
        "Upload a resume to generate a privacy-conscious PDF career brief.",
        "The report includes career recommendations, selected skill analysis, priorities, and limitations.",
    )
    if analysis is None:
        return

    selected = st.selectbox(
        "Report career",
        CAREERS,
        index=CAREERS.index(st.session_state.selected_career),
        key="report_career",
        on_change=sync_selected_career,
        args=("report_career",),
    )
    st.markdown(
        '<div class="notice">The report contains analysis results only. Original '
        'resume text and personal contact details are not included.</div>',
        unsafe_allow_html=True,
    )
    gap = analysis["skill_gaps"][selected]
    render_section_title("Your report preview")
    preview_columns = st.columns([1.3, 0.7])
    with preview_columns[0]:
        st.markdown(
            f'<div class="card"><span class="brand-chip">CareerMatch AI · Career brief</span>'
            f'<h2>{html.escape(selected)}</h2>'
            f'<p><b>Skill match:</b> {gap["match_percentage"]:.1f}% &nbsp;·&nbsp; '
            f'<b>Jaccard similarity:</b> {gap["jaccard_similarity"]:.4f}</p>'
            f'<p><b>Matched reference skills:</b> {len(gap["matched_skills"])} &nbsp;·&nbsp; '
            f'<b>Learning priorities:</b> {len(analysis["learning_priorities"][selected])}</p>'
            f'<h3>Report contents</h3><p>Top three career recommendations · Skill analysis · '
            f'Suggested learning priorities · Supporting prediction keywords · Limitations</p></div>',
            unsafe_allow_html=True,
        )
    with preview_columns[1]:
        st.markdown(
            '<div class="card"><span class="icon-tile">PDF</span>'
            '<h3>Ready when you are</h3><p>A privacy-conscious PDF generated locally from your current analysis.</p></div>',
            unsafe_allow_html=True,
        )
    try:
        pdf_bytes = generate_career_report(analysis, selected)
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name="CareerMatch_AI_Career_Report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    except Exception as exc:
        st.error(f"The report could not be generated: {exc}")


def page_model_performance() -> None:
    render_header(
        "Model Performance & About",
        "A transparent view of the saved evaluation artifacts, methodology, and limitations.",
    )

    try:
        evaluation = pd.read_csv(MODELS_DIR / "final_model_evaluation.csv")
        cross_validation = pd.read_csv(MODELS_DIR / "final_cross_validation_results.csv")
        confusion_matrix = pd.read_csv(MODELS_DIR / "final_model_confusion_matrix.csv")
        frequency = load_skill_frequency()
        metadata = load_model_metadata()
    except FileNotFoundError as exc:
        st.error(f"Required evaluation artifact is missing: {exc}")
        return

    selected_model = evaluation.loc[evaluation["Model"] == metadata["model_name"]]
    selected_cv = cross_validation.loc[cross_validation["Model"] == metadata["model_name"]]
    if selected_model.empty or selected_cv.empty:
        st.error("Saved evaluation artifacts do not contain the selected model.")
        return
    result = selected_model.iloc[0]
    cv_result = selected_cv.iloc[0]
    matrix_categories = confusion_matrix.iloc[:, 0].tolist()
    matrix_values = confusion_matrix.set_index(confusion_matrix.columns[0])
    expected_categories = metadata["categories"]
    if (
        matrix_categories != expected_categories
        or matrix_values.columns.tolist() != expected_categories
    ):
        st.error("Saved confusion-matrix categories do not match the selected model.")
        return
    matrix_values = matrix_values.apply(pd.to_numeric, errors="raise")
    if (
        matrix_values.isna().any().any()
        or (matrix_values < 0).any().any()
        or (matrix_values % 1 != 0).any().any()
    ):
        st.error("Saved confusion-matrix counts must be non-negative whole numbers.")
        return
    test_record_count = int(matrix_values.to_numpy().sum())
    correct_predictions = sum(
        matrix_values.loc[career, career] for career in expected_categories
    )
    matrix_accuracy = correct_predictions / test_record_count if test_record_count else 0
    if (
        test_record_count != metadata["testing_records"]
        or abs(matrix_accuracy - result["Accuracy"]) > 1e-12
    ):
        st.error("Saved confusion-matrix counts do not match the held-out evaluation.")
        return

    metric_columns = st.columns(4)
    metrics = [
        (f"{metadata['total_records']:,}", "Resume records"),
        (f"{metadata['training_records']:,}", "Training records"),
        (f"{metadata['testing_records']:,}", "Held-out test records"),
        (str(len(metadata["categories"])), "Career categories"),
    ]
    for column, (value, label) in zip(metric_columns, metrics):
        column.metric(label, value)

    render_section_title("Saved model evaluation")
    st.markdown(
        f'<div class="card"><h3>{html.escape(metadata["model_name"])} · Held-out evaluation</h3>'
        f'<p>Accuracy <b>{result["Accuracy"]:.2%}</b> · Precision <b>{result["Precision"]:.2%}</b> · '
        f'Recall <b>{result["Recall"]:.2%}</b> · F1 <b>{result["F1 Score"]:.2%}</b> · '
        f'Cross-validation macro F1 <b>{cv_result["CV Macro F1"]:.2%}</b></p></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Model comparison")
    chart = px.bar(
        evaluation.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1 Score"],
            var_name="Metric",
            value_name="Score",
        ),
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        labels={"Score": "Score"},
        color_discrete_map={
            "Accuracy": "#000000",
            "Precision": "#E6C744",
            "Recall": "#18764A",
            "F1 Score": "#858B86",
        },
    )
    chart.update_yaxes(range=[0, 1])
    chart.update_layout(
        height=430,
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#000000"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(chart, width="stretch")
    st.dataframe(evaluation.style.format({"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1 Score": "{:.2%}"}), width="stretch")

    st.markdown("### Held-out confusion matrix")
    st.caption(
        "Saved notebook evaluation for the selected model. Rows show actual careers; "
        "columns show predicted careers."
    )
    confusion_chart = px.imshow(
        matrix_values,
        x=expected_categories,
        y=expected_categories,
        text_auto=True,
        aspect="auto",
        color_continuous_scale=["#F4F6F5", "#E6C744"],
        labels={"x": "Predicted career", "y": "Actual career", "color": "Resumes"},
    )
    confusion_chart.update_layout(
        height=500,
        margin=dict(l=20, r=20, t=20, b=70),
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#000000"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    confusion_chart.update_xaxes(tickangle=-15)
    st.plotly_chart(confusion_chart, width="stretch")

    st.markdown("### Cross-validation results")
    st.dataframe(
        cross_validation.style.format({"CV Macro F1": "{:.2%}", "CV Std": "{:.2%}"}),
        width="stretch",
    )

    st.markdown("### Dataset and skill extraction")
    dataset_columns = st.columns(3)
    relevant_jobs = int(
        frequency.groupby("Category")["Total_Jobs"].first().sum()
    )
    dataset_stats = [
        (str(relevant_jobs), "Relevant job postings represented"),
        (str(len(frequency["Skill"].unique())), "Career-skill frequency records"),
        (str(len(load_skill_dictionary())), "Skills in detection dictionary"),
    ]
    for column, (value, label) in zip(dataset_columns, dataset_stats):
        column.metric(label, value)

    category_totals = (
        frequency.groupby("Category")["Total_Jobs"]
        .first()
        .reset_index(name="Relevant postings")
    )
    distribution_chart = px.bar(
        category_totals,
        x="Category",
        y="Relevant postings",
        color_discrete_sequence=["#E6C744"],
    )
    distribution_chart.update_layout(
        height=390,
        margin=dict(l=20, r=20, t=20, b=20),
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color="#000000"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(distribution_chart, width="stretch")

    st.markdown("### Methodology")
    methodology = [
        ("Preprocessing", "Lowercase conversion, whitespace normalization, and stripping."),
        ("Feature engineering", "TF-IDF word features with unigram and bigram representations."),
        ("Model selection", "LinearSVC with tuned regularization and class settings."),
        ("Validation", "Group-aware train-test splitting and group-aware cross-validation."),
        ("Data quality", "Near-duplicate handling before model evaluation."),
        ("Skill extraction", "Boundary-aware, case-insensitive aliases from the saved dictionary."),
        ("Explainability", "TF-IDF values multiplied by top-versus-second SVM coefficient differences."),
    ]
    for title, description in methodology:
        with st.expander(title):
            st.write(description)

    st.markdown("### Selected model")
    st.write(
        f"The selected {metadata['model_name']} pipeline uses `tfidf` and `model` "
        f"steps. Its held-out accuracy is {result['Accuracy']:.2%}, macro precision "
        f"{result['Precision']:.2%}, macro recall {result['Recall']:.2%}, and macro F1 "
        f"{result['F1 Score']:.2%}. Its saved cross-validation macro F1 is "
        f"{cv_result['CV Macro F1']:.2%} (standard deviation {cv_result['CV Std']:.2%})."
    )
    st.warning(
        f"The {result['Accuracy']:.2%} accuracy was measured on the held-out dataset. It does not "
        "guarantee real-world career suitability, skill proficiency, or job success."
    )

    st.markdown("### Dataset source credits")
    st.write(
        "Resume records were sourced from the project's prepared resume dataset. "
        "Job-posting information was sourced from LinkedIn job-posting data and "
        "processed into the saved skill frequency artifact."
    )
    st.markdown("### Project limitations")
    st.write(
        "The system analyzes text, not employment history or verified capabilities. "
        "It may miss synonyms, context, and non-text evidence. Career recommendations "
        "should complement, rather than replace, professional advice and self-assessment."
    )


def render_footer() -> None:
    with st.container(key="cmFoot"):
        brand, links, support, info = st.columns([1.45, 1, 1, 1])
        brand.markdown(
            f'<div class="signature"><img src="{image_data_uri("careermatch-dark.svg")}" alt="">CareerMatch AI</div>'
            '<p>Explore career paths using your resume.</p>', unsafe_allow_html=True)
        links.markdown("**Explore**")
        for page, key in zip(PAGES[:4], ("home", "resume", "dashboard", "skills")):
            links.button(page, key="footer_" + key, type="tertiary",
                         on_click=navigate_to, args=(page,))
        support.markdown("**Support**")
        if support.button("Help / FAQ", key="footer_help", type="tertiary"):
            show_help_dialog()
        support.button("About Project", key="footer_about", type="tertiary",
                       on_click=navigate_to, args=(PAGES[7],))
        address = os.getenv("CAREERMATCH_CONTACT_EMAIL", "").strip()
        if re.fullmatch(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9.-]+[.][a-zA-Z]+", address):
            support.markdown(f"[Contact](mailto:{address})")
        info.markdown("**Information**")
        if info.button("Privacy Policy", key="footer_privacy", type="tertiary"):
            show_privacy_dialog()
        if info.button("Terms of Use", key="footer_terms", type="tertiary"):
            show_terms_dialog()
        st.markdown('<div class="footer-bottom">© 2026 CareerMatch AI · Career guidance only. Results do not guarantee employment.</div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown(
        '<div class="brand-lockup"><img src="'
        + image_data_uri("careermatch-logo.svg")
        + '" alt="CareerMatch AI logo"><div><strong>CareerMatch <span>AI</span></strong>'
        '<span>Career guidance</span></div></div>',
        unsafe_allow_html=True,
    )
    page_icons = dict(zip(PAGES, ["home", "upload_file", "dashboard", "checklist", "insights",
                                 "forum", "picture_as_pdf", "analytics"]))
    labels = {PAGES[6]: "Career Report", PAGES[7]: "Model & About"}
    for page in PAGES:
        is_active = st.session_state.page == page
        st.button(
            labels.get(page, page), icon=f":material/{page_icons[page]}:",
            key=f"nav_{page}",
            type="primary" if is_active else "secondary",
            width="stretch",
            on_click=navigate_to,
            args=(page,),
        )
    st.markdown("---")
    if st.session_state.analysis is not None:
        top_career = st.session_state.analysis["recommendations"][0]["career"]
        if st.session_state.get("sample_active"):
            st.caption("SAMPLE · Alex Morgan")
        st.caption(f"CURRENT TOP MATCH\n**{top_career}**")
    else:
        st.caption("Start with a PDF or sample.")

    if st.button("Upload Resume", key="sidebar_upload", width="stretch"):
        st.session_state.page = "Resume Analyzer"
        st.rerun()
    if st.button("Try Sample Resume", key="sidebar_sample", width="stretch"):
        load_sample_analysis()
        st.rerun()

    with st.container(key="cmSupport", horizontal=True, gap="small"):
        if st.button("Help", key="sidebar_help", type="tertiary"):
            show_help_dialog()
        if st.button("Privacy", key="sidebar_privacy", type="tertiary"):
            show_privacy_dialog()
        if st.button("Terms", key="sidebar_terms", type="tertiary"):
            show_terms_dialog()

selected_page = st.session_state.page

page_functions = {
    "Home": page_home,
    "Resume Analyzer": page_resume_analyzer,
    "Career Dashboard": page_career_dashboard,
    "Skill Gap Analysis": page_skill_gap,
    "Explainable AI": page_explainable_ai,
    "AI Career Assistant": page_chatbot,
    "Downloadable Career Report": page_report,
    "Model Performance & About": page_model_performance,
}

render_utility_header()
if st.session_state.get("sample_active") and selected_page not in ("Home", "Resume Analyzer"):
    st.info("Sample resume · Alex Morgan · Junior Software Developer")
    if "previous_results" in st.session_state:
        st.button("Back to my results", on_click=restore_results)
    with st.expander("View sample resume"):
        st.text(SAMPLE_RESUME)
page_functions[selected_page]()
render_footer()
