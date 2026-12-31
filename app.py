"""Streamlit web app for the AI Resume Screener.

Run with:  streamlit run app.py
"""

import streamlit as st

from screener import screen_resume
from text_extraction import UnsupportedFileError, extract_text_from_bytes

st.set_page_config(page_title="AI Resume Screener", page_icon="🧑‍💼")
st.title("🧑‍💼 AI Resume Screener")
st.write(
    "Compare a resume with a job description using TF-IDF similarity and "
    "skill matching. No API key needed."
)


def get_text(label: str, key: str) -> str:
    """Let the user upload a file or paste text; return the text."""
    uploaded = st.file_uploader(
        f"Upload {label} (.txt, .md, .pdf, .docx)",
        type=["txt", "md", "pdf", "docx"],
        key=f"{key}_file",
    )
    pasted = st.text_area(f"…or paste the {label} here", height=200, key=f"{key}_text")
    if uploaded is not None:
        try:
            return extract_text_from_bytes(uploaded.getvalue(), uploaded.name)
        except UnsupportedFileError as error:
            st.error(str(error))
            return ""
    return pasted


left, right = st.columns(2)
with left:
    st.subheader("Resume")
    resume_text = get_text("resume", "resume")
with right:
    st.subheader("Job description")
    job_text = get_text("job description", "job")

if st.button("Screen resume", type="primary"):
    if not resume_text.strip() or not job_text.strip():
        st.warning("Please provide both a resume and a job description. "
                   "Tip: try the files in `sample_data/`.")
    else:
        result = screen_resume(resume_text, job_text)

        st.metric("Match score", f"{result['match_score']}%")
        st.progress(min(1.0, result["match_score"] / 100))

        col1, col2 = st.columns(2)
        col1.metric("Text similarity (TF-IDF)", f"{result['text_similarity']:.2f}")
        col2.metric("Required-skill coverage", f"{result['skill_coverage']:.0%}")

        st.subheader("✅ Matched skills")
        st.write(", ".join(result["matched_skills"]) or "None found.")

        st.subheader("❌ Missing skills")
        st.write(", ".join(result["missing_skills"]) or "None — great coverage!")

        if result["extra_skills"]:
            st.subheader("➕ Extra skills on the resume")
            st.write(", ".join(result["extra_skills"]))
