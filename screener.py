"""Resume screening with TF-IDF cosine similarity and skill extraction.

Pure Python standard library: TF-IDF and cosine similarity are implemented
directly here (the same maths scikit-learn's ``TfidfVectorizer`` performs),
so the project runs and tests without heavy installs or API keys.

How it works (in plain language):
1. Both the resume and the job description are turned into word counts.
2. TF-IDF weights each word: words repeated in a document matter more
   (term frequency), while words appearing in *both* documents are less
   distinctive (inverse document frequency).
3. Cosine similarity measures the angle between the two weighted vectors:
   1.0 means identical wording, 0.0 means no shared vocabulary.
4. Separately, skills are extracted by matching against a curated skills
   list, giving matched and missing skills a recruiter can act on.
5. The final match score blends the two signals: 70% text similarity and
   30% required-skill coverage.
"""

from __future__ import annotations

import math
import re
from collections import Counter

STOP_WORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by could did do does doing down
    during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself let me more
    most my nor of on once only or other our ours ourselves out over own
    same she should so some such than that the their theirs them themselves
    then there these they this those through to too under until up very was
    we were what when where which while who whom why with would you your
    yours yourself yourselves also can will just work working experience
    years year role team ability strong good knowledge including required
    requirements responsibilities candidate job position
    """.split()
)

# Curated skills list. Keys are the display name; values are aliases that
# should also count as that skill (all matched case-insensitively).
SKILLS: dict[str, tuple[str, ...]] = {
    "Python": ("python",),
    "JavaScript": ("javascript", "js"),
    "TypeScript": ("typescript",),
    "Java": ("java",),
    "C++": ("c++",),
    "C#": ("c#",),
    "SQL": ("sql",),
    "HTML": ("html", "html5"),
    "CSS": ("css", "css3"),
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning",),
    "Computer Vision": ("computer vision",),
    "NLP": ("nlp", "natural language processing"),
    "Generative AI": ("generative ai", "genai", "gen ai"),
    "LLMs": ("llm", "llms", "large language models"),
    "Prompt Engineering": ("prompt engineering",),
    "Scikit-learn": ("scikit-learn", "sklearn"),
    "Pandas": ("pandas",),
    "NumPy": ("numpy",),
    "TensorFlow": ("tensorflow",),
    "PyTorch": ("pytorch",),
    "Keras": ("keras",),
    "OpenCV": ("opencv",),
    "YOLO": ("yolo", "yolov8", "ultralytics"),
    "Streamlit": ("streamlit",),
    "Flask": ("flask",),
    "Django": ("django",),
    "FastAPI": ("fastapi",),
    "React": ("react", "react.js", "reactjs"),
    "Node.js": ("node.js", "nodejs"),
    "MySQL": ("mysql",),
    "PostgreSQL": ("postgresql", "postgres"),
    "MongoDB": ("mongodb", "mongo"),
    "Git": ("git",),
    "GitHub": ("github",),
    "Docker": ("docker",),
    "Kubernetes": ("kubernetes", "k8s"),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure", "microsoft azure"),
    "Google Cloud": ("google cloud", "gcp"),
    "Data Structures": ("data structures", "dsa"),
    "Algorithms": ("algorithms",),
    "OOP": ("oop", "object-oriented programming", "object oriented programming"),
    "REST APIs": ("rest api", "rest apis", "restful"),
    "Data Analysis": ("data analysis",),
    "Data Visualization": ("data visualization", "data visualisation"),
    "Statistics": ("statistics", "statistical analysis"),
    "Excel": ("excel", "microsoft excel"),
    "Power BI": ("power bi",),
    "Tableau": ("tableau",),
    "Linux": ("linux",),
    "VS Code": ("vs code", "visual studio code"),
    "Google Colab": ("google colab", "colab"),
    "Communication": ("communication",),
    "Teamwork": ("teamwork",),
    "Problem Solving": ("problem solving", "problem-solving"),
}

_TOKEN = re.compile(r"[a-z][a-z0-9+#.-]*")


def tokenize(text: str) -> list[str]:
    """Return lowercase content tokens (stop words removed)."""
    tokens = []
    for token in _TOKEN.findall(text.lower()):
        token = token.strip(".-")
        if token and token not in STOP_WORDS and len(token) > 1:
            tokens.append(token)
    return tokens


def extract_skills(text: str) -> list[str]:
    """Return the curated skills mentioned in *text*, sorted alphabetically."""
    lowered = f" {text.lower()} "
    found = []
    for skill, aliases in SKILLS.items():
        for alias in aliases:
            # Word-boundary match so "java" does not match "javascript"
            # and "ml" does not match inside other words.
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            if re.search(pattern, lowered):
                found.append(skill)
                break
    return sorted(found)


def _tfidf_vectors(documents: list[list[str]]) -> list[dict[str, float]]:
    """Build TF-IDF vectors (as dicts) for a list of tokenised documents."""
    doc_count = len(documents)
    document_frequency: Counter = Counter()
    for tokens in documents:
        document_frequency.update(set(tokens))

    vectors = []
    for tokens in documents:
        counts = Counter(tokens)
        vector = {}
        for term, count in counts.items():
            # Sublinear term frequency dampens repeated-word dominance.
            tf = 1.0 + math.log(count)
            # Smoothed IDF, matching scikit-learn's default formula.
            idf = math.log((1 + doc_count) / (1 + document_frequency[term])) + 1.0
            vector[term] = tf * idf
        vectors.append(vector)
    return vectors


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Cosine similarity between two sparse vectors, in the range 0..1."""
    if not vec_a or not vec_b:
        return 0.0
    shared = set(vec_a) & set(vec_b)
    dot = sum(vec_a[term] * vec_b[term] for term in shared)
    norm_a = math.sqrt(sum(value * value for value in vec_a.values()))
    norm_b = math.sqrt(sum(value * value for value in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def text_similarity(text_a: str, text_b: str) -> float:
    """TF-IDF cosine similarity between two texts, in the range 0..1."""
    vectors = _tfidf_vectors([tokenize(text_a), tokenize(text_b)])
    return cosine_similarity(vectors[0], vectors[1])


def screen_resume(resume_text: str, job_description: str) -> dict:
    """Screen one resume against a job description.

    Returns a dict with the blended ``match_score`` (0-100), the raw
    ``text_similarity`` (0-1), ``skill_coverage`` (0-1), and the
    ``matched_skills`` / ``missing_skills`` / ``extra_skills`` lists.
    """
    if not resume_text.strip():
        raise ValueError("resume_text must not be empty")
    if not job_description.strip():
        raise ValueError("job_description must not be empty")

    resume_skills = set(extract_skills(resume_text))
    required_skills = set(extract_skills(job_description))
    matched = sorted(resume_skills & required_skills)
    missing = sorted(required_skills - resume_skills)
    extra = sorted(resume_skills - required_skills)

    similarity = text_similarity(resume_text, job_description)
    # If the job description names no known skills, fall back to text only.
    coverage = len(matched) / len(required_skills) if required_skills else similarity
    match_score = round(100 * (0.7 * similarity + 0.3 * coverage), 1)

    return {
        "match_score": match_score,
        "text_similarity": round(similarity, 4),
        "skill_coverage": round(coverage, 4),
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
        "resume_skills": sorted(resume_skills),
        "required_skills": sorted(required_skills),
    }


def rank_resumes(resumes: dict[str, str], job_description: str) -> list[dict]:
    """Screen several resumes and return results ranked best-first.

    ``resumes`` maps a candidate name/label to resume text. Each result is
    the :func:`screen_resume` dict plus a ``candidate`` key.
    """
    results = []
    for candidate, text in resumes.items():
        result = screen_resume(text, job_description)
        result["candidate"] = candidate
        results.append(result)
    return sorted(results, key=lambda r: r["match_score"], reverse=True)
