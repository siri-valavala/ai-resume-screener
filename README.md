# AI Resume Screener

An NLP application that screens a resume against a job description. It
measures how well the resume matches the role, extracts the skills mentioned
on both sides, and clearly shows which required skills are **matched** and
which are **missing** — with no API key required.

## App Preview

![App preview](docs/screenshot.svg)

*App preview with sample output — the sample resume scores 39.9% against the
sample job description (TF-IDF similarity 0.3042, skill coverage 62%).*

## Features

- 📄 **File upload** (txt/md/pdf/docx) or paste text for both resume and job description
- 🎯 **Match score (0–100)** blending TF-IDF text similarity and skill coverage
- ✅ Matched skills, ❌ missing skills, and ➕ extra skills on the resume
- 🏆 Rank multiple resumes against one job description (`rank_resumes`)
- 💻 Command-line interface with optional JSON output
- 🧪 Unit tests for the core logic (Python standard library only)

## Tech Stack

- **Python 3.10+**
- **Streamlit** — interactive web UI
- **NLP / Machine Learning** — TF-IDF + cosine similarity implemented from
  scratch (the same maths as scikit-learn's `TfidfVectorizer`), plus
  rule-based skill extraction against a curated skills list with aliases
  (e.g. `sklearn` → Scikit-learn, `JS` → JavaScript)
- **pypdf / python-docx** — optional parsers for PDF and DOCX uploads

## How It Works

1. **Skill extraction** — both texts are scanned for skills from a curated
   list (programming, AI/ML, databases, cloud, tools, soft skills), using
   word-boundary matching so "Java" doesn't accidentally match "JavaScript".
2. **TF-IDF vectors** — each document becomes a weighted word vector. Words
   repeated in a document matter more (term frequency), while words appearing
   in both documents are less distinctive (inverse document frequency).
3. **Cosine similarity** — the angle between the resume vector and the job
   description vector gives a text-similarity score from 0 (no shared
   vocabulary) to 1 (identical wording).
4. **Match score** — the final score blends the two signals:
   `70% × text similarity + 30% × required-skill coverage`, scaled to 0–100.
   It is best used to *compare* candidates for the same role rather than as
   an absolute pass/fail mark.

## Architecture

![Architecture](docs/architecture.svg)

```mermaid
flowchart LR
    A["Resume + job description<br/>upload / paste"] --> B["Text extraction<br/>text_extraction.py"]
    B --> C["Tokenization<br/>stop words removed"]
    C --> D["TF-IDF vectors<br/>implemented from scratch"]
    D --> E["Cosine similarity<br/>+ skill extraction"]
    E --> F["Match score<br/>70% similarity + 30% skill coverage"]
    F --> G["Streamlit UI / CLI / JSON"]
```

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit web UI: resume + job description inputs, match score, matched/missing skills |
| `cli.py` | Command-line interface with optional `--json` output |
| `screener.py` | Core logic: tokenization, TF-IDF, cosine similarity, skill extraction, match score, ranking |
| `text_extraction.py` | Extract plain text from txt/md/pdf/docx uploads |
| `tests/test_screener.py` | Unit tests for the core logic |

## Run Locally

```bash
git clone https://github.com/siri-valavala/ai-resume-screener.git
cd ai-resume-screener
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501) and
try the files in `sample_data/`.

### Command line

```bash
python cli.py sample_data/sample_resume.txt sample_data/sample_job_description.txt
python cli.py resume.pdf job_description.txt --json
```

### Example output

```text
$ python cli.py sample_data/sample_resume.txt sample_data/sample_job_description.txt
Match score:            39.9%
Text similarity (TF-IDF): 0.3042
Skill coverage:         62%
Matched skills:         Communication, Computer Vision, Deep Learning, Git,
                        GitHub, Machine Learning, NLP, NumPy, Pandas,
                        Problem Solving, Python, SQL, Scikit-learn
Missing skills:         AWS, Data Visualization, Docker, FastAPI, Flask,
                        PyTorch, REST APIs, TensorFlow
Extra skills:           Data Analysis, Google Colab, JavaScript, MongoDB,
                        MySQL, OpenCV, Streamlit, Teamwork, VS Code, YOLO
```

### Run the tests

```bash
python -m unittest discover -s tests -v
```

## Project Structure

```text
ai-resume-screener/
├── app.py                          # Streamlit web app
├── cli.py                          # Command-line interface
├── screener.py                     # TF-IDF, cosine similarity, skill extraction
├── text_extraction.py              # txt/md/pdf/docx text extraction
├── requirements.txt
├── docs/
│   ├── screenshot.svg      # App preview with sample output
│   └── architecture.svg    # Architecture diagram
├── sample_data/
│   ├── sample_resume.txt           # Fictional sample resume
│   └── sample_job_description.txt  # Sample job description
└── tests/
    └── test_screener.py            # Unit tests
```

## Future Improvements

- Semantic matching with sentence embeddings (e.g. Sentence-BERT)
- Experience/education extraction and scoring
- Batch screening dashboard for recruiters

## Author

**Venkata Siri Valavala** — B.Tech, Artificial Intelligence & Machine Learning

- LinkedIn: https://www.linkedin.com/in/siri-valavala
- GitHub: https://github.com/siri-valavala

## License

MIT — see [LICENSE](LICENSE).
