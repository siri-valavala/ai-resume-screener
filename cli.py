"""Command-line interface for the AI Resume Screener.

Examples:
    python cli.py sample_data/sample_resume.txt sample_data/sample_job_description.txt
    python cli.py resume.pdf job.txt --json
"""

from __future__ import annotations

import argparse
import json
import sys

from screener import screen_resume
from text_extraction import UnsupportedFileError, extract_text_from_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Screen a resume against a job description."
    )
    parser.add_argument("resume", help="Path to the resume (.txt/.md/.pdf/.docx)")
    parser.add_argument("job_description", help="Path to the job description file")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    args = parser.parse_args(argv)

    try:
        resume_text = extract_text_from_path(args.resume)
        job_text = extract_text_from_path(args.job_description)
    except (OSError, UnsupportedFileError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        result = screen_resume(resume_text, job_text)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Match score:            {result['match_score']}%")
        print(f"Text similarity (TF-IDF): {result['text_similarity']:.4f}")
        print(f"Skill coverage:         {result['skill_coverage']:.0%}")
        print(f"Matched skills:         {', '.join(result['matched_skills']) or '-'}")
        print(f"Missing skills:         {', '.join(result['missing_skills']) or '-'}")
        print(f"Extra skills:           {', '.join(result['extra_skills']) or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
