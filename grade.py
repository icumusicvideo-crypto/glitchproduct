#!/usr/bin/env python3
"""
Three-model grading pipeline.

Two independent assessor models evaluate student submissions against a rubric.
A third moderator model reconciles disagreements and produces final grades.

Usage:
    python grade.py --config config.yaml
    python grade.py --config config.yaml --submission student_001.json
    python grade.py --config config.yaml --resume  # skip already-graded submissions
"""

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


# ── Data Models ───────────────────────────────────────────────────────────

class QuestionKey(BaseModel):
    question_id: str
    description: str
    max_points: float
    criteria: list[str] = Field(default_factory=list)


class ModelConfig(BaseModel):
    provider: str
    model: str
    base_url: str
    api_key_env: str
    temperature: float = 0.3
    max_tokens: int = 4096


class SubmissionData(BaseModel):
    student_id: str
    student_name: str = ""
    answers: dict[str, str]  # question_id -> answer text


class AssessorReport(BaseModel):
    question_id: str
    score: float
    max_points: float
    justification: str
    criteria_met: list[str] = Field(default_factory=list)
    criteria_missed: list[str] = Field(default_factory=list)
    feedback: str


class FinalGrade(BaseModel):
    question_id: str
    score: float
    max_points: float
    justification: str
    assessor1_score: float
    assessor2_score: float
    disagreement: bool
    moderator_notes: str


class StudentReport(BaseModel):
    student_id: str
    student_name: str
    submission_date: str = ""
    assessor1_grades: list[AssessorReport]
    assessor2_grades: list[AssessorReport]
    final_grades: list[FinalGrade]
    total_score: float
    total_max: float
    percentage: float


# ── LLM Client ────────────────────────────────────────────────────────────

class LLMClient:
    """OpenAI-compatible API client for any provider."""

    def __init__(self, config: ModelConfig):
        self.config = config
        api_key = os.environ.get(config.api_key_env)
        if not api_key:
            raise ValueError(
                f"API key not found. Set {config.api_key_env} in your .env file."
            )
        self.api_key = api_key
        self.client = httpx.Client(timeout=120)

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
    ) -> str:
        temp = temperature if temperature is not None else self.config.temperature
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temp,
            "max_tokens": self.config.max_tokens,
        }

        try:
            response = self.client.post(
                f"{self.config.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except httpx.HTTPError as e:
            raise RuntimeError(f"API call failed: {e}") from e


# ── Prompts ───────────────────────────────────────────────────────────────

ASSESSOR_SYSTEM = """\
You are an expert grader evaluating student work against a rubric. Be thorough, fair, and specific.

Output your assessment as a JSON object with this exact schema:
{
    "question_id": "<id>",
    "score": <number>,
    "max_points": <number>,
    "justification": "<detailed reasoning for the score>",
    "criteria_met": ["<criterion>", ...],
    "criteria_missed": ["<criterion>", ...],
    "feedback": "<constructive feedback for the student>"
}

Be strict about the rubric. Don't award points for things not in the answer.
Score must be between 0 and max_points.
"""

ASSESSOR_PROMPT_TEMPLATE = """\
Assignment: {assignment_name}
Description: {assignment_description}

Question: {question_id}
Description: {question_description}
Max Points: {max_points}

Rubric Criteria:
{criteria_text}

Student's Answer:
---
{student_answer}
---

Grade this answer against the criteria above. Return JSON only.
"""

MODERATOR_SYSTEM = """\
You are a grading moderator reviewing two independent assessments of the same student work.

Your job:
1. Compare the two assessor scores and justifications
2. If they agree (within 10% of max points), accept their score
3. If they disagree significantly, evaluate both arguments and determine the correct score
4. Provide a clear justification for your decision

Output your assessment as a JSON object with this exact schema:
{
    "question_id": "<id>",
    "score": <number>,
    "max_points": <number>,
    "justification": "<your reasoning, referencing both assessors>",
    "assessor1_score": <number>,
    "assessor2_score": <number>,
    "disagreement": <true/false>,
    "moderator_notes": "<notes about the disagreement or confirmation of agreement>"
}

Be decisive. Pick a score. Explain why.
"""

MODERATOR_PROMPT_TEMPLATE = """\
Assignment: {assignment_name}
Question: {question_id}
Max Points: {max_points}

Assessor 1 Score: {a1_score}/{max_points}
Assessor 1 Justification:
{a1_justification}

Assessor 2 Score: {a2_score}/{max_points}
Assessor 2 Justification:
{a2_justification}

Rubric Criteria:
{criteria_text}

Student's Answer:
---
{student_answer}
---

Reconcile these two assessments and provide a final grade. Return JSON only.
"""


# ── Pipeline ──────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_submissions(input_path: str) -> list[SubmissionData]:
    """Load submissions from JSON file (array or single object)."""
    with open(input_path) as f:
        data = json.load(f)

    if isinstance(data, list):
        return [SubmissionData(**s) for s in data]
    return [SubmissionData(**data)]


def load_existing_results(output_dir: str) -> set[str]:
    """Return set of already-graded student IDs."""
    output_path = Path(output_dir)
    if not output_path.exists():
        return set()
    graded = set()
    for f in output_path.glob("*.json"):
        if f.stem.startswith("graded_"):
            graded.add(f.stem[len("graded_"):])
    return graded


def parse_json_response(response: str, model_name: str) -> dict:
    """Extract JSON from LLM response (handles markdown code blocks)."""
    text = response.strip()
    # Strip markdown code blocks
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json or ```) and last line (```)
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON from {model_name}: {e}\nResponse: {text[:200]}")


def assess_question(
    client: LLMClient,
    question: QuestionKey,
    assignment: dict,
    submission: SubmissionData,
    model_name: str,
) -> AssessorReport:
    """Get one assessor's grade for one question."""
    criteria_text = "\n".join(f"- {c}" for c in question.criteria)
    student_answer = submission.answers.get(question.question_id, "(no answer)")

    system = ASSESSOR_SYSTEM
    prompt = ASSESSOR_PROMPT_TEMPLATE.format(
        assignment_name=assignment["name"],
        assignment_description=assignment.get("description", ""),
        question_id=question.question_id,
        question_description=question.description,
        max_points=question.max_points,
        criteria_text=criteria_text,
        student_answer=student_answer,
    )

    response = client.call(system, prompt)
    data = parse_json_response(response, model_name)
    return AssessorReport(**data)


def moderate_question(
    client: LLMClient,
    question: QuestionKey,
    assignment: dict,
    submission: SubmissionData,
    a1: AssessorReport,
    a2: AssessorReport,
) -> FinalGrade:
    """Moderator reconciles two assessor grades."""
    criteria_text = "\n".join(f"- {c}" for c in question.criteria)
    student_answer = submission.answers.get(question.question_id, "(no answer)")
    threshold = question.max_points * 0.1
    disagreement = abs(a1.score - a2.score) > threshold

    system = MODERATOR_SYSTEM
    prompt = MODERATOR_PROMPT_TEMPLATE.format(
        assignment_name=assignment["name"],
        question_id=question.question_id,
        max_points=question.max_points,
        a1_score=a1.score,
        a1_justification=a1.justification,
        a2_score=a2.score,
        a2_justification=a2.justification,
        criteria_text=criteria_text,
        student_answer=student_answer,
    )

    response = client.call(system, prompt)
    data = parse_json_response(response, "moderator")
    return FinalGrade(**data)


def grade_submission(
    submission: SubmissionData,
    config: dict,
    output_dir: str,
) -> StudentReport:
    """Grade one submission through the full pipeline."""
    assignment = config["assignment"]
    questions = [QuestionKey(**q) for q in config["rubric"]["questions"]]

    # Initialize clients
    a1_config = ModelConfig(**config["models"]["assessor1"])
    a2_config = ModelConfig(**config["models"]["assessor2"])
    mod_config = ModelConfig(**config["models"]["moderator"])

    a1_client = LLMClient(a1_config)
    a2_client = LLMClient(a2_config)
    mod_client = LLMClient(mod_config)

    a1_name = f"{a1_config.provider}/{a1_config.model}"
    a2_name = f"{a2_config.provider}/{a2_config.model}"

    assessor1_grades = []
    assessor2_grades = []
    final_grades = []

    print(f"\n{'='*60}")
    print(f"Grading: {submission.student_name} ({submission.student_id})")
    print(f"{'='*60}")

    for i, question in enumerate(questions, 1):
        print(f"\n  Question {i}/{len(questions)}: {question.question_id}")

        # Assessor 1
        print(f"    Assessor 1 ({a1_name})... ", end="", flush=True)
        a1 = assess_question(a1_client, question, assignment, submission, a1_name)
        assessor1_grades.append(a1)
        print(f"{a1.score}/{a1.max_points}")

        # Small delay to avoid rate limiting
        time.sleep(0.5)

        # Assessor 2
        print(f"    Assessor 2 ({a2_name})... ", end="", flush=True)
        a2 = assess_question(a2_client, question, assignment, submission, a2_name)
        assessor2_grades.append(a2)
        print(f"{a2.score}/{a2.max_points}")

        time.sleep(0.5)

        # Moderator
        print(f"    Moderator... ", end="", flush=True)
        final = moderate_question(mod_client, question, assignment, submission, a1, a2)
        final_grades.append(final)
        print(f"{final.score}/{final.max_points}" + (" ⚠️ DISAGREEMENT" if final.disagreement else ""))

        time.sleep(0.5)

    total_score = sum(fg.score for fg in final_grades)
    total_max = sum(fg.max_points for fg in final_grades)
    percentage = (total_score / total_max * 100) if total_max > 0 else 0

    report = StudentReport(
        student_id=submission.student_id,
        student_name=submission.student_name,
        submission_date=datetime.now().isoformat(),
        assessor1_grades=assessor1_grades,
        assessor2_grades=assessor2_grades,
        final_grades=final_grades,
        total_score=total_score,
        total_max=total_max,
        percentage=percentage,
    )

    # Save individual report
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    report_file = output_path / f"graded_{submission.student_id}.json"
    report_file.write_text(
        json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
    )
    print(f"\n  Report saved: {report_file}")

    return report


def generate_summary_report(
    reports: list[StudentReport],
    config: dict,
    output_dir: str,
):
    """Generate a markdown summary of all grades."""
    assignment = config["assignment"]
    questions = [QuestionKey(**q) for q in config["rubric"]["questions"]]

    md = []
    md.append(f"# {assignment['name']} — Grading Summary\n")
    md.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    md.append(f"**Students:** {len(reports)}\n")
    md.append(f"**Models:**")
    md.append(f"  - Assessor 1: {config['models']['assessor1']['model']}")
    md.append(f"  - Assessor 2: {config['models']['assessor2']['model']}")
    md.append(f"  - Moderator: {config['models']['moderator']['model']}\n")

    # Score table
    md.append("## Scores\n")
    md.append("| Student | Score | Max | Percentage |")
    md.append("|---------|-------|-----|------------|")

    for r in sorted(reports, key=lambda x: x.percentage, reverse=True):
        md.append(
            f"| {r.student_name or r.student_id} "
            f"| {r.total_score:.1f} "
            f"| {r.total_max:.1f} "
            f"| {r.percentage:.1f}% |"
        )

    # Statistics
    if reports:
        scores = [r.percentage for r in reports]
        avg = sum(scores) / len(scores)
        md.append(f"\n## Statistics\n")
        md.append(f"- **Average:** {avg:.1f}%")
        md.append(f"- **Highest:** {max(scores):.1f}%")
        md.append(f"- **Lowest:** {min(scores):.1f}%")

    # Disagreements
    disagreements = []
    for r in reports:
        for fg in r.final_grades:
            if fg.disagreement:
                disagreements.append((r, fg))

    if disagreements:
        md.append(f"\n## Disagreements ({len(disagreements)})\n")
        md.append("Cases where assessors differed by >10% of max points:\n")
        for r, fg in disagreements:
            md.append(
                f"- **{r.student_name} / {fg.question_id}**: "
                f"Assessor 1: {fg.assessor1_score}, "
                f"Assessor 2: {fg.assessor2_score}, "
                f"Final: {fg.score}"
            )
            if fg.moderator_notes:
                md.append(f"  > {fg.moderator_notes}")

    summary_file = Path(output_dir) / "SUMMARY.md"
    summary_file.write_text("\n".join(md))
    print(f"\nSummary saved: {summary_file}")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Three-model grading pipeline")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--submission", help="Grade a single submission (JSON file)")
    parser.add_argument("--resume", action="store_true", help="Skip already-graded submissions")
    args = parser.parse_args()

    config = load_config(args.config)
    input_path = config.get("input", {}).get("path")
    output_dir = config.get("output", {}).get("path", "output")

    if not input_path:
        print("ERROR: No input path in config", file=sys.stderr)
        sys.exit(1)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if args.submission:
        # Single submission mode
        submissions = load_submissions(args.submission)
        if len(submissions) != 1:
            print("ERROR: Single submission file should contain exactly one student", file=sys.stderr)
            sys.exit(1)
        reports = [grade_submission(submissions[0], config, output_dir)]
    else:
        # Batch mode
        submissions = load_submissions(input_path)
        graded = load_existing_results(output_dir) if args.resume else set()

        if graded:
            print(f"Skipping {len(graded)} already-graded submissions")
            submissions = [s for s in submissions if s.student_id not in graded]

        reports = []
        for sub in submissions:
            try:
                report = grade_submission(sub, config, output_dir)
                reports.append(report)
            except Exception as e:
                print(f"\n  ERROR grading {sub.student_id}: {e}")
                traceback.print_exc()

    if reports:
        generate_summary_report(reports, config, output_dir)

    print(f"\nDone. Graded {len(reports)} submission(s).")


if __name__ == "__main__":
    main()
