# Grading Pipeline

Three-model grading pipeline for evaluating student work. Two independent assessors grade submissions against a rubric, then a moderator reconciles disagreements.

## How It Works

1. **Assessor 1** evaluates each submission against the rubric
2. **Assessor 2** independently evaluates the same submission (different model/provider)
3. **Moderator** compares both assessments — accepts if they agree, arbitrates if they disagree
4. Individual reports + summary generated as JSON + Markdown

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set up your API keys
cp .env.example .env
# Edit .env with your actual keys

# Copy and customize the config
cp config.example.yaml config.yaml
# Edit config.yaml with your assignment, rubric, and model choices

# Run it
python grade.py --config config.yaml

# Grade a single submission
python grade.py --config config.yaml --submission student_001.json

# Resume after interruption (skips already-graded)
python grade.py --config config.yaml --resume
```

## Configuration

### `.env` (secrets, never committed)

```
GRADER_ALIBABA_API_KEY=your-key-here
GRADER_OPENROUTER_API_KEY=your-key-here
```

### `config.yaml` (assignment-specific, committed)

- **assignment**: Name and description
- **input.path**: JSON file with student submissions
- **output.path**: Directory for reports
- **rubric.questions**: Array of questions with criteria
- **models.assessor1/2/moderator**: Model configs (provider, model, base_url, env var for key)

### Submission Format (JSON)

```json
[
  {
    "student_id": "STU001",
    "student_name": "Jane Smith",
    "answers": {
      "Q1": "student answer text here",
      "Q2": "another answer"
    }
  }
]
```

## Output

- `output/graded_<student_id>.json` — Full report per student
- `output/SUMMARY.md` — Score table, statistics, disagreements

## Why Three Models?

Single-model grading has no self-check. Two models with a moderator:

- Catches idiosyncratic grading behavior
- Models disagree on edge cases — moderator resolves
- You get a paper trail: assessor scores + moderator reasoning
- Swap models per assignment (use different providers to reduce correlated errors)
