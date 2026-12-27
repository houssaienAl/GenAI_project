"""Sample the local answers of all the questions and save them (the slow part)."""

import json
from dataclasses import asdict
from pathlib import Path

from evaluation.dataset import load_questions
from local_model import LocalModel

# The evaluation compares M = 3, 5 and 10. The calibration only needs the M = 5 of
# the assistant.
SAMPLES = {"evaluation": 10, "calibration": 5}


def run_local(backend, folder: Path) -> None:
    # The cache in cache/answers.json lets an interrupted run continue where it stopped.
    model = LocalModel(backend)
    result = {"model": model.describe()}
    for part, m in SAMPLES.items():
        questions = load_questions(part)
        result[part] = {}
        for number, question in enumerate(questions, start=1):
            answers = model.answers(question.question, m=m)
            result[part][question.id] = [asdict(answer) for answer in answers]
            print(f"\r{part}: {number}/{len(questions)}", end="", flush=True)
        print()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "answers.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
