"""The evaluation of the brief, on 50 TriviaQA questions, and our two extensions.

    python evaluate.py               scores from the saved answers: no model, no cost
    python evaluate.py --api         also asks the API (about 0.05 dollar), fills the report
    python evaluate.py --run-local --folder results-mac
                                     samples new answers with Ollama on this computer

What is saved in the folder (default: results/):
    answers.json       sampled local answers (from --run-local)
    api_answers.json   answers of the API (from --api)
    results.md         all the tables      questions.csv   one line per question
    summary.json       all the numbers     *.png           the charts
"""

import argparse
import json
import sys
from pathlib import Path

from api_model import ApiError
from assistant import BACKENDS, build_api_model
from evaluation import charts, tables
from evaluation.ask_api import all_saved, ask_api
from evaluation.dataset import load_questions
from evaluation.run_local import run_local
from evaluation.scoring import score_questions
from evaluation.summary import summarise
from settings import load_settings
from uncertainty.nli import NliModel

RESULTS = Path("results")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--api", action="store_true", help="ask the 50 questions to the API")
    parser.add_argument("--run-local", action="store_true", help="sample new local answers")
    parser.add_argument("--folder", type=Path, default=RESULTS)
    args = parser.parse_args()
    try:
        return evaluate(args.folder, args.run_local, args.api)
    except (ApiError, RuntimeError, ValueError) as error:
        print(f"\nPROBLEM: {error}")
        return 1


def evaluate(folder: Path, new_local_answers: bool, with_api: bool) -> int:
    settings = load_settings()
    is_report_folder = folder.resolve() == RESULTS.resolve()
    answers_file = folder / "answers.json"
    if new_local_answers:
        if is_report_folder:
            raise ValueError(
                "results/ holds the answers used in the report. "
                "Add --folder results-mac to keep both."
            )
        backend = BACKENDS[settings.local_backend]
        run_local(backend(settings.local_model) if settings.local_model else backend(), folder)
    if not answers_file.exists():
        raise ValueError(f"No {answers_file}. Run with --run-local first.")
    answers = json.loads(answers_file.read_text(encoding="utf-8"))

    nli = NliModel(cache_path=folder / "nli.json")
    questions = load_questions("evaluation")
    by_m = {m: score_questions(questions, answers["evaluation"], nli, m) for m in (3, 5, 10)}
    calibration = score_questions(
        load_questions("calibration"), answers["calibration"], nli, m=5
    )

    # Without --api we never pay, but we use the answers of the API already saved.
    api_model = build_api_model(settings, cache_path=folder / "api_answers.json")
    with_api = with_api or all_saved(questions, api_model)
    api_results = ask_api(questions, api_model) if with_api else None

    summary = summarise(answers["model"], by_m, calibration, api_results)
    if with_api:
        summary["api"]["model"] = settings.api_model
        summary["api"]["provider"] = api_model.provider.name
    (folder / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    tables.write_questions(folder / "questions.csv", by_m[5], summary, api_results)
    text = tables.results(summary)
    (folder / "results.md").write_text(text, encoding="utf-8")
    charts.scores(folder / "scores.png", by_m[5], summary["threshold"])
    if with_api:
        charts.trade_off(folder / "trade_off.png", summary)
    print(text)

    if with_api and is_report_folder:
        from report.fill import fill_report  # needs python-docx

        print(fill_report(folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
