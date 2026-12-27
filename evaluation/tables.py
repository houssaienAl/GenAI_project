"""Write the results as Markdown tables and as a CSV file."""

import csv
from pathlib import Path


def results(summary: dict) -> str:
    n = summary["questions"]
    model = summary["local_model"]
    calibration = summary["calibration"]
    parts = [
        "# Results of the evaluation",
        "Written by `evaluate.py`: do not edit by hand.",
        f"Local model: {model['model']}, {model['parameters']} parameters, "
        f"{model['quantization']}. It answers {summary['local_correct']} of the {n} "
        "questions correctly (M = 5).",
        "## AUROC, with its 95% interval",
        table(
            ["Questions", "Correct", "EVSE", "SE", "EVSE - SE (95%)"],
            [
                [f"{n} evaluation, M = {m}", *auroc_cells(s, n)]
                for m, s in summary["by_m"].items()
            ]
            + [
                [
                    f"{calibration['questions']} calibration, M = 5",
                    *auroc_cells(calibration, calibration["questions"]),
                ]
            ],
        ),
        "## Influence of M",
        table(
            ["M", "AUROC EVSE, answers of M = 5", "AUROC SE, answers of M = 5",
             "Mean EVSE", "Mean unobserved mass", "API calls at the threshold"],
            [
                [m, f"{s['auroc_evse_same_answers']:.2f}", f"{s['auroc_se_same_answers']:.2f}",
                 f"{s['mean_evse']:.2f}", f"{s['mean_unobserved']:.2f}", s["api_calls"]]
                for m, s in summary["by_m"].items()
            ],
        ),
        f"## Threshold: {summary['threshold']:.2f} bits",
        f"Chosen on the {calibration['questions']} calibration questions, then applied to "
        f"the {n} evaluation questions.",
        table(
            ["Threshold", "API calls", "Calls saved", "Wrong answers escalated",
             "Right answers escalated", "Right among answers kept",
             "Final accuracy", "API cost ($)"],
            [trade_off_row(row, summary) for row in summary["trade_off"]],
        ),
    ]
    if "api" in summary:
        api = summary["api"]
        parts.append(
            f"API model alone ({api['model']}, {api['provider']}): {api['correct']}/{n} "
            f"correct, {dollars(api['cost'])} dollars, {api['mean_seconds']:.1f} s per question."
        )
    else:
        parts.append(
            "Final accuracy and cost are not measured yet: run `python evaluate.py --api`."
        )
    return "\n\n".join(parts) + "\n"


def auroc_cells(scores: dict, n: int) -> list[str]:
    def cell(name: str) -> str:
        low, high = scores[f"auroc_{name}_95"]
        return f"{scores[f'auroc_{name}']:.2f} ({low:.2f} to {high:.2f})"

    low, high = scores["evse_minus_se_95"]
    return [f"{scores['correct']}/{n}", cell("evse"), cell("se"), f"{low:+.2f} to {high:+.2f}"]


def trade_off_row(row: dict, summary: dict) -> list[str]:
    n = summary["questions"]
    kept = row["wrong_kept"] + row["right_kept"]
    chosen = " (chosen)" if row["threshold"] == summary["threshold"] else ""
    return [
        f"{row['threshold']:.2f}{chosen}",
        row["api_calls"],
        f"{1 - row['api_calls'] / n:.0%}",
        f"{row['wrong_escalated']}/{row['wrong_escalated'] + row['wrong_kept']}",
        f"{row['right_escalated']}/{row['right_escalated'] + row['right_kept']}",
        f"{row['right_kept']}/{kept}",
        "not measured" if row["correct"] is None else f"{row['correct']}/{n}",
        "not measured" if row["correct"] is None else dollars(row["cost"]),
    ]


def dollars(cost: float | None) -> str:
    return "unknown" if cost is None else f"{cost:.4f}"


def table(header: list, rows: list[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def write_questions(path: Path, scored, summary: dict, api_results) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["question", "reference", "local_answer", "local_correct", "evse", "se",
             "unobserved", "escalated", "api_answer", "api_correct"]
        )
        for number, item in enumerate(scored):
            api = api_results[number] if api_results else None
            scores = item.uncertainty
            writer.writerow(
                [item.question.question, item.question.answer, item.local_answer,
                 not item.wrong, f"{scores.evse:.3f}", f"{scores.se:.3f}",
                 f"{scores.unobserved_mass:.3f}", scores.evse > summary["threshold"],
                 api.text if api else "", not api.wrong if api else ""]
            )
