"""Write the results of the API in report.docx.

`python evaluate.py --api` calls this. It only replaces the markers such as
[API correct], so the changes that the team made in the document are kept.
"""

import csv
import json
from pathlib import Path

REPORT = Path(__file__).parent / "report.docx"
CHART = "[API chart]"
CHART_WIDTH_CM = 14.5


def fill_report(results: Path, report: Path = REPORT) -> str:
    """Fill the markers. Returns the message to show to the user."""
    from docx import Document
    from docx.shared import Cm

    if not report.exists():
        return f"No {report}: the report was not filled. The numbers are in results.md."
    document = Document(report)
    values = marker_values(results)
    filled = 0
    for paragraph in all_paragraphs(document):
        if CHART in paragraph.text:
            paragraph.clear().add_run().add_picture(
                str(results / "trade_off.png"), width=Cm(CHART_WIDTH_CM)
            )
            filled += 1
            continue
        if any(marker in paragraph.text for marker in values):
            filled += fill_paragraph(paragraph, values)
    if not filled:
        return (
            f"No marker left in {report.name}: it was already filled. The new numbers are "
            f"in {results / 'results.md'}."
        )
    try:
        document.save(report)
    except PermissionError:
        raise RuntimeError(f"Close {report.name} in Word, then run this again.") from None
    message = f"{filled} results written in {report}. Read it again before you submit it."
    left = [p.text for p in all_paragraphs(document) if "[API " in p.text]
    if left:
        message += "\nStill to fill by hand:\n" + "\n".join(left)
    return message


def fill_paragraph(paragraph, values: dict[str, str]) -> int:
    """Word cuts a text in "runs". A marker cut in two is put back in one run first."""
    markers = [marker for marker in values if marker in paragraph.text]
    if not all(any(marker in run.text for run in paragraph.runs) for marker in markers):
        first, *others = paragraph.runs
        first.text = paragraph.text
        for run in others:
            run.text = ""
    for run in paragraph.runs:
        for marker in markers:
            if marker in run.text:
                run.text = run.text.replace(marker, values[marker])
                run.font.highlight_color = None
    return len(markers)


def all_paragraphs(document):
    yield from document.paragraphs
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                yield from cell.paragraphs


def marker_values(results: Path) -> dict[str, str]:
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    n, api = summary["questions"], summary["api"]

    def dollars(cost: float | None) -> str:
        return "unknown" if cost is None else f"{cost:.4f}"

    values = {
        "[API model]": f"{api['model']} ({api['provider']})",
        "[API correct]": f"{api['correct']}/{n}",
        "[API cost]": dollars(api["cost"]),
        "[API seconds]": f"{api['mean_seconds']:.1f}",
    }
    for row in summary["trade_off"]:
        name = f"{row['threshold']:.2f}"
        values[f"[API correct at {name}]"] = f"{row['correct']}/{n}"
        values[f"[API cost at {name}]"] = dollars(row["cost"])

    # The example of the report: "[API answer to: <question>]"
    with (results / "questions.csv").open(encoding="utf-8", newline="") as file:
        for line in csv.DictReader(file):
            values[f"[API answer to: {line['question']}]"] = line["api_answer"] or "(empty)"
    return values
