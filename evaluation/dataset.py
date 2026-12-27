"""The TriviaQA questions of the evaluation, and the judge of the brief."""

import json
import re
import string
import unicodedata
from dataclasses import dataclass
from pathlib import Path

DATA_FILE = Path(__file__).parent.parent / "data" / "triviaqa.json"


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answer: str  # the main reference answer, for display
    aliases: list[str]  # all the accepted answers


def load_questions(part: str) -> list[Question]:
    """`part` is "evaluation" (50 questions) or "calibration" (100 others)."""
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return [Question(**item) for item in data[part]]


def is_correct(answer: str, question: Question) -> bool:
    """True if one of the reference answers appears in the answer (rule of the brief).

    Only whole words count: "Iran" is not found in "Tirana".
    """
    text = f" {normalise(answer)} "
    names = {normalise(alias) for alias in [question.answer, *question.aliases]}
    return any(f" {name} " in text for name in names if name)


def normalise(text: str) -> str:
    """Lower case, without accents, punctuation, or the words a, an and the."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"['‘’`]", "", text)
    text = re.sub(f"[{re.escape(string.punctuation)}–—“”]", " ", text)
    return " ".join(word for word in text.split() if word not in ("a", "an", "the"))
