"""Sampling M short answers per question, with a cache on disk.

This file does not know which tool runs the model. It only needs a backend, an
object with two methods:
    generate(prompt, seed) -> Generation
    describe() -> dict with the exact model name, size and settings
To use another tool, write another backend (see ollama.py and huggingface.py).
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from uncertainty import SampledAnswer

INSTRUCTION = "Answer the following question as briefly as possible."  # from the brief
TEMPERATURE = 1.0  # so that answers are drawn with the same p(s | x) that we report
MAX_NEW_TOKENS = 50


@dataclass(frozen=True)
class Generation:
    """One sampled answer and the natural log of each token probability.

    `end_logprob` is the log-probability of stopping right after the text. It is
    kept apart from the other tokens so that nobody can forget it.
    """

    text: str
    token_logprobs: list[float]
    end_logprob: float

    def to_sampled_answer(self) -> SampledAnswer:
        return SampledAnswer.from_token_logprobs(
            self.text, [*self.token_logprobs, self.end_logprob]
        )


def build_prompt(question: str) -> str:
    return f"{INSTRUCTION}\nQuestion: {question.strip()}\nAnswer:"


class LocalModel:
    """Gives M sampled answers to a question, reusing those already on disk."""

    def __init__(self, backend, cache_path: str | Path | None = "cache/answers.json"):
        self.backend = backend
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, list[dict]] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self._description: dict | None = None

    def describe(self) -> dict:
        """Exact model name, size and settings (asked once, then remembered)."""
        if self._description is None:
            self._description = self.backend.describe()
        return self._description

    def answers(self, question: str, m: int = 5) -> list[SampledAnswer]:
        """Return M answers. Only the missing ones are generated.

        Answer number i always uses seed i. So the 5 answers of M = 5 are the
        first 5 of M = 10, and going from 5 to 10 generates only 5 more.
        """
        if m < 1:
            raise ValueError("M must be at least 1.")
        prompt = build_prompt(question)
        # The model description is in the key, so another model never reuses these
        # answers. If you change the code of a backend, delete the cache file.
        key = json.dumps([self.describe(), prompt], ensure_ascii=False, sort_keys=True)
        saved = self.cache.setdefault(key, [])
        while len(saved) < m:
            saved.append(asdict(self.backend.generate(prompt, seed=len(saved))))
            self._save_cache()
        return [Generation(**item).to_sampled_answer() for item in saved[:m]]

    def _save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Write next to the file, then rename: an interruption cannot corrupt it.
            temporary = self.cache_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            temporary.replace(self.cache_path)
