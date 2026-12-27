"""Entailment between two answers with a small local NLI model."""

import json
from pathlib import Path

# The brief suggests microsoft/deberta-large-mnli, but its weights are stored in an
# old format that recent PyTorch refuses to load safely. This one is smaller,
# loads normally, and gave the paper's clusters on its running example.
DEFAULT_MODEL = "cross-encoder/nli-deberta-v3-base"


class NliModel:
    """Tells whether one answer entails another, for a given question.

    Results are kept in a JSON file when `cache_path` is given, so that scores
    can be recomputed (other M, other threshold) without running the model.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_path: str | Path | None = None):
        self.model_name = model_name
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self._model = None  # loaded only if a pair is not in the cache
        self._tokenizer = None

    def for_question(self, question: str):
        """Return the entails(a, b) function to give to `score_answers`.

        The question is put before each answer, as in the authors' code: "1912"
        alone means little, "When did the Titanic sink? 1912" is a statement.
        """
        return lambda a, b: self.label(f"{question} {a}", f"{question} {b}") == "entailment"

    def label(self, premise: str, hypothesis: str) -> str:
        """Return "entailment", "neutral" or "contradiction"."""
        key = json.dumps([self.model_name, premise, hypothesis], ensure_ascii=False)
        if key not in self.cache:
            self.cache[key] = self._predict(premise, hypothesis)
        return self.cache[key]

    def save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Write next to the file, then rename: an interruption cannot corrupt it.
            temporary = self.cache_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            temporary.replace(self.cache_path)

    def _predict(self, premise: str, hypothesis: str) -> str:
        import torch  # imported here so that the scores work without PyTorch

        if self._model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.eval()
        inputs = self._tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
        with torch.no_grad():
            best = int(self._model(**inputs).logits.argmax())
        return self._model.config.id2label[best].lower()
