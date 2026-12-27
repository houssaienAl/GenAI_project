"""The hybrid assistant: small local model first, API only if it is uncertain.

    question -> M local answers -> EVSE -> EVSE <= threshold: local answer
                                        -> EVSE >  threshold: answer of the API
"""

from dataclasses import dataclass
from pathlib import Path

from api_model import ApiAnswer, ApiError, ApiModel
from local_model import HuggingFaceBackend, LocalModel, OllamaBackend
from settings import Settings
from uncertainty import SampledAnswer, UncertaintyResult, score_answers
from uncertainty.nli import NliModel

BACKENDS = {"ollama": OllamaBackend, "huggingface": HuggingFaceBackend}


@dataclass(frozen=True)
class AssistantResult:
    question: str
    samples: list[SampledAnswer]
    uncertainty: UncertaintyResult
    threshold: float
    local_answer: str
    local_model: str
    api_answer: ApiAnswer | None = None  # None: the question was not escalated...
    api_error: str | None = None  # ...or the API could not answer, for this reason

    @property
    def is_uncertain(self) -> bool:
        return self.uncertainty.evse > self.threshold

    @property
    def final_answer(self) -> str:
        return self.api_answer.text if self.api_answer else self.local_answer

    @property
    def answered_by(self) -> str:
        if self.api_answer:
            return f"API model {self.api_answer.model} ({self.api_answer.provider})"
        return f"Local model {self.local_model}"


class HybridAssistant:
    def __init__(self, local_model: LocalModel, nli: NliModel):
        self.local_model = local_model
        self.nli = nli

    def ask(
        self, question: str, api_model: ApiModel, threshold: float, m: int = 5
    ) -> AssistantResult:
        question = question.strip()
        samples = self.local_model.answers(question, m=m)
        uncertainty = score_answers(samples, self.nli.for_question(question))
        self.nli.save_cache()

        api_answer = api_error = None
        if uncertainty.evse > threshold:
            try:
                api_answer = api_model.answer(question)
            except ApiError as error:
                # Keep the local answer, and let the interface show the warning.
                api_error = str(error)

        return AssistantResult(
            question=question,
            samples=samples,
            uncertainty=uncertainty,
            threshold=threshold,
            local_answer=choose_local_answer(samples, uncertainty),
            local_model=self.local_model.describe()["model"],
            api_answer=api_answer,
            api_error=api_error,
        )


def choose_local_answer(samples: list[SampledAnswer], uncertainty: UncertaintyResult) -> str:
    """The most probable wording of the most probable meaning (cluster)."""
    probability = {sample.text: sample.probability for sample in samples}
    _, best_cluster = max(
        zip(uncertainty.cluster_probabilities, uncertainty.clusters), key=lambda pair: pair[0]
    )
    return max(best_cluster, key=probability.get).strip()


def build_assistant(backend: str = "ollama", model: str = "") -> HybridAssistant:
    if backend not in BACKENDS:
        raise ValueError(f"LOCAL_BACKEND is {backend!r}. Choose one of: {', '.join(BACKENDS)}.")
    local_model = LocalModel(BACKENDS[backend](**({"model": model} if model else {})))
    return HybridAssistant(local_model, NliModel(cache_path="cache/nli.json"))


def build_api_model(
    settings: Settings, cache_path: str | Path = "cache/api_answers.json"
) -> ApiModel:
    return ApiModel(
        settings.provider,
        settings.api_model,
        settings.api_key,
        settings.reasoning_effort,
        cache_path,
    )
