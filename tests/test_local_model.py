import math

import pytest

from local_model import Generation, LocalModel, OllamaBackend, build_prompt


class FakeBackend:
    """Stands for a real model: answers "answer 0", "answer 1"... and counts calls."""

    def __init__(self, name="fake"):
        self.name = name
        self.seeds = []

    def describe(self):
        return {"model": self.name}

    def generate(self, prompt, seed):
        self.seeds.append(seed)
        return Generation(f"answer {seed}", [math.log(0.5)], math.log(0.8))


def test_prompt_of_the_brief():
    prompt = build_prompt(" Who? ")
    assert prompt.startswith("Answer the following question as briefly as possible.")
    assert "Question: Who?\n" in prompt


def test_probability_includes_the_end_token():
    answer = Generation("paris", [math.log(0.5), math.log(0.5)], math.log(0.8)).to_sampled_answer()
    assert answer.probability == pytest.approx(0.2)


def test_five_answers_are_the_first_five_of_ten(tmp_path):
    backend = FakeBackend()
    model = LocalModel(backend, tmp_path / "answers.json")
    five = model.answers("Who?")
    ten = model.answers("Who?", m=10)
    assert len(five) == 5 and len(ten) == 10
    assert ten[:5] == five == model.answers("Who?", m=5)
    assert backend.seeds == list(range(10))  # nothing was generated twice


def test_answers_are_reused_from_the_disk(tmp_path):
    path = tmp_path / "answers.json"
    first = LocalModel(FakeBackend(), path).answers("Who?")
    backend = FakeBackend()
    assert LocalModel(backend, path).answers("Who?") == first
    assert backend.seeds == []


def test_another_model_or_question_does_not_reuse_answers(tmp_path):
    path = tmp_path / "answers.json"
    LocalModel(FakeBackend("a"), path).answers("Who?")
    backend = FakeBackend("b")
    model = LocalModel(backend, path)
    model.answers("Who?", m=3)
    model.answers("Where?", m=3)
    assert backend.seeds == [0, 1, 2, 0, 1, 2]


def test_m_must_be_positive():
    with pytest.raises(ValueError):
        LocalModel(FakeBackend(), None).answers("Who?", m=0)


def fake_ollama(candidates):
    """An OllamaBackend whose server replies are written by hand."""
    backend = OllamaBackend()
    requests = []

    def call(path, body=None):
        requests.append(body)
        if path == "/api/show":
            return {"details": {"family": "llama"}}
        if body.get("format") == "json":
            return {"logprobs": [{"token": "{", "logprob": -20, "top_logprobs": candidates}]}
        return {"response": "Paris.", "logprobs": [{"logprob": -0.1}, {"logprob": -0.2}]}

    backend.call = call
    return backend, requests


def test_ollama_end_token_comes_from_the_second_request():
    backend, requests = fake_ollama(
        [{"token": " is", "logprob": -0.4}, {"token": "", "logprob": -1.1}]
    )
    generation = backend.generate("Question", seed=3)
    assert generation == Generation("Paris.", [-0.1, -0.2], -1.1)
    first, second = requests[1:]
    assert first["options"]["seed"] == 3
    assert second["prompt"] == first["prompt"] + "Paris."


def test_ollama_end_token_outside_the_top_20_uses_the_last_candidate():
    backend, _ = fake_ollama([{"token": " is", "logprob": -0.4}, {"token": ",", "logprob": -9.0}])
    assert backend.end_logprob("text") == -9.0


def test_ollama_not_running_gives_a_clear_message():
    with pytest.raises(RuntimeError, match="Open the Ollama app"):
        OllamaBackend(url="http://127.0.0.1:9").describe()
