"""The API is replaced by a small server on this computer: no key, no cost."""

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from api_model import PROVIDERS, ApiError, ApiModel, client
from assistant import HybridAssistant, choose_local_answer
from settings import DEFAULT_THRESHOLD, load_settings
from uncertainty import SampledAnswer, score_answers


def reply(content="Paris", **usage):
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, **usage},
    }


@pytest.fixture
def fake_api(monkeypatch):
    """Replaces the three APIs. Set `replies`, then read `requests`."""

    class Handler(BaseHTTPRequestHandler):
        replies = [(200, reply())]  # the last one is repeated
        requests = []

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Handler.requests.append((self.headers["Authorization"], body))
            replies = Handler.replies
            status, content = replies.pop(0) if len(replies) > 1 else replies[0]
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(content).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name, provider in PROVIDERS.items():
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setitem(PROVIDERS, name, replace(provider, url=url))
    monkeypatch.setattr(client, "WAIT_BEFORE_RETRY", (0, 0))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield Handler
    server.shutdown()


def api(tmp_path, provider="openai", key="test-key", **options):
    model = options.pop("model", PROVIDERS[provider].default_model)
    return ApiModel(provider, model, key, cache_path=tmp_path / "api.json", **options)


@pytest.mark.parametrize(
    "provider, limit",
    [("openai", "max_completion_tokens"), ("mistral", "max_tokens"),
     ("openrouter", "max_completion_tokens")],
)
def test_request_sent_to_each_provider(fake_api, tmp_path, provider, limit):
    api(tmp_path, provider).answer("What is the capital of France?")
    authorization, body = fake_api.requests[0]
    assert authorization == "Bearer test-key"
    assert body["model"] == PROVIDERS[provider].default_model
    assert "capital of France" in body["messages"][0]["content"]
    assert body[limit] == client.MAX_TOKENS
    assert body["reasoning_effort"] == "low"


def test_reasoning_effort_can_be_switched_off(fake_api, tmp_path):
    api(tmp_path, reasoning_effort="off").answer("Who?")
    assert "reasoning_effort" not in fake_api.requests[0][1]


def test_tokens_and_cost_are_recorded(fake_api, tmp_path):
    answer = api(tmp_path).answer("Who?")
    assert (answer.input_tokens, answer.output_tokens) == (100, 20)
    # gpt-6.1-terra: 100 tokens at 1 dollar and 20 at 5 dollars per million
    assert answer.cost == pytest.approx(0.0002)


def test_openrouter_gives_the_cost_itself(fake_api, tmp_path):
    fake_api.replies = [(200, reply(cost=0.003))]
    assert api(tmp_path, "openrouter").answer("Who?").cost == 0.003


def test_unknown_price_is_not_counted_as_free(fake_api, tmp_path):
    assert api(tmp_path, model="another-model").answer("Who?").cost is None


def test_same_question_is_paid_once(fake_api, tmp_path):
    first = api(tmp_path).answer("Who?")
    again = api(tmp_path).answer("Who?")  # a new object reads the file
    assert len(fake_api.requests) == 1
    assert not first.from_cache and again.from_cache
    assert again.cost == first.cost == api(tmp_path).total_cost()
    api(tmp_path, model="gpt-6-luna").answer("Who?")  # another model is asked
    assert len(fake_api.requests) == 2


def test_mistral_thinking_is_left_out(fake_api, tmp_path):
    thinking = {"type": "thinking", "thinking": [{"type": "text", "text": "Hmm"}]}
    fake_api.replies = [(200, reply([thinking, {"type": "text", "text": "Paris"}]))]
    assert api(tmp_path, "mistral").answer("Who?").text == "Paris"


def test_answer_cut_before_any_text_is_an_error_but_its_cost_is_kept(fake_api, tmp_path):
    fake_api.replies = [(200, reply(None))]
    model = api(tmp_path)
    for _ in range(2):
        with pytest.raises(ApiError, match="empty answer"):
            model.answer("Who?")
    assert len(fake_api.requests) == 1
    assert model.total_cost() > 0


@pytest.mark.parametrize(
    "content",
    [
        {"error": {"message": "provider failed"}},  # OpenRouter can do this with status 200
        {"choices": [{"finish_reason": "error", "message": {"content": "The capi"}}]},
        {"choices": [{"message": {"content": "Paris"}}]},  # no usage
    ],
)
def test_broken_reply_is_an_api_error_and_is_not_saved(fake_api, tmp_path, content):
    fake_api.replies = [(200, content)]
    model = api(tmp_path)
    with pytest.raises(ApiError, match="Unexpected reply"):
        model.answer("Who?")
    assert model.cache == {}


def test_two_tabs_keep_the_answers_of_each_other(fake_api, tmp_path):
    first, second = api(tmp_path), api(tmp_path)
    first.answer("Who?")
    second.answer("Where?")
    assert len(api(tmp_path).cache) == 2


@pytest.mark.parametrize(
    "status, content, message, calls",
    [
        (401, {"error": "bad key: test-key"}, "OPENAI_API_KEY", 1),
        (402, {}, "No credit", 1),
        (429, {"error": {"code": "insufficient_quota"}}, "No credit", 1),
        (404, {"error": "no such model"}, "no such model", 1),
        (503, {}, "error 503", 3),
    ],
)
def test_api_errors_are_explained(fake_api, tmp_path, status, content, message, calls):
    fake_api.replies = [(status, content)]
    with pytest.raises(ApiError, match=message) as error:
        api(tmp_path).answer("Who?")
    assert "test-key" not in str(error.value)
    assert len(fake_api.requests) == calls


def test_busy_api_is_asked_again(fake_api, tmp_path):
    fake_api.replies = [(429, {}), (200, reply())]
    assert api(tmp_path).answer("Who?").text == "Paris"


class FakeLocalModel:
    def __init__(self, *samples):
        self.samples = [SampledAnswer(text, p) for text, p in samples]

    def answers(self, question, m):
        return self.samples[:m]

    def describe(self):
        return {"model": "fake-local"}


class FakeNli:
    def for_question(self, question):
        return lambda a, b: a.lower() == b.lower()

    def save_cache(self):
        pass


CONFIDENT = [("Lyon", 0.02), ("Paris", 0.95)]
UNCERTAIN = [("Lyon", 0.2), ("Nice", 0.1)]


def ask(samples, api_model, threshold=1.0):
    return HybridAssistant(FakeLocalModel(*samples), FakeNli()).ask("Who?", api_model, threshold)


def test_confident_question_stays_local(fake_api, tmp_path):
    result = ask(CONFIDENT, api(tmp_path))
    assert result.final_answer == "Paris"
    assert result.answered_by == "Local model fake-local"
    assert fake_api.requests == []


def test_uncertain_question_goes_to_the_api(fake_api, tmp_path):
    result = ask(UNCERTAIN, api(tmp_path))
    assert result.is_uncertain
    assert (result.final_answer, result.local_answer) == ("Paris", "Lyon")
    assert "gpt-6.1-terra" in result.answered_by


def test_threshold_itself_is_not_above_the_threshold(fake_api, tmp_path):
    evse = ask(UNCERTAIN, api(tmp_path), threshold=9).uncertainty.evse
    assert ask(UNCERTAIN, api(tmp_path), threshold=evse).api_answer is None


def test_without_a_key_the_local_answer_is_kept_with_a_warning(fake_api, tmp_path):
    result = ask(UNCERTAIN, api(tmp_path, key=""))
    assert result.final_answer == "Lyon"
    assert "OPENAI_API_KEY" in result.api_error
    assert fake_api.requests == []


def test_local_answer_is_the_best_wording_of_the_best_meaning():
    samples = [SampledAnswer("Lyon", 0.35), SampledAnswer("paris", 0.2), SampledAnswer("Paris", 0.3)]
    scores = score_answers(samples, lambda a, b: a.lower() == b.lower())
    assert choose_local_answer(samples, scores) == "Paris"


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    for name in ("API_PROVIDER", "API_MODEL", "MISTRAL_API_KEY", "EVSE_THRESHOLD"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / ".env"


def test_settings_without_a_file(env_file):
    settings = load_settings(env_file)
    assert settings.provider == "openai" and settings.api_model == "gpt-6.1-terra"
    assert settings.threshold == DEFAULT_THRESHOLD


def test_one_setting_switches_the_provider(env_file):
    env_file.write_text("API_PROVIDER=Mistral\nMISTRAL_API_KEY=abc\nEVSE_THRESHOLD=0.8\n")
    settings = load_settings(env_file)
    assert (settings.api_model, settings.api_key) == ("mistral-large-4-0", "abc")
    assert settings.threshold == 0.8
    assert "abc" not in repr(settings)


@pytest.mark.parametrize("line", ["API_PROVIDER=gemini", "EVSE_THRESHOLD=high", "EVSE_THRESHOLD=nan"])
def test_bad_settings_are_explained(env_file, line):
    env_file.write_text(line)
    with pytest.raises(ValueError, match=line.split("=")[0]):
        load_settings(env_file)
