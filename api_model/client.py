"""One question to the API, with a cache on disk so that it is paid only once.

Each saved answer keeps its tokens, cost and duration. The evaluation (step 4)
needs them to compare accuracy and cost for different thresholds.
"""

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import requests

from api_model.providers import PROVIDERS, cost_in_dollars
from local_model import build_prompt

# Includes the tokens used to think. It limits the price of one call: 0.01 dollar
# at 5 dollars per million tokens.
MAX_TOKENS = 2000
WAIT_BEFORE_RETRY = (2, 8)  # seconds


class ApiError(RuntimeError):
    """The API gave no answer. The message says what to do."""


class EmptyAnswer(ApiError):
    """The API was paid but gave no text. Asking again would give the same."""

    def __init__(self, message: str, answer: "ApiAnswer"):
        super().__init__(message)
        self.answer = answer


@dataclass(frozen=True)
class ApiAnswer:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost: float | None  # dollars; None if the price of the model is not known
    seconds: float
    from_cache: bool = False  # True: nothing was paid this time


class ApiModel:
    def __init__(
        self,
        provider: str,
        model: str,
        key: str,
        reasoning_effort: str = "low",
        cache_path: str | Path | None = "cache/api_answers.json",
    ):
        self.provider_id = provider
        self.provider = PROVIDERS[provider]
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._key = key
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = self._load_cache()

    def answer(self, question: str) -> ApiAnswer:
        """Return the saved answer if there is one, otherwise call the API."""
        body = self._body(question)
        cache_key = self._cache_key(body)
        from_cache = cache_key in self.cache
        if not from_cache:
            start = time.perf_counter()
            reply = self._send(body)
            try:
                answer = self._read(reply, time.perf_counter() - start)
            except (KeyError, IndexError, TypeError) as error:
                raise ApiError(
                    f"Unexpected reply from {self.provider.name}: {str(reply)[:300]}"
                ) from error
            self.cache[cache_key] = asdict(answer)
            self._save_cache()

        answer = replace(ApiAnswer(**self.cache[cache_key]), from_cache=from_cache)
        if not answer.text:
            raise EmptyAnswer(
                f"{self.model} returned an empty answer. It may have refused, or used its "
                f"{MAX_TOKENS} tokens to think (MAX_TOKENS in api_model/client.py).",
                answer,
            )
        return answer

    def is_saved(self, question: str) -> bool:
        return self._cache_key(self._body(question)) in self.cache

    def _body(self, question: str) -> dict:
        # Same prompt as the local model, so that the two answers are comparable.
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": build_prompt(question)}],
            self.provider.max_tokens_name: MAX_TOKENS,
        }
        if self.reasoning_effort != "off":  # some models refuse this parameter
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def _cache_key(self, body: dict) -> str:
        return json.dumps([self.provider_id, body], ensure_ascii=False, sort_keys=True)

    def total_cost(self) -> float:
        """Dollars paid for all the saved answers (unknown prices count as 0)."""
        return sum(saved["cost"] or 0 for saved in self.cache.values())

    def _send(self, body: dict) -> dict:
        name, key_name = self.provider.name, self.provider.key_name
        if not self._key:
            raise ApiError(f"No {name} key. Add {key_name} to the file .env.")

        for wait in (*WAIT_BEFORE_RETRY, None):
            try:
                response = requests.post(
                    self.provider.url,
                    json=body,
                    headers={"Authorization": f"Bearer {self._key}"},
                    timeout=60,
                )
            except requests.RequestException as error:
                # Not sent again: the first request may already have been paid.
                raise ApiError(
                    f"No answer from {name} ({type(error).__name__}). Check the connection."
                ) from error
            if response.ok:
                try:
                    return response.json()
                except ValueError as error:  # for example the login page of a Wi-Fi
                    raise ApiError(f"The reply is not from {name}. Check the connection.") from error
            no_credit = response.status_code == 402 or "insufficient_quota" in response.text
            busy = response.status_code == 429 or response.status_code >= 500
            if no_credit or not busy or wait is None:
                break
            time.sleep(wait)

        if response.status_code == 401:
            raise ApiError(f"{name} refused the key. Check {key_name} in the file .env.")
        if no_credit:
            raise ApiError(f"No credit left on the {name} account.")
        raise ApiError(f"{name} returned error {response.status_code}: {response.text[:300]}")

    def _read(self, reply: dict, seconds: float) -> ApiAnswer:
        choice = reply["choices"][0]
        if choice.get("finish_reason") == "error":  # the answer is incomplete
            raise KeyError("finish_reason")
        content = choice["message"]["content"] or ""
        if isinstance(content, list):
            # Mistral separates the thinking from the text. Keep the text.
            content = "".join(part["text"] for part in content if part["type"] == "text")
        usage = reply["usage"]
        return ApiAnswer(
            text=content.strip(),
            provider=self.provider.name,
            model=self.model,
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            cost=cost_in_dollars(self.model, usage),
            seconds=round(seconds, 2),
        )

    def _load_cache(self) -> dict[str, dict]:
        if self.cache_path and self.cache_path.exists():
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        return {}

    def _save_cache(self) -> None:
        if self.cache_path:
            # Another tab or ask.py may have saved answers meanwhile: keep them too.
            self.cache = {**self._load_cache(), **self.cache}
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Write next to the file, then rename: an interruption cannot corrupt it.
            temporary = self.cache_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            temporary.replace(self.cache_path)
