"""Backend for Ollama (recommended by the brief).

Ollama returns the log-probability of every token of the text, but NOT of the
end-of-sequence token, which p(s | x) needs. We get it with a second request:
    1. sample an answer, for example "Paris";
    2. send the prompt followed by "Paris", and ask for the 20 most likely next
       tokens. The end token is among them, with its log-probability.
"""

import json
import urllib.error
import urllib.request

from local_model.sampler import MAX_NEW_TOKENS, TEMPERATURE, Generation

DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_URL = "http://localhost:11434"

# What each model family expects around a user message. We write it ourselves
# because the second request must continue exactly the same text as the first.
CHAT_FORMATS = {
    "llama": (
        "<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    ),
    "qwen2": "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
}


class OllamaBackend:
    def __init__(self, model: str = DEFAULT_MODEL, url: str = DEFAULT_URL):
        self.model = model
        self.url = url.rstrip("/")
        self._chat_format: str | None = None

    def generate(self, prompt: str, seed: int) -> Generation:
        text_so_far = self._format_prompt(prompt)
        reply = self.request_tokens(text_so_far, seed=seed, max_tokens=MAX_NEW_TOKENS)
        answer = reply["response"]
        return Generation(
            text=answer,
            token_logprobs=[token["logprob"] for token in reply.get("logprobs") or []],
            end_logprob=self.end_logprob(text_so_far + answer),
        )

    def end_logprob(self, text: str) -> float:
        """Log-probability that the model stops right after `text`."""
        # If the model really stopped here, Ollama would return nothing at all.
        # Asking for JSON forces it to write "{" instead. This does not change the
        # list we read: it holds the probabilities before the JSON rule applies.
        reply = self.request_tokens(text, seed=0, max_tokens=1, format="json")
        if not reply.get("logprobs"):
            raise RuntimeError("Ollama returned no log-probabilities. Run check_ollama.py.")
        candidates = reply["logprobs"][0]["top_logprobs"]  # most likely first
        for candidate in candidates:
            if candidate["token"] == "":  # special tokens are returned without text
                return candidate["logprob"]
        # Not in the top 20: it is at most as likely as the 20th.
        return candidates[-1]["logprob"]

    def request_tokens(self, text: str, seed: int, max_tokens: int, **extra) -> dict:
        """Continue `text` exactly as it is, with log-probabilities."""
        return self.call(
            "/api/generate",
            {
                "model": self.model,
                "prompt": text,
                "raw": True,  # do not add the chat format, `text` already has it
                "stream": False,
                "logprobs": True,
                "top_logprobs": 20,  # the maximum
                "options": {
                    "temperature": TEMPERATURE,
                    # Ollama's defaults cut unlikely tokens: switch that off.
                    "top_k": 0,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "repeat_penalty": 1.0,
                    "seed": seed,
                    "num_predict": max_tokens,
                    "num_ctx": 2048,  # enough for short questions, saves memory
                },
                **extra,
            },
        )

    def describe(self) -> dict:
        for model in self.call("/api/tags")["models"]:
            if model["name"] in (self.model, f"{self.model}:latest"):
                return {
                    "backend": "ollama",
                    "model": model["name"],
                    "parameters": model["details"]["parameter_size"],
                    "quantization": model["details"]["quantization_level"],
                    "size_gb": round(model["size"] / 1e9, 2),
                    "digest": model["digest"][:12],
                    "temperature": TEMPERATURE,
                    "max_new_tokens": MAX_NEW_TOKENS,
                }
        raise RuntimeError(f"Model not found. Download it with: ollama pull {self.model}")

    def _format_prompt(self, prompt: str) -> str:
        if self._chat_format is None:
            family = self.call("/api/show", {"model": self.model})["details"]["family"]
            if family not in CHAT_FORMATS:
                raise RuntimeError(
                    f"No chat format for the model family {family!r}: add it to CHAT_FORMATS."
                )
            self._chat_format = CHAT_FORMATS[family]
        return self._chat_format.format(prompt=prompt)

    def call(self, path: str, body: dict | None = None) -> dict:
        """Send one request to the Ollama server and return its JSON answer."""
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Ollama refused the request: {error.read().decode()}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"No Ollama server at {self.url}. Open the Ollama app.") from error
