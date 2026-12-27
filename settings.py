"""The settings of the assistant, read from the private file .env.

Copy .env.example to .env and edit it. The file is read again at each question,
so a change needs no restart. What is written in .env wins over the environment
variables of the computer.
"""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from api_model.providers import PROVIDERS

ENV_FILE = Path(__file__).parent / ".env"

# Chosen by evaluate.py on 100 calibration questions, with llama3.2:3b and M = 5.
# Another local model needs its own evaluation.
DEFAULT_THRESHOLD = 1.95


@dataclass(frozen=True)
class Settings:
    provider: str  # "openai", "mistral" or "openrouter"
    api_model: str
    api_key: str = field(repr=False)  # repr=False: never printed by accident
    reasoning_effort: str
    threshold: float  # in bits: above it, the question goes to the API
    local_backend: str
    local_model: str  # empty: the default model of the backend


def load_settings(env_file: Path = ENV_FILE) -> Settings:
    in_file = dotenv_values(env_file)  # empty if the file does not exist

    def read(name: str, default: str = "") -> str:
        return (in_file.get(name) or os.environ.get(name) or default).strip()

    provider = read("API_PROVIDER", "openai").lower()
    if provider not in PROVIDERS:
        raise ValueError(f"API_PROVIDER is {provider!r}. Choose one of: {', '.join(PROVIDERS)}.")
    threshold = read("EVSE_THRESHOLD")
    try:
        threshold_value = float(threshold) if threshold else DEFAULT_THRESHOLD
        if not math.isfinite(threshold_value):
            raise ValueError
    except ValueError:
        raise ValueError(f"EVSE_THRESHOLD is {threshold!r}. Write a number, such as 1.5.") from None

    return Settings(
        provider=provider,
        api_model=read("API_MODEL", PROVIDERS[provider].default_model),
        api_key=read(PROVIDERS[provider].key_name),
        reasoning_effort=read("API_REASONING_EFFORT", "low").lower(),
        threshold=threshold_value,
        local_backend=read("LOCAL_BACKEND", "ollama").lower(),
        local_model=read("LOCAL_MODEL"),
    )
