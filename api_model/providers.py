"""What differs between the three APIs. They all use the same request format.

Prices and model names were read on 25 December 2026 on:
  https://developers.openai.com/api/docs/pricing
  https://docs.mistral.ai/inference/pricing
  https://openrouter.ai/openai/gpt-6.1-terra
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    name: str  # for display
    url: str
    key_name: str  # the name of the key in .env
    default_model: str
    max_tokens_name: str  # OpenAI renamed this parameter, Mistral did not


PROVIDERS = {
    "openai": Provider(
        name="OpenAI",
        url="https://api.openai.com/v1/chat/completions",
        key_name="OPENAI_API_KEY",
        default_model="gpt-6.1-terra",
        max_tokens_name="max_completion_tokens",
    ),
    "mistral": Provider(
        name="Mistral",
        url="https://api.mistral.ai/v1/chat/completions",
        key_name="MISTRAL_API_KEY",
        default_model="mistral-large-4-0",
        max_tokens_name="max_tokens",
    ),
    "openrouter": Provider(
        name="OpenRouter",
        url="https://openrouter.ai/api/v1/chat/completions",
        key_name="OPENROUTER_API_KEY",
        default_model="openai/gpt-6.1-terra",
        max_tokens_name="max_completion_tokens",
    ),
}

# Dollars per million tokens: (input, output). Add a line to use another model.
# Not needed for OpenRouter, which returns the cost of each call.
PRICES = {
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-luna": (0.10, 0.50),
    "mistral-large-4-0": (0.70, 2.10),
}


def cost_in_dollars(model: str, usage: dict) -> float | None:
    """Cost of one call, or None if the price of the model is not known."""
    if usage.get("cost") is not None:  # OpenRouter
        return usage["cost"]
    if model not in PRICES:
        return None
    input_price, output_price = PRICES[model]
    # completion_tokens includes the tokens the model used to think.
    return (
        usage["prompt_tokens"] * input_price + usage["completion_tokens"] * output_price
    ) / 1_000_000
