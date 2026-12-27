"""The local lite LLM: samples short answers with their probabilities p(s | x)."""

from local_model.huggingface import HuggingFaceBackend
from local_model.ollama import OllamaBackend
from local_model.sampler import Generation, LocalModel, build_prompt

__all__ = ["Generation", "HuggingFaceBackend", "LocalModel", "OllamaBackend", "build_prompt"]
