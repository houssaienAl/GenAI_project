"""Backend for Hugging Face transformers: the fallback if Ollama does not work.

It gives access to all the probabilities, end token included, but uses more
memory because the model is not quantized.
"""

from local_model.sampler import MAX_NEW_TOKENS, TEMPERATURE, Generation

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # free to download without an account


class HuggingFaceBackend:
    def __init__(self, model: str = DEFAULT_MODEL):
        self.model_name = model
        self._model = None  # loaded at the first use
        self._tokenizer = None

    def generate(self, prompt: str, seed: int) -> Generation:
        import torch

        self._load()
        prompt_ids = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )["input_ids"].to(self._model.device)
        prompt_length = prompt_ids.shape[1]

        torch.manual_seed(seed)
        with torch.no_grad():
            output = self._model.generate(
                prompt_ids,
                attention_mask=torch.ones_like(prompt_ids),
                do_sample=True,
                temperature=TEMPERATURE,
                # The model's own defaults cut unlikely tokens: switch that off.
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=self._tokenizer.eos_token_id,
            )[0]

            # An answer cut at MAX_NEW_TOKENS has no end token: add it, to know how
            # likely the model was to stop there.
            end_tokens = self._model.generation_config.eos_token_id
            end_tokens = end_tokens if isinstance(end_tokens, list) else [end_tokens]
            if int(output[-1]) not in end_tokens:
                end = torch.tensor([self._tokenizer.eos_token_id], device=output.device)
                output = torch.cat([output, end])

            # Read the whole sequence once more. The scores at position i are for the
            # token at position i + 1, hence the shift by one.
            logits = self._model(output.unsqueeze(0)).logits[0, prompt_length - 1 : -1]
        answer_ids = output[prompt_length:]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        chosen = logprobs[range(len(answer_ids)), answer_ids].tolist()
        return Generation(
            text=self._tokenizer.decode(answer_ids[:-1], skip_special_tokens=True),
            token_logprobs=chosen[:-1],
            end_logprob=chosen[-1],
        )

    def describe(self) -> dict:
        self._load()
        return {
            "backend": "huggingface",
            "model": self.model_name,
            "parameters": f"{self._model.num_parameters() / 1e9:.1f}B",
            "quantization": str(self._model.dtype).removeprefix("torch."),
            "size_gb": round(self._model.get_memory_footprint() / 1e9, 2),
            "temperature": TEMPERATURE,
            "max_new_tokens": MAX_NEW_TOKENS,
        }

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # imported here so that Ollama users do not wait for PyTorch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"  # the GPU of a Mac
        else:
            device = "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype="auto")
        self._model.to(device).eval()
