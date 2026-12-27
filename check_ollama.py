"""Does this Ollama give everything p(s | x) needs? Run it once on each computer.

    python check_ollama.py                   # llama3.2:3b
    python check_ollama.py qwen2.5:1.5b      # another model

Install requirements.txt first. It checks:
  1. each token of the text has a log-probability;
  2. whether the end-of-sequence token has one too (not the case in Ollama 0.40);
  3. our second request finds it (see local_model/ollama.py).
"""

import math
import sys

from local_model.ollama import DEFAULT_MODEL, OllamaBackend
from local_model.sampler import MAX_NEW_TOKENS, build_prompt


def main() -> int:
    backend = OllamaBackend(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL)
    try:
        about = backend.describe()
        print(f"Ollama {backend.call('/api/version')['version']}")
        print(
            f"Model {about['model']}: {about['parameters']} parameters, "
            f"{about['quantization']}, {about['size_gb']} GB\n"
        )
        text = backend._format_prompt(build_prompt("What is the capital of France?"))
        reply = backend.request_tokens(text, seed=0, max_tokens=MAX_NEW_TOKENS)
        answer, tokens = reply["response"], reply.get("logprobs") or []
        print(f"Answer: {answer!r}")
        for token in tokens:
            print(f"  {token['token']!r:<15} p = {math.exp(token['logprob']):.4f}")

        texts = "".join(token["token"] for token in tokens)
        if not tokens or texts != answer:
            print("\nPROBLEM: some tokens have no log-probability. Update Ollama, or use")
            print("the Hugging Face backend: python ask.py \"...\" --backend huggingface")
            return 1
        print("1. Every token of the text has a log-probability: OK")

        if reply["done_reason"] != "stop":
            print("2. The answer was cut before its end: cannot tell. Try another model.")
            return 1
        # eval_count counts the end token, the list of log-probabilities may not.
        missing = reply["eval_count"] - len(tokens)
        print(f"2. Tokens generated: {reply['eval_count']}, with a log-probability: {len(tokens)}")
        if missing == 0:
            print("   The end token is included. Tell the team: local_model/ollama.py")
            print("   would then count it twice and must be simplified.")
            return 1
        print("   The end token is missing, as expected. We ask for it separately.")

        end = math.exp(backend.end_logprob(text + answer))
        after_half_a_sentence = math.exp(backend.end_logprob(text + "The capital of"))
        print(f"3. p(end) after the answer: {end:.4f}")
        print(f"   p(end) after 'The capital of': {after_half_a_sentence:.4f}")
        if end < 0.01 or after_half_a_sentence > 0.01:
            print("PROBLEM: the first should be clearly above 0, the second close to 0.")
            print("Use the Hugging Face backend: python ask.py \"...\" --backend huggingface")
            return 1
    except RuntimeError as error:
        print(f"PROBLEM: {error}")
        return 1
    print("\nOK: this Ollama can be used for the project.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
