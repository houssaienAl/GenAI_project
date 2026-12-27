"""Ask one question in the terminal (the same assistant as app.py).

    python ask.py "What is the capital of France?"
    python ask.py "What is the capital of France?" --m 10
    python ask.py "What is the capital of France?" --threshold 0.5
    python ask.py "What is the capital of France?" --backend huggingface
"""

import argparse
import sys

from assistant import BACKENDS, build_api_model, build_assistant
from settings import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--m", type=int, default=5, help="number of answers (default 5)")
    parser.add_argument("--threshold", type=float, help="EVSE threshold (default: from .env)")
    parser.add_argument("--backend", choices=BACKENDS, help="default: from .env, or ollama")
    parser.add_argument("--model", help="local model (default: the one of the backend)")
    args = parser.parse_args()

    try:
        settings = load_settings()
        backend = args.backend or settings.local_backend
        # LOCAL_MODEL belongs to LOCAL_BACKEND: ignore it if --backend changes that.
        saved_model = settings.local_model if backend == settings.local_backend else ""
        assistant = build_assistant(backend, args.model or saved_model)
        about = assistant.local_model.describe()
        print(
            f"Local model: {about['model']} ({about['parameters']} parameters, "
            f"{about['quantization']}, {about['size_gb']} GB)\n"
        )
        threshold = settings.threshold if args.threshold is None else args.threshold
        result = assistant.ask(args.question, build_api_model(settings), threshold, m=args.m)
    except (RuntimeError, ValueError) as error:
        print(f"PROBLEM: {error}")
        return 1

    for number, sample in enumerate(result.samples, start=1):
        print(f"{number:>2}. p = {sample.probability:.4f}  {sample.text}")
    scores = result.uncertainty
    print(f"\nEVSE = {scores.evse:.2f} bits   SE = {scores.se:.2f} bits")
    print(f"Probability of the answers not seen: {scores.unobserved_mass:.2f}")
    if result.is_uncertain:
        print(f"Uncertain: EVSE is above the threshold ({result.threshold:.2f}).")
    else:
        print(f"Confident: EVSE is not above the threshold ({result.threshold:.2f}).")
    if result.api_error:
        print(f"PROBLEM: no answer from the API. {result.api_error}")

    print(f"\nAnswer: {result.final_answer}\nFrom: {result.answered_by}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
