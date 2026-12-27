# Hybrid assistant

ESILV, MESIIN594526 Gen AI, final project. TD group: _to fill in_.

| Group member | Main part (proposal, to adapt) |
|---|---|
| _El houssaien Alouani_ | Local model (`local_model/`) |
| _Mohamed Yassine Ben Tiba_ | Uncertainty score (`uncertainty/`) |
| _Anis Amairi_ | API and interface (`api_model/`, `assistant.py`, `app.py`) |
| _Wassim Ben Zina_ | Evaluation and report (`evaluation/`, `report/`) |

An assistant that knows when it does not know. A small local model answers and measures
its own uncertainty. If it is uncertain, a stronger model answers through an API.

1. `uncertainty/`: the **EVSE** and **Semantic Entropy (SE)** scores.
2. `local_model/`: a small LLM that runs on your computer, samples short answers and
   gives the probability of each one.
3. `api_model/`: the stronger model, called through OpenAI, Mistral or OpenRouter.
4. `assistant.py`: the decision between the two. `app.py` is the web interface and
   `ask.py` does the same in the terminal.

5. `evaluate.py` and `evaluation/`: the evaluation on 50 TriviaQA questions.

**Continuing the project? [TODO.md](TODO.md) lists what is left, in order.**

The report is `report/report.docx` and the plan of the live demo is [DEMO.md](DEMO.md).

## Install and check

On a MacBook, open Terminal in this folder. You need Python 3.10 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python sanity_check.py    # no model needed
python -m pytest
```

| Running example of the paper | Unobserved | EVSE | SE |
|---|---|---|---|
| Scenario 1 | 0.2 | 1.83 | 1.55 |
| Scenario 2 | 0.6 | 2.20 | 1.55 |

## Set up the local model on a MacBook Air

You need macOS 14 or later and an Apple chip (M1 or later): the current PyTorch,
used for the NLI model, no longer supports Intel Macs. To see your chip and memory:
Apple menu, About This Mac.

1. Install Ollama from <https://ollama.com/download> and open it.
2. Download the model (2 GB): `ollama pull llama3.2:3b`
3. Check that it gives what we need: `python check_ollama.py`
4. Ask a question: `python ask.py "What is the capital of France?"`

The first question also downloads the NLI model (about 0.7 GB).

| Model | Parameters | Download | Memory of the Mac (our estimate) |
|---|---|---|---|
| `llama3.2:3b` (default) | 3.2 billion, quantized to 4 bits (Q4_K_M) | 2.0 GB | 8 GB, with other apps closed |
| `qwen2.5:1.5b` | 1.5 billion, quantized to 4 bits (Q4_K_M) | about 1 GB | 8 GB, if the first one is too slow |

For another model: `python check_ollama.py qwen2.5:1.5b`, then
`python ask.py "..." --model qwen2.5:1.5b`. `ask.py` prints the exact name and size
of the model, to copy into the report.

If Ollama does not work: `python ask.py "..." --backend huggingface`. This uses
`Qwen/Qwen2.5-1.5B-Instruct`, not quantized: 3 GB to download and in memory.

## Add your API key

1. In this folder: `cp .env.example .env`
2. Create a key on the site of one provider: [OpenAI](https://platform.openai.com/api-keys),
   [Mistral](https://console.mistral.ai/api-keys) or [OpenRouter](https://openrouter.ai/keys).
   If the site offers a spending limit, set one.
3. Open `.env` with a text editor (`open -e .env` on a Mac). Set `API_PROVIDER` to
   `openai`, `mistral` or `openrouter`, and write the key on the line of that provider.

`.env` is excluded by `.gitignore`. Never write a key in another file or in a message.
Without a key, the assistant still works, but it only warns you when it is uncertain.

| `API_PROVIDER` | Default model | Dollars per million tokens, in / out |
|---|---|---|
| `openai` | `gpt-6.1-terra` | 1.00 / 5.00 |
| `mistral` | `mistral-large-4-0` | 0.70 / 2.10 |
| `openrouter` | `openai/gpt-6.1-terra` | 1.00 / 5.00 |

Prices read on 25 December 2026 on the pages listed in `api_model/providers.py`.
We estimate about 0.001 dollar per escalated question, and `MAX_TOKENS` limits one call
to about 0.01 dollar. So the 50 questions of the evaluation should cost about 0.05 dollar, and 0.50 at most.
For a cheaper model, set `API_MODEL=gpt-6-luna` (0.10 / 0.50) with OpenAI.

## Run the demo

```bash
streamlit run app.py
```

The page opens at <http://localhost:8501>. It shows the final answer and the model that
gave it, EVSE and SE, and the sampled answers with their probabilities. The threshold
and M can be changed under the question; they apply when you click Ask.

In the terminal: `python ask.py "Who won the 1987 Tour de Romandie?"`

## Run the evaluation

| Command | What it does | Needs |
|---|---|---|
| `python evaluate.py` | Computes all the scores again from the saved answers | nothing, a few seconds |
| `python evaluate.py --api` | Sends the 50 questions to the API once, then measures accuracy and cost and fills `report/report.docx` | the API key |
| `python evaluate.py --run-local --folder results-mac` | Samples 1,000 new answers with Ollama on this computer, in another folder | Ollama, about 25 minutes on our Linux machine |

`--api` can be run again if it stops in the middle: questions already answered are not
paid twice. It only replaces the yellow `[API ...]` markers of the report, so your own
changes stay. Close the report in Word first.

Results with `llama3.2:3b`, M = 5 (all the tables: [results/results.md](results/results.md)):

| | EVSE | SE |
|---|---|---|
| AUROC on the 50 evaluation questions | 0.89 (0.79 to 0.97) | 0.82 (0.69 to 0.92) |
| AUROC on the 100 calibration questions | 0.86 (0.78 to 0.92) | 0.78 (0.68 to 0.87) |

- **Questions:** 50 for the evaluation and 100 others for the threshold, drawn at random
  with a fixed seed (`evaluation/select_questions.py`) and saved in `data/triviaqa.json`.
- **Judge:** right if a reference answer appears in the answer, as whole words, without
  counting capitals, accents and punctuation.
- **AUROC:** "wrong answer" is what the score must detect. The 95% intervals come from
  drawing the questions again 2,000 times (bootstrap).
- **Threshold, 1.95 bits:** the value that maximises the share of wrong answers escalated
  minus the share of right answers escalated, on the 100 calibration questions. On the 50
  others it saves half of the API calls, and 22 of the 25 answers kept are right.
- **Origin:** these answers were sampled with Ollama 0.40.26 on Linux without a graphics
  card. New answers sampled on a Mac can differ a little.

## Use the score alone

```python
from uncertainty import SampledAnswer, score_answers
from uncertainty.nli import NliModel

question = "Who was the British monarch during World War II?"
answers = [SampledAnswer("George VI", 0.6), SampledAnswer("Edward VIII", 0.1)]
nli = NliModel(cache_path="cache/nli.json")
result = score_answers(answers, nli.for_question(question))
print(result.evse, result.se, result.unobserved_mass, result.clusters)
nli.save_cache()
```

From Python, the local model gives the answers ready to score:

```python
from local_model import LocalModel, OllamaBackend

answers = LocalModel(OllamaBackend()).answers(question, m=5)
```

If you have token log-probabilities, use `SampledAnswer.from_token_logprobs(text, logprobs)`.
They must include the end-of-sequence token.

For the study of M, `evaluate.py` saves 10 answers per question and scores the first 3,
5 and 10. Nothing has to be generated again.

## How the local model works

- **Prompt:** the brief's "Answer the following question as briefly as possible.",
  then the question.
- **Sampling:** M = 5 answers by default, drawn one by one at temperature 1 and
  without cutting unlikely tokens. The model then draws its answers with the same
  p(s | x) that we report.
- **Probability:** p(s | x) is the product of the token probabilities, end token
  included. "Paris" and "Paris." are different texts, and the end token is what
  separates them: with `llama3.2:3b`, "Paris" then stop has 0.31 and "Paris" then "."
  then stop has 0.69. Without the end token, both would be close to 1.
- **Cache:** every answer is saved in `cache/answers.json`. Answer number i always
  uses seed i, so the 5 answers of M = 5 are the first 5 of M = 10.
- **Changing tool:** `sampler.py` accepts any object with `generate` and `describe`.
  `ollama.py` and `huggingface.py` are the two we have.

**The end token in Ollama.** Ollama's documentation does not say whether the end
token is returned. We read the source code of version 0.40.26 and ran it: it is left
out. So `ollama.py` sends a second request, with the prompt followed by the answer,
and reads the probability of the end token among the 20 most likely next tokens.
It asks for JSON output only to force the model to write something there: if the
model stopped, Ollama would return no list at all.

**What was tested.** In the cloud, on Linux without a graphics card, with Ollama
0.40.26 built from its source code and the models downloaded from Hugging Face:

| Test | Result |
|---|---|
| Same 24 answers scored by Ollama and by Hugging Face (Llama 3.2 1B, not quantized) | p(s \| x) differs by less than 0.001 |
| 300 answers to "What is the capital of France?" (`llama3.2:3b`) | "Paris." drawn 68% of the time, computed p = 0.69 |
| `check_ollama.py` and `ask.py` with `llama3.2:3b` | work |
| `check_ollama.py` with `qwen2.5:1.5b` | works |
| `ask.py --backend huggingface` with Qwen 2.5 1.5B | works; token probabilities vary by up to about 10% because of the model's 16-bit rounding |

Still to do on the Mac: `python check_ollama.py`, because the Mac app and the models
from Ollama's own library were not tested.

## How the score works

Example, scenario 1: "george vi" 0.4, "george VI" 0.1, "queen elizabeth ii" 0.1,
"queen elizabeth" 0.1, "edward viii" 0.1.

| Step of the brief | File | On the example |
|---|---|---|
| 2. Clustering | `clustering.py`, `nli.py` | The two "george vi" entail each other, so they form one cluster. "queen elizabeth ii" entails "queen elizabeth" but not the reverse, so the second is vaguer. |
| 3. Frame | `evidence.py`, `build_frame` | 5 possible meanings: George VI, Elizabeth II, "queen elizabeth but not ii", Edward VIII, any other answer. "queen elizabeth" is the set of the 2nd and 3rd. |
| 4. Masses | `evidence.py`, `assign_masses` | 0.5, 0.1, 0.1, 0.1 for the clusters. The remaining 0.2 goes to the whole frame. |
| 5. Score | `evidence.py`, `pignistic_probability` | Each mass is shared equally inside its set. George VI gets 0.5 + 0.2/5 = 0.54. The entropy of the 5 values is 1.83 bits. |

SE divides the cluster probabilities by their sum (0.8), which hides the missing
0.2. That is why SE is the same in both scenarios and EVSE is not.

`scoring.py` runs these steps in order.

## How the escalation works

- **Decision** (`assistant.py`): if EVSE is above the threshold, the question goes to
  the API and its answer is returned. Otherwise the local answer is returned: the most
  probable wording of the most probable cluster.
- **Threshold: 1.95 bits,** chosen by the evaluation for `llama3.2:3b` and M = 5. To try
  another one, write it in `EVSE_THRESHOLD` in `.env` or move the slider. As a guide, five
  answers with five unrelated meanings give at most log2(6) = 2.58 bits. With M = 3 the
  maximum is 2 bits, so 1.95 is too high there.
- **One client for three APIs** (`api_model/`): they accept the same request format.
  `providers.py` holds what differs: address, key name, model and price.
- **Same prompt** as the local model, so that the two answers can be compared.
- **Reasoning effort "low":** the API model thinks briefly before it answers. The
  tokens used to think are paid as output tokens, so a higher effort costs more.
- **Cache:** each API answer is saved in `cache/api_answers.json` with its tokens, cost
  and duration. The same question is not paid twice. The evaluation
  does the same in `results/api_answers.json`, to compare thresholds without new calls.
- **If the API fails** (no key, no credit, no connection), the local answer is shown
  with a warning. The evaluation stops instead, so that such an answer is never counted
  as an answer of the API.
- **Private page:** `.streamlit/config.toml` makes the page visible only on this
  computer. Otherwise anyone on the same Wi-Fi could use it and spend our credit.

**What was tested.** No real API call was made, because we had no key when writing this
step. A small server on the computer replaced the three APIs in the tests, and the
interface was checked in Chrome with `Qwen/Qwen2.5-1.5B-Instruct` as the local model.
Still to do: one uncertain question with a real key, and the interface with Ollama on
the Mac.

## Choices to be able to explain

- **A repeated answer counts once.** p(s | x) is already the probability of that
  text, so adding it for each repetition would count it several times.
- **SE uses the same clusters and probabilities as EVSE**, so the only differences
  are the unobserved mass and the vaguer clusters. The original SE code uses
  length-normalised probabilities, so its values can differ.
- **The question is put before each answer** for the NLI model, as the authors do.
- **NLI model:** `cross-encoder/nli-deberta-v3-base`. The brief's example,
  `microsoft/deberta-large-mnli`, is stored in an old format that recent PyTorch
  refuses to load safely. On 7 small test questions the two agreed on 6; they
  differed on whether "George VI" is vaguer than "King George VI" or the same.
- **Known limit:** the NLI model separates "Shakespeare" from "William
  Shakespeare" (the first is seen as vaguer), which raises both scores a little.

- **Ollama and `llama3.2:3b`:** the brief recommends Ollama, and a quantized 3B model
  leaves room for the NLI model on a small Mac.

## Credits

- Method: L. Kunitomo-Jacquin, E. Marrese-Taylor, K. Fukuda, M. Hamasaki,
  _Evidential Semantic Entropy for LLM Uncertainty Quantification_, EACL 2026,
  pp. 7107-7122.
- Authors' code: <https://github.com/lucieK-J/EvidentialSemanticEntropy>. We rewrote
  steps 2 to 5 following its algorithm. The repository has no licence file. It
  builds on [kernel-language-entropy](https://github.com/AlexanderVNikitin/kernel-language-entropy)
  and [semantic_uncertainty](https://github.com/jlko/semantic_uncertainty), both
  under the Clear BSD License.
- Check against the authors' code: same EVSE and SE on 20,000 random cases.

## Generative AI Usage Statement

Keep this up to date at each step. The course requires it.

| Step | Tool | Purpose |
|---|---|---|
| 1. Uncertainty score | Claude Opus 5.6 and Claude Sonnet (Claude Code, Anthropic) | Understanding the paper and the authors' code, writing the code, the tests and this README (Opus); code review (Sonnet) |
| 2. Local model | Claude Opus 5.6 and Claude Sonnet (Claude Code, Anthropic) | Reading Ollama's documentation and source code, writing the code, the tests and this README, testing with real models (Opus); code review (Sonnet) |
| 3. API and interface | Claude Opus 5.6 and Claude Sonnet (Claude Code, Anthropic) | Looking up API models and prices, writing the code, the tests and this README, testing with a stand-in API (Opus); code review (Sonnet) |
| 4. Evaluation | Claude Opus 5.6 and Claude Sonnet (Claude Code, Anthropic) | Writing the evaluation code and its tests, running the local model on the questions, computing the results (Opus); code review (Sonnet) |
| 5. Report and demo | Claude Opus 5.6 (Claude Code, Anthropic) | Drafting the report, the demo plan, this README and TODO.md |

_Team: add any other AI tool you used, and what for._
