# What is left to do

Start here if you are continuing this project. The code is written. What remains needs a
real computer, an API key and the team's names. Tick a box (`[x]`) when a step is done,
then commit, so that everyone sees where we are.

[README.md](README.md) explains the project and the code. This file is only the list.

## Where the project stands

| Part | State |
|---|---|
| EVSE and SE scores | Done. The check on the paper's example passes (1.83 and 2.20). |
| Local model with Ollama | Done, tested only on Linux. **Never run on a Mac or on Windows.** |
| API and web interface | Written, tested only with a stand-in API. **Never run with a real key.** |
| Evaluation of the local model, 50 questions | Done: 31 of 50 right, AUROC 0.89 for EVSE and 0.82 for SE, threshold 1.95. |
| Evaluation of the API: accuracy and cost | **Not measured.** Step 3 does it. |
| Report, `report/report.docx` | Drafted. The yellow `[API ...]` and `[TEAM ...]` parts are missing. |
| Demo plan, [DEMO.md](DEMO.md) | Written. Names and rehearsal are missing. |

## The steps, in order

Run every command from the folder of the project, the one that contains this file.
If a command prints `PROBLEM`, the text after it says what to do.

### [ ] 1. Install, and check the local model

You need Python 3.10 or later. On a Mac, you also need macOS 14 or later and an Apple chip
(M1 or later). Install [Ollama](https://ollama.com/download) and open it. Then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python sanity_check.py
ollama pull llama3.2:3b
python check_ollama.py
```

On Windows, the first two lines are `python -m venv .venv` and `.venv\Scripts\activate`.

**Done when** the last command ends with `OK: this Ollama can be used for the project.`

In each new terminal, activate `.venv` again (the second line) before the other steps.

### [ ] 2. Add an API key

The key is not in this repository, on purpose. Each person makes their own `.env` file:

```bash
cp .env.example .env
```

(Windows: `copy .env.example .env`.) Open `.env` in a text editor, set `API_PROVIDER` to
`openai`, `mistral` or `openrouter`, and paste the key on the line of that provider.
README.md, "Add your API key", has the links to create one.

Never commit `.env` and never send a key in a message. If a key is ever published, delete
it on the provider's site: removing the file from GitHub is not enough.

**Done when** the last line of this command, `From:`, names the API model:

```bash
python ask.py "Who founded the Body Shop, in the UK, in 1976?"
```

The first question also downloads a model of about 0.7 GB. If it says `Confident`, the
question stayed local: add `--threshold 0` to the command to force the API.

### [ ] 3. Measure the API part (about 0.05 dollar, our estimate)

Close `report/report.docx` in Word first. This step needs the key, but not Ollama.

```bash
python evaluate.py --api
```

It sends the 50 questions once, writes the tables in `results/`, and fills the yellow
`[API ...]` parts of the report. If it stops in the middle, run it again: the questions
already answered are not paid twice.

**Done when** `results/results.md` no longer says "not measured". Commit the changes in
`results/` and `report/`, including the new `results/api_answers.json`: it holds the
answers, not the key.

### [ ] 4. Complete the report and the names

- [ ] `report/report.docx`: the `[TEAM ...]` parts, which are the names, the TD group, two
      sentences on Table 2 and Figure 2, and any other AI tool used.
- [ ] `README.md`: names, TD group and who did what, at the top. Add any other AI tool to
      the table at the end: the course penalises AI use that is not declared.
- [ ] `DEMO.md`: a name for each of the four roles.
- [ ] Read the whole report again. It must stay between 2 and 3 pages, with no yellow left.

Only one person at a time should edit the report: Git cannot merge two versions of a Word
file.

### [ ] 5. Rehearse the demo

```bash
streamlit run app.py
```

Follow [DEMO.md](DEMO.md) on the computer that will be used that day. It has the questions
to ask, who says what, and the questions the teacher may ask.

**Done when** question 1 stays local, question 2 goes to the API, and each member can
explain EVSE and their part of the code.

### [ ] 6. Submit on DVL

One submission for the team, in the Final Project Submission folder, before the end of the
last TD session: the code, `README.md` and the report. **Leave out `.env`**, which contains
the key, and also `.venv` and `cache/`.
