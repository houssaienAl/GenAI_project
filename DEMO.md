# Plan for the live demo

About 8 minutes, then questions. The four roles are a proposal: write your names, and
change them if you like. Everyone must be able to explain EVSE.

## The day before

1. On the computer of the demo, run `python check_ollama.py`, then ask the three
   questions below in the interface. The answers are then saved: the demo is fast, and
   nothing is paid again.
2. Check that question 1 stays local and that question 2 goes to the API. The scores can
   differ a little from ours, which come from a Linux machine. If one of them changes
   side, use a spare question.
3. Take a screenshot of each result, in case the network fails.

On the day, close the other apps, open Ollama, run `streamlit run app.py` and ask
question 1 once before it is your turn: this loads the models.

## Who says what

| Time | Who | Shows | Explains |
|---|---|---|---|
| 0:00 to 1:30 | Student 1: _name_ | Title of the interface | A model always answers, even when it does not know. Small model first, big model only if needed. Local model: `llama3.2:3b`, and why the end token matters. |
| 1:30 to 3:30 | Student 2: _name_ | Question 1, then the sampled answers | The five steps of EVSE, on this example. Few meanings, almost no unobserved probability: low EVSE. |
| 3:30 to 5:30 | Student 3: _name_ | Question 2, escalated | EVSE is high, SE is lower: SE ignores what was not observed. The threshold, the API, the cost of the call. The key is in `.env`, never in the code. |
| 5:30 to 8:00 | Student 4: _name_ | Report, figures 1 and 2 | 50 questions, AUROC, how the threshold was chosen, the two extensions, and the limits, with question 3. |

## The questions

EVSE and SE were measured in our evaluation, with M = 5 and a threshold of 1.95 bits.

| | Question | Local answer | EVSE | SE | Goes to |
|---|---|---|---|---|---|
| 1 | Which city was known as Edo before assuming its current name in 1868? | Tokyo (right) | 0.03 | 0.00 | local |
| 2 | Who founded the Body Shop, in the UK, in 1976? | Lorraine Schwartz (wrong: Anita Roddick) | 2.58 | 0.56 | API |
| 3 | From which country do French fries originate? France, Belgium or Switzerland? | Belgium | 0.53 | 0.01 | local |
| Spare, local | Which caped crusader operated in Gotham City? | Batman (right) | 0.02 | 0.00 | local |
| Spare, API | Kelly Jones, Richard Jones and Richard Cable founded which group | Manic Street Preachers (wrong: Stereophonics) | 2.30 | 0.91 | API |

Question 3 shows a limit: the local model is confident, but TriviaQA expects Switzerland.
The reference itself is debatable, so it also shows the limit of the judge.

## Questions the teacher may ask

- **Why is EVSE high when SE is low?** SE divides the probabilities of the answers seen by
  their sum, so it forgets what is missing. EVSE gives the missing part to "any answer".
- **What is the pignistic probability?** The mass of a set of meanings is shared equally
  between them. The unobserved mass is shared between all the meanings.
- **What is an AUROC of 0.89?** Take one wrong and one right answer at random: in 89% of
  cases, the wrong one has the higher EVSE.
- **Is EVSE proved better than SE here?** It is higher in all our tests, but with 50
  questions and M = 5 the difference could still be chance. See table 1 of the report.
- **Why 1.95?** It separates right from wrong best on 100 other questions. Choosing it on
  the 50 evaluation questions would make our result look better than it is.
- **When does EVSE fail?** When the model is confident and wrong: 3 of the 19 wrong
  answers stayed below the threshold.
- **Why are some sampled answers nonsense?** At temperature 1, a model that does not know
  spreads its probability over many tokens, and we do not cut the unlikely ones.
- **What did you use AI for?** See the statement in the README. Say it openly.
