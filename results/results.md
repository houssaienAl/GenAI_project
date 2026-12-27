# Results of the evaluation

Written by `evaluate.py`: do not edit by hand.

Local model: llama3.2:3b, 3.2B parameters, Q4_K_M. It answers 31 of the 50 questions correctly (M = 5).

## AUROC, with its 95% interval

| Questions | Correct | EVSE | SE | EVSE - SE (95%) |
| --- | --- | --- | --- | --- |
| 50 evaluation, M = 3 | 30/50 | 0.88 (0.78 to 0.96) | 0.74 (0.59 to 0.86) | +0.02 to +0.29 |
| 50 evaluation, M = 5 | 31/50 | 0.89 (0.79 to 0.97) | 0.82 (0.69 to 0.92) | -0.03 to +0.20 |
| 50 evaluation, M = 10 | 30/50 | 0.89 (0.79 to 0.96) | 0.86 (0.74 to 0.95) | -0.07 to +0.13 |
| 100 calibration, M = 5 | 55/100 | 0.86 (0.78 to 0.92) | 0.78 (0.68 to 0.87) | +0.00 to +0.15 |

## Influence of M

| M | AUROC EVSE, answers of M = 5 | AUROC SE, answers of M = 5 | Mean EVSE | Mean unobserved mass | API calls at the threshold |
| --- | --- | --- | --- | --- | --- |
| 3 | 0.86 | 0.75 | 1.31 | 0.60 | 13 |
| 5 | 0.89 | 0.82 | 1.51 | 0.52 | 25 |
| 10 | 0.87 | 0.84 | 1.82 | 0.46 | 26 |

## Threshold: 1.95 bits

Chosen on the 100 calibration questions, then applied to the 50 evaluation questions.

| Threshold | API calls | Calls saved | Wrong answers escalated | Right answers escalated | Right among answers kept | Final accuracy | API cost ($) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 50 | 0% | 19/19 | 31/31 | 0/0 | not measured | not measured |
| 0.50 | 38 | 24% | 19/19 | 19/31 | 12/12 | not measured | not measured |
| 1.00 | 32 | 36% | 18/19 | 14/31 | 17/18 | not measured | not measured |
| 1.50 | 28 | 44% | 17/19 | 11/31 | 20/22 | not measured | not measured |
| 1.95 (chosen) | 25 | 50% | 16/19 | 9/31 | 22/25 | not measured | not measured |
| 2.00 | 22 | 56% | 15/19 | 7/31 | 24/28 | not measured | not measured |
| 2.50 | 8 | 84% | 7/19 | 1/31 | 30/42 | not measured | not measured |

Final accuracy and cost are not measured yet: run `python evaluate.py --api`.
