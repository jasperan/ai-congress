100 questions, 95% bootstrap intervals. Gain is paired against the best single model (gemma3:4b).

| Protocol | Accuracy | 95% interval | Gain | Model calls | Output tokens |
|---|--:|:-:|--:|--:|--:|
| Council, accuracy-weighted | 82.0% | 74% to 89% | +4.0 [+1.0, +8.0] | 5 | 517 |
| gemma3:4b × 5 samples | 80.0% | 72% to 88% | +2.0 [-3.0, +7.0] | 5 | 546 |
| Council, debate when split | 80.0% | 71% to 87% | +2.0 [-5.0, +9.0] | 8.65 | 910 |
| gemma3:4b | 78.0% | 69% to 85% |  | 1 | 105 |
| Council vote (5 models) | 77.0% | 69% to 85% | -1.0 [-8.0, +6.0] | 5 | 517 |
| phi4-mini:3.8b | 72.0% | 63% to 80% |  | 1 | 97 |
| qwen2.5:3b | 65.0% | 55% to 74% |  | 1 | 120 |
| granite3.3:2b | 54.0% | 44% to 64% |  | 1 | 118 |
| llama3.2:3b | 53.0% | 43% to 62% |  | 1 | 78 |

| Votes for the winner | Questions | Winner was right |
|---|--:|--:|
| 5 of 5 | 27 | 96% |
| 4 of 5 | 21 | 100% |
| 3 of 5 | 25 | 76% |
| 2 of 5 | 14 | 79% |
| 1 of 5 | 13 | 0% |
