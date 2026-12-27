100 questions, 95% bootstrap intervals. Gain is paired against the best single model (gemma3:4b).

| Protocol | Accuracy | 95% interval | Gain | Model calls | Output tokens |
|---|--:|:-:|--:|--:|--:|
| Council, accuracy-weighted | 84.0% | 76% to 91% | +6.0 [+1.0, +12.0] | 5 | 688 |
| Council, debate when split | 83.0% | 75% to 90% | +5.0 [-3.0, +14.0] | 8.3 | 1208 |
| Council vote (5 models) | 82.0% | 74% to 89% | +4.0 [-5.0, +13.0] | 5 | 688 |
| gemma3:4b × 5 samples | 79.0% | 71% to 87% | +1.0 [-4.0, +6.0] | 5 | 645 |
| gemma3:4b | 78.0% | 70% to 86% |  | 1 | 128 |
| qwen2.5:3b | 76.0% | 67% to 84% |  | 1 | 145 |
| phi4-mini:3.8b | 69.0% | 60% to 78% |  | 1 | 151 |
| granite3.3:2b | 63.0% | 53% to 72% |  | 1 | 157 |
| llama3.2:3b | 62.0% | 52% to 71% |  | 1 | 108 |

| Votes for the winner | Questions | Winner was right |
|---|--:|--:|
| 5 of 5 | 34 | 100% |
| 4 of 5 | 27 | 89% |
| 3 of 5 | 16 | 81% |
| 2 of 5 | 16 | 69% |
| 1 of 5 | 7 | 0% |
