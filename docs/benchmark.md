# Benchmark

`ai-congress bench` asks whether a council beats its best member, and whether it still does when that member gets the same number of calls.

## Run it on your models

```bash
ai-congress bench -m llama3.2:3b -m qwen2.5:3b -m gemma3:4b -n 100 -o benchmarks/runs/mine
ai-congress bench --score-only -n 100 -o benchmarks/runs/mine    # score again without calling a model
```

Run it from a checkout, which holds the questions, or pass your own with `--questions`. Stop it whenever you like: the same command resumes. Add `--save-weights` to use the measured accuracies as [voting weights](configuration.md).

## What is compared

Each model's answers are recorded once and replayed through every protocol, so all protocols see identical answers.

| Protocol | What happens |
|---|---|
| Single model | One model, one call |
| Council vote | Every model answers once, and each has one vote |
| Accuracy-weighted | The same votes, weighted by each model's accuracy on the *other* questions |
| Best model × 5 | The best single model answers five times and its own answers are put to a vote |
| Debate when split | If the first vote is not unanimous, members read each other's answers and vote again |

The debate here is one round of cross-examination. `ask --debate` runs a longer protocol, which this benchmark does not measure. Answers are compared by rule only, because every question has a letter or a number as its answer.

## Results, 27 December 2026

100 questions: 50 from GSM8K (school maths) and 50 from ARC-Challenge (school science). Models ran in Ollama on a CPU.

| Protocol | Right | 95% interval | Gain over `gemma3:4b` | Calls | Tokens written |
|---|--:|:-:|:-:|--:|--:|
| Council, accuracy-weighted | 84% | 76 to 91 | +6 (+1 to +12) | 5 | 688 |
| Council vote | 82% | 74 to 89 | +4 (−5 to +13) | 5 | 688 |
| Council, debate when split | 83% | 75 to 90 | +5 (−3 to +14) | 8.3 | 1,208 |
| `gemma3:4b` × 5 | 79% | 71 to 87 | +1 (−4 to +6) | 5 | 645 |
| `gemma3:4b` | 78% | 69 to 86 | | 1 | 128 |
| `qwen2.5:3b` | 76% | 67 to 84 | | 1 | 145 |
| `phi4-mini:3.8b` | 69% | 60 to 78 | | 1 | 151 |
| `granite3.3:2b` | 63% | 54 to 73 | | 1 | 157 |
| `llama3.2:3b` | 62% | 52 to 71 | | 1 | 108 |

| Votes for the winner | Questions | Winner was right |
|---|--:|--:|
| 5 of 5 | 34 | 100% |
| 4 of 5 | 27 | 89% |
| 3 of 5 | 16 | 81% |
| 2 of 5 | 16 | 69% |
| 1 of 5 | 7 | 0% |

- **Shared mistakes set the limit.** When one model is wrong, another is wrong on the same question 52% of the time. At least one member was right on 94 of 100 questions, so voting leaves ten or more on the table.
- **Debate helped members more than the result.** 47 votes went from wrong to right and 16 from right to wrong, yet the council got only one more question right.

## How far to trust this

- **The sample is small.** Most gaps are inside the noise. Against `gemma3:4b` × 5, the weighted council leads by 5 points, with an interval of −1 to +12.
- **The questions were not fresh.** An earlier run used the same 100 questions. We then reworded the voting instruction, because small models misread it, and ran everything again. The earlier run gave 77% for the plain vote, 82% for the weighted vote, 80% for `gemma3:4b` × 5 and 78% for `gemma3:4b`. The plain vote was therefore one point *behind* the best model in one run and four ahead in the other. The weighted vote led in both.
- **The best single model is picked after seeing the scores.** That favours the single model.
- **Several protocols are tested at once,** and the intervals are not adjusted for it.
- **These are school questions with one right answer.** They say nothing about judgement calls, or about large models.

Raw answers, scores and the generated report are in [`benchmarks/runs/2026-12-27-small-models`](../benchmarks/runs/2026-12-27-small-models), and the earlier run is in [`2026-12-27-earlier-instruction`](../benchmarks/runs/2026-12-27-earlier-instruction). The questions come from [GSM8K](https://github.com/openai/grade-school-math) (MIT) and [ARC](https://allenai.org/data/arc) (CC BY-SA 4.0).
