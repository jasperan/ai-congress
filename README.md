<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.svg">
  <img src="docs/images/banner-light.svg" alt="AI Congress" width="420">
</picture>

**Put one question to several language models, count their votes, and keep the dissent on the record.**

[Quick start](#quick-start) · [How a vote is counted](#how-a-vote-is-counted) · [Does it help?](#does-it-help) · [Recorded sessions](https://jasperan.github.io/ai-congress/) · [Docs](docs/)

</div>

<a href="https://jasperan.github.io/ai-congress/"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/debate-dark.png">
  <img src="docs/images/debate-light.png" alt="A finished debate on microservices. Five benches in a half circle, four for No and one for Yes. Below, the case that carried and the count.">
</picture></a>

AI Congress seats the models you already have in Ollama, asks them all the same thing, and counts what they decided. You get the answer that carried, how firmly it carried, and what the others said against it. It runs on your machine, from a terminal, a web page or an HTTP API.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download).

```bash
ollama pull llama3.2:3b && ollama pull qwen2.5:3b && ollama pull gemma3:4b

uv tool install git+https://github.com/jasperan/ai-congress
ai-congress ask "A train leaves at 14:20 and arrives at 17:05. How many minutes is the trip?"
```

<img src="docs/images/ask.svg" alt="Terminal output of ai-congress ask: 165 leads with 2 votes to 3, short of a majority, followed by each dissenting answer">

That is a real run with five small models. Two got it right and three made three different mistakes, so the tool says the answer *leads*. It does not say the council agreed.

```bash
ai-congress ask --debate "Should we rewrite the billing service?"   # argue, then vote again
ai-congress ask --triad architecture "Postgres or DynamoDB?"        # three contrasting roles
ai-congress ask --samples 5 -m qwen2.5:3b "..."                     # one model, five times
ai-congress ask --json "..." | jq .division                         # the full record, for scripts
ai-congress serve                                                   # web page and API on :8000
```

With no `-m`, it seats one installed model per family, because siblings share training data and therefore mistakes.

## How a vote is counted

Counting is the hard part. "Yes, adopt microservices" and "No, do not adopt microservices" are nearly the same sentence: a common embedding model puts them at 0.94 cosine similarity, so a council that pools answers by similarity reports two opposite answers as unanimous. An earlier version of this project did exactly that.

1. **Every member ends its answer with a ballot**, such as `VOTE: No` or `VOTE: 165`. The vote is read from that line, not from the prose above it.
2. **Exact answers are compared exactly.** Numbers, options, yes and no either match or they don't.
3. **Different wordings go back to the members.** Is "stick with a monolith" a no? Are "pilot program" and "run a small trial" the same answer? Each member gets that one narrow question, and two wordings are pooled only if more than half say they match. A yes is never pooled with a no, nor two different numbers.
4. **The result says how firm it is**: unanimous, carried, leads without a majority, or tied.
5. **Dissent is part of the answer.** The losing side's argument is printed next to the winning one, along with anyone who changed their vote during a debate.

When in doubt the count stays split. A false split is visible and you can judge it. A false consensus is not.

One model has one vote. If you [benchmark your own models](docs/benchmark.md), the more accurate ones count for more.

## Does it help?

<!-- benchmark -->
BENCHMARK_BLOCK
<!-- /benchmark -->

## When to use something simpler

- **You have access to one strong model.** Ask it. A council of small models rarely beats a much better single one.
- **The question can be checked.** Run the code, look it up, do the sum. Agreement is not proof: models trained on similar data [make correlated mistakes](https://proceedings.mlr.press/v267/kim25e.html), and [consensus is not verification](https://arxiv.org/abs/2603.06612).
- **You need speed.** A vote costs one call per member. A debate costs three to four.

A council earns its cost when the question is a judgement call and you want to see the strongest objection before you decide.

## Ways to run it

| | |
|---|---|
| **Terminal** | `ai-congress ask`, with live progress for every member |
| **Web** | `ai-congress serve`, then open <http://localhost:8000>. Watch members answer, attach documents, reopen past sessions |
| **API** | `POST /api/chat`, or `/ws/chat` for live frames. See [docs/api.md](docs/api.md) |
| **Docker** | `docker compose up`, using the Ollama on your host ([on Linux, let it listen beyond loopback](docs/configuration.md#docker)) |
| **Full-screen terminal apps** | One in [Go](gotui/), one in [Rust](tui-rs/). Both talk to `ai-congress serve`. See [docs/terminal-apps.md](docs/terminal-apps.md) |

### Models beyond Ollama

Any OpenAI-compatible endpoint works. Set `OPENAI_BASE_URL` and `OPENAI_API_KEY`, then name the models:

```bash
ai-congress ask -b openai -m model-one -m model-two "..."
```

Remote runs have a spending limit of 60 calls per run by default. All settings are in [docs/configuration.md](docs/configuration.md) and [`.env.example`](.env.example).

## How a debate works

1. Each member gives an opening statement and votes. Nobody has seen anyone else.
2. Each reads the others and must engage at least two of them. Peers are shown by role, not by model name, so nobody defers to a brand. If the opening vote was close to unanimous, two members are told to argue the other side.
3. Each closes in 100 words and votes again. The closing votes are counted.

The record keeps both votes, so you can see whether the debate moved anyone.

## Development

```bash
git clone https://github.com/jasperan/ai-congress && cd ai-congress
uv sync --all-extras
uv run pytest                              # no Ollama or database needed
cd frontend && npm ci && npm run dev       # web page with live reload, next to `ai-congress serve`
npm run build                              # writes the page into the Python package
```

`src/ai_congress/core/ballot.py` reads and compares votes, `swarm_orchestrator.py` runs the members, `deliberation.py` runs debates, and `bench.py` measures the result. The repository also holds a congressional simulation and a set of [experiments](docs/experiments.md) that the main path does not use.

## Credits

The debate protocol follows [council-of-high-intelligence](https://github.com/0xNyk/council-of-high-intelligence). [llm-council](https://github.com/karpathy/llm-council) is the closest relative: it has models rank each other's answers and a chairman write the final one, where this project counts votes and keeps the disagreement. Benchmark questions come from [GSM8K](https://github.com/openai/grade-school-math) (MIT) and [ARC](https://allenai.org/data/arc) (CC BY-SA 4.0).

MIT licensed. Made by [Nacho Martinez](https://www.linkedin.com/in/jasperan/).
