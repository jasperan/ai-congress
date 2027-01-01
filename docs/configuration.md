# Configuration

Nothing needs configuring if Ollama runs on this machine.

## Environment

A `.env` file in the working directory is read at startup. [`.env.example`](../.env.example) lists the variables. The common ones:

| Variable | |
|---|---|
| `OLLAMA_BASE_URL` | where Ollama listens |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` | any OpenAI-compatible endpoint, used with `-b openai` |
| `OPENCODE_GO_API_KEY` | DeepSeek models through opencode-go, used with `-b pi` |
| `MUSE_BASE_URL`, `MUSE_MODEL` | the local Muse-Glimmer server, used with `-b muse` or by naming `muse-glimmer` |
| `AICONGRESS_API_KEY` | protects routes that change something |
| `AI_CONGRESS_DATA` | where sessions are kept |
| `ORACLE_PASSWORD` | turns on Oracle AI Database, below |

## config/config.yaml

Optional, for settings without a variable. These are the ones worth changing:

```yaml
ollama:
  timeout: 600                  # seconds for one answer. A cold model on a CPU is slow

deliberation:
  restate_gate_enabled: true    # default false: members restate the question first, one more call each
  dissent_quota_enabled: true   # make members argue the other side when all agree early
  dissent_steelman_count: 2
  engagement_min_peers: 2       # peers each member must answer in round two

security:
  max_cloud_calls_per_run: 60   # stops a remote run that grows too large
  max_cloud_calls_per_session: 600
```

A file named `triads.json`, `personalities.json` or `models_benchmark.json` in `config/` replaces the bundled one. The originals are in [`src/ai_congress/resources`](../src/ai_congress/resources).

## Muse-Glimmer

[Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR) needs its own OpenAI-compatible server (ExLlamaV3 through TabbyAPI, about 8.7 GB of free GPU memory). Add `--served-model-name muse-glimmer --port 8020 --disable-auth true --max-seq-len 32768` to the model page's TabbyAPI start command, and keep it on `127.0.0.1`, because it has no login. It is not an Ollama model, is text-only, has no embeddings, and is never the default backend. The preset is:

```yaml
muse:
  base_url: http://127.0.0.1:8020/v1
  model: muse-glimmer
  timeout: 600          # seconds; thinking can take a while
  max_tokens: 4096      # floor: thinking counts against it, so a smaller cap leaves no answer
  reasoning_effort: low # low, medium, high or xhigh
```

The preset sends no sampling values, so the server's recommended ones apply. `-b muse` sends the whole council to that server; naming `muse-glimmer` in a council with Ollama members seats it beside them.

## Voting weights

Every model has one vote. To let accurate models count for more, [measure](benchmark.md) yours:

```bash
ai-congress bench --save-weights
```

This writes `config/models_benchmark.json`, which is read from the working directory. Weights apply when every seated model has been measured. One unknown and all go back to one vote each, because an unknown is not a low score. A model with accuracy *p* weighs log(*p* / (1 − *p*)), so 78% counts twice as much as 65%, and 50% counts for nothing.

Accuracy on school questions says little about judgement calls. Weigh the vote when your questions resemble the ones you measured with.

## Where data lives

Sessions, events and uploads go to `AI_CONGRESS_DATA` if it is set, to `./data` if that folder exists, and otherwise to `~/.local/share/ai-congress`.

## Docker

`docker compose up` serves the page on port 8000 and uses the Ollama on your host. On Linux, Ollama listens on loopback only, which a container cannot reach. Start it with `OLLAMA_HOST=0.0.0.0 ollama serve`, or set `OLLAMA_BASE_URL` to an address the container can use.

## Oracle AI Database

Optional. With `ORACLE_PASSWORD` set, events go to the database and document search uses its vector index. Without it, events are written to local files. If the database is down, everything else keeps working.

## Document search and voice

These need extra packages:

```bash
uv tool install "ai-congress[full] @ git+https://github.com/jasperan/ai-congress"
```

Web search uses DuckDuckGo. For your own SearXNG, run `docker compose -f docker-compose.searxng.yml up -d` and set `WEB_SEARCH_DEFAULT_ENGINE=searxng` and `SEARXNG_URL=http://localhost:8888`.
