# API

`ai-congress serve` answers on `http://localhost:8000`. The full schema is at `/docs`.

## Ask a question

```bash
curl -s localhost:8000/api/chat -H 'Content-Type: application/json' -d '{
  "prompt": "Should a five-person startup build its first product as microservices?",
  "mode": "deliberation"
}'
```

| Field | Default | |
|---|---|---|
| `prompt` | required | |
| `mode` | `multi_model` | `multi_model` votes once. `deliberation` debates, then votes. `multi_request` samples one model several times. `hybrid` samples several models. `personality` gives one model several characters |
| `models` | one per installed family | up to 20 |
| `triad` | | with `deliberation`: a three-role panel from `GET /api/triads` |
| `temperatures` | | for `multi_request` and `hybrid`: one answer per value |
| `evidence` | `false` | with `deliberation`: search the web before the debate |
| `search_web`, `use_rag`, `document_ids` | | add web results or uploaded documents to the question |
| `inference_backend` | `ollama` | `ollama`, `openai`, `pi` or `muse` |

The result:

| Field | |
|---|---|
| `decision` | what the leading side voted for. `null` on a tie |
| `outcome` | `unanimous`, `majority`, `plurality`, `tie`, or `no_vote` when nobody answered |
| `division` | the count with the leading side first, as in `4-1` or `2-1-1-1` |
| `confidence` | the leading side's share of the vote. It measures agreement, not the chance of being right |
| `final_answer` | the leading side's best-weighted answer, in full |
| `dissent` | each losing side: its decision, its voters, and its argument |
| `vote_breakdown` | every side with its weight and voters |
| `ballots` | after a debate: each member's `opening` and `closing` vote, and whether it `changed` |
| `responses` | every member's answer, including failures and their reason |
| `usage` | calls, tokens and seconds |

## Watch it happen

Connect to `/ws/chat` and send the same JSON. Frames arrive in this order:

| Frame | |
|---|---|
| `start` | the question was accepted |
| `round` | a stage began. `title` names it |
| `status_init`, `status_update` | who is seated, then `Generating...`, `Complete` or `Failed` for one member |
| `chunk` | a piece of one member's answer |
| `ballot` | one member voted. `decision` is `null` if no vote could be read |
| `model_response` | the complete text of each member that answered |
| `final_answer` | the result, with the fields above |
| `end` | |
| `error` | the request was refused. The socket stays open |

Closing the socket stops the models.

## Past sessions

`GET /api/replays` lists them, `GET /api/replays/{session_id}` returns one in full. They are JSON files in the [data directory](configuration.md#where-data-lives).

## Limits and access

- Requests under `/api/` are limited to 60 a minute per client address, and 120 for `/api/chat` and `/api/deliberation`. Loopback is exempt. `X-Forwarded-For` is trusted only when the direct peer is loopback.
- Set `AICONGRESS_API_KEY` to require an `X-API-Key` header on routes that change something: document upload and deletion, model pulls, personalities, feedback and negotiation. Asking questions does not need the key, so put a reverse proxy in front before exposing the server.
- `/api/browse` fetches public addresses only, including after redirects.
