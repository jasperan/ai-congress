# Experiments

Code in this repository that `ai-congress ask` and the web page do not use. It is tested, but unlike the vote and the debate it has no benchmark behind it. Treat its output as unproven.

| What | Where | Try it |
|---|---|---|
| **Enhanced pipeline.** Splits a question into parts, picks a reasoning style and models per domain, debates to a variable depth, and learns weights from feedback | `core/enhanced_orchestrator.py` and the packages beside it | `POST /api/chat/enhanced` |
| **Negotiation.** Members trade demands and concessions towards a compromise instead of a winner | `core/negotiation/` | `ai-congress negotiate "..."` |
| **Congressional simulation.** Members with parties, moods and lobbyists debate and amend a bill | `core/simulation.py` | `/ws/simulation`, or the [Rust app](terminal-apps.md#rust) |
| **Semantic voting.** A judge model groups answers by claim instead of reading ballots | `core/semantic_voting.py` | `"voting_mode": "semantic"` in `POST /api/chat` |
| **Personalities.** One model speaks as several characters | `resources/personalities.json` | the Caucus tab |
| **Precedents.** Past deliberations stored and searched as case law | `core/precedent/` | `GET /api/precedents` |
