"use client";

import { useEffect } from "react";
import {
  SwarmModesWidget,
  SemanticVotingWidget,
  DebateWidget,
  ReasoningRouterWidget,
  ACPWidget,
  RAGPipelineWidget,
  CircuitBreakerWidget,
  ELORatingWidget,
  CongressSimWidget,
  PersonalityWidget,
} from "./components/widgets";

const chapters = [
  { id: "ch1", num: "01", title: "Swarm modes" },
  { id: "ch2", num: "02", title: "Voting" },
  { id: "ch3", num: "03", title: "Debate" },
  { id: "ch4", num: "04", title: "Reasoning" },
  { id: "ch5", num: "05", title: "Protocol" },
  { id: "ch6", num: "06", title: "Retrieval" },
  { id: "ch7", num: "07", title: "Resilience" },
  { id: "ch8", num: "08", title: "Learning" },
  { id: "ch9", num: "09", title: "Simulation" },
  { id: "ch10", num: "10", title: "Personality" },
];

const indexRows = [
  { id: "ch1", num: "01", title: "Swarm intelligence", note: "Four ways to run a swarm: different models, different temperatures, a weighted mix, custom personas", meta: "4 modes" },
  { id: "ch2", num: "02", title: "Semantic voting", note: "Answers clustered by meaning, then counted with model weights and a minority report", meta: "3 algorithms" },
  { id: "ch3", num: "03", title: "Multi-round debate", note: "Toulmin arguments, a devil's advocate and a conviction score per model", meta: "3 rounds" },
  { id: "ch4", num: "04", title: "Adaptive reasoning", note: "Direct, chain-of-thought or tool-using ReAct, chosen per query", meta: "3 modes" },
  { id: "ch5", num: "05", title: "Agent communication", note: "Fourteen protocol modules for roles, handoff and an audited message bus", meta: "14 modules" },
  { id: "ch6", num: "06", title: "RAG pipeline", note: "Documents chunked, embedded and cited chunk by chunk", meta: "512-token windows" },
  { id: "ch7", num: "07", title: "Resilience", note: "Circuit breakers, adaptive timeouts and VRAM-aware concurrency", meta: "5 models" },
  { id: "ch8", num: "08", title: "Learning", note: "ELO ratings and running weights, updated after every vote", meta: "ELO + EMA" },
  { id: "ch9", num: "09", title: "Congressional simulation", note: "Six legislative phases, tick by tick, with amendments and persuasion", meta: "6 phases" },
  { id: "ch10", num: "10", title: "Personality", note: "Big Five traits and emotional state that shift how an agent votes", meta: "5 traits" },
];

const tally = [
  { name: "phi3", weight: "0.21", vote: "Aye", aye: true },
  { name: "mistral", weight: "0.26", vote: "Aye", aye: true },
  { name: "llama3", weight: "0.19", vote: "Aye", aye: true },
  { name: "qwen", weight: "0.18", vote: "Nay", aye: false },
];

const figures = [
  { label: "Swarm modes", value: "4" },
  { label: "Intelligence improvements", value: "35" },
  { label: "Protocol modules", value: "14" },
  { label: "Reasoning modes", value: "3" },
  { label: "Simulation phases", value: "6" },
];

function SeatedMark({ size = 16, filled = 3 }: { size?: number; filled?: number }) {
  const bars = [0.55, 1, 0.78, 0.42];
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      {bars.map((h, i) => (
        <rect
          key={i}
          x={i * 4}
          y={15 - h * 12}
          width="2.2"
          height={h * 12}
          fill={i < filled ? "var(--brass)" : "var(--line-strong)"}
        />
      ))}
    </svg>
  );
}

function Chapter({
  id,
  num,
  title,
  children,
}: {
  id: string;
  num: string;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section id={id} className="section reveal">
      <div className="chapter-head">
        <span className="chapter-num">{num}</span>
        <h2>{title}</h2>
      </div>
      <div className="prose" style={{ marginTop: 24 }}>
        {children}
      </div>
    </section>
  );
}

export default function Home() {
  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) =>
        entries.forEach((e) => {
          if (e.isIntersecting) e.target.classList.add("visible");
        }),
      { threshold: 0.06, rootMargin: "0px 0px -40px 0px" }
    );
    document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, []);

  return (
    <>
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>

      <header className="site-head">
        <div className="page site-head-inner">
          <a href="#top" className="wordmark">
            <SeatedMark size={18} filled={3} />
            AI Congress
          </a>

          <nav aria-label="Chapters" className="head-links">
            <a href="#index" className="head-link head-link-label">
              Chapters
            </a>
            {chapters.map((ch) => (
              <a
                key={ch.id}
                href={`#${ch.id}`}
                className="head-link"
                title={ch.title}
                aria-label={`Chapter ${ch.num}: ${ch.title}`}
              >
                <span className="num">{ch.num}</span>
              </a>
            ))}
          </nav>

          <a className="head-repo" href="https://github.com/jasperan/ai-congress" target="_blank" rel="noopener noreferrer">
            Repository
          </a>

          <details className="head-menu">
            <summary>
              Chapters
              <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
                <path d="M2 4.5 L6 8.5 L10 4.5" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
              </svg>
            </summary>
            <div className="head-menu-panel">
              {chapters.map((ch) => (
                <a key={ch.id} href={`#${ch.id}`}>
                  <span className="figure" style={{ fontSize: "0.6875rem", color: "var(--ink-3)" }}>
                    {ch.num}
                  </span>
                  {indexRows.find((row) => row.id === ch.id)?.title}
                </a>
              ))}
            </div>
          </details>
        </div>
      </header>

      <main id="top">
        <section className="page hero">
          <div>
            <p className="eyebrow">Interactive explorer</p>
            <h1>How a council of local LLMs reaches one verdict</h1>
            <p className="hero-lede">
              Ten chapters run the mechanism. A question goes to several local models, their answers are clustered by meaning,
              the disagreements go to debate, and the tally comes back weighted with the dissent kept beside it.
            </p>
            <div className="hero-actions">
              <a href="#ch1" className="btn">
                Start with swarm modes
              </a>
              <a href="#index" className="btn-quiet">
                Skip to the index
              </a>
            </div>
          </div>

          <div className="record" role="figure" aria-label="Sample verdict record">
            <div className="record-head">
              <span className="figure" style={{ fontSize: "0.75rem", color: "var(--ink-2)" }}>
                Session 12 · sample record
              </span>
              <span className="figure" style={{ fontSize: "0.6875rem", color: "var(--ink-3)" }}>
                4 of 5 seated
              </span>
            </div>
            <div className="record-body">
              <p className="record-question">
                Should the council adopt retrieval first for medical questions
              </p>
              {tally.map((m) => (
                <div className="tally-row" key={m.name}>
                  <span
                    aria-hidden="true"
                    style={{
                      width: 2,
                      height: m.aye ? 14 : 8,
                      background: m.aye ? "var(--brass)" : "var(--line-strong)",
                      justifySelf: "start",
                    }}
                  />
                  <span className="figure" style={{ color: "var(--ink)" }}>
                    {m.name}
                  </span>
                  <span className="figure" style={{ color: "var(--ink-3)", textAlign: "right" }}>
                    {m.weight}
                  </span>
                  <span className="tally-vote" style={{ color: m.aye ? "var(--ink-2)" : "var(--ink-3)" }}>
                    {m.vote}
                  </span>
                </div>
              ))}
              <div
                style={{
                  display: "flex",
                  height: 4,
                  marginTop: 16,
                  borderRadius: 2,
                  overflow: "hidden",
                  background: "var(--surface-3)",
                }}
              >
                {tally.map((m) => (
                  <span
                    key={m.name}
                    style={{
                      flexGrow: parseFloat(m.weight),
                      background: m.aye ? "var(--brass)" : "var(--ink-3)",
                    }}
                  />
                ))}
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", marginTop: 8 }}>
                <span className="figure" style={{ fontSize: "0.6875rem", color: "var(--ink-3)" }}>
                  Aye 3 · Nay 1
                </span>
                <span className="figure" style={{ fontSize: "0.6875rem", color: "var(--ink-3)" }}>
                  by weight
                </span>
              </div>
            </div>
            <div className="record-foot">
              <span className="display" style={{ fontSize: "0.9375rem" }}>
                Verdict: adopted
              </span>
              <span className="figure" style={{ fontSize: "0.6875rem", color: "var(--ink-3)", textAlign: "right" }}>
                0.66 · dissent kept
              </span>
            </div>
          </div>
        </section>

        {/* ---- Index ---- */}
        <section id="index" className="page" style={{ paddingBottom: 40 }}>
          <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", marginBottom: 16 }}>
            <h2 className="display" style={{ fontSize: "1.375rem" }}>
              Chapters
            </h2>
            <span className="figure" style={{ fontSize: "0.75rem", color: "var(--ink-3)" }}>
              10 chapters · 10 interactive records
            </span>
          </div>
          <nav className="index" aria-label="Chapter index">
            {indexRows.map((row) => (
              <a key={row.id} href={`#${row.id}`} className="index-row">
                <span className="figure" style={{ fontSize: "0.75rem", color: "var(--ink-3)" }}>
                  {row.num}
                </span>
                <span>
                  <span className="title">{row.title}</span>
                  <span className="note">{row.note}</span>
                </span>
                <span className="meta figure" style={{ fontSize: "0.6875rem", color: "var(--ink-3)" }}>
                  {row.meta}
                </span>
              </a>
            ))}
          </nav>
        </section>

        <div className="page">
          <Chapter id="ch1" num="01" title="Swarm intelligence">
            <p>
              Instead of trusting a single model, AI Congress sends every query to <strong>several LLMs at once</strong> and
              aggregates their responses through weighted voting. An ensemble catches errors that a single model misses, and the
              spread of answers is information in itself.
            </p>
            <p>
              Four swarm modes cover different needs. Multi-model queries different architectures in parallel (phi3, mistral,
              llama3, qwen, deepseek). Multi-request runs one model at several temperatures for diversity. Hybrid seats the top
              performers by weight. Personality gives every seat a persona. All four stream their votes as they arrive.
            </p>
            <SwarmModesWidget />
            <p>
              The orchestrator runs requests concurrently with a configurable semaphore, ten parallel by default, and hands the
              candidates to the voting engine.
            </p>
          </Chapter>

          <Chapter id="ch2" num="02" title="Semantic voting and consensus">
            <p>
              Traditional voting counts identical strings, but models express the same idea in different words: &quot;The capital
              is Paris&quot; and &quot;France&apos;s capital city is Paris&quot; are one answer. AI Congress uses an{" "}
              <strong>LLM judge</strong> to cluster responses by meaning before it counts them.
            </p>
            <p>
              Three algorithms are available: <strong>weighted majority</strong> by model performance, <strong>confidence-based
              voting</strong> from self-reported certainty, and a <strong>temperature ensemble</strong> that gives lower
              temperature more weight. A selector picks among them per query. The engine also writes a <strong>minority
              report</strong>, so the strongest dissent stays next to the verdict.
            </p>
            <SemanticVotingWidget />
            <p>
              Calibration checks the claim: a model that says it is 80% confident should be right about 80% of the time. The
              fitted curve adjusts that model&apos;s future weight.
            </p>
          </Chapter>

          <Chapter id="ch3" num="03" title="Multi-round debate">
            <p>
              Voting takes a snapshot; debate explores the reasoning space. Arguments follow the Toulmin model, with a claim,
              evidence, warrant, qualifier and rebuttal, so a model has to build a case instead of asserting a position.
            </p>
            <p>
              Debates run up to three rounds with <strong>dynamic depth</strong>: early consensus ends them, contention triggers
              the full protocol. One model is always the <strong>devil&apos;s advocate</strong>, which keeps the emerging
              consensus challenged. Conviction scores follow each model across rounds, with a bonus for holding a line.
            </p>
            <DebateWidget />
            <p>
              Pressure prompts escalate. Round one is open; round two presents the opposing view and asks for certainty; round
              three introduces the devil&apos;s advocate; the final round demands a position. An <strong>indecision detector</strong>{" "}
              finds the models that flip and down-weights their votes.
            </p>
          </Chapter>

          <Chapter id="ch4" num="04" title="Adaptive reasoning">
            <p>
              Not every question deserves the same process. A factual lookup should be instant, a word problem needs steps, and a
              current-events question needs tools. The router classifies each query and picks one of three modes.
            </p>
            <p>
              <strong>Direct</strong> answers simple queries. <strong>Chain-of-thought</strong> works multi-step reasoning.{" "}
              <strong>ReAct</strong> loops through thought, action and observation with real tools: web search (DuckDuckGo,
              SearXNG) and a calculator. A domain classifier (math, coding, science, general) refines the choice.
            </p>
            <ReasoningRouterWidget />
            <p>
              A verification pass searches the web to check the answer and flags what it cannot confirm. Meta-cognitive tracking
              watches uncertainty, so the system can ask for a human instead of guessing.
            </p>
          </Chapter>

          <Chapter id="ch5" num="05" title="Agent communication protocol">
            <p>
              AI Congress does not only run models in parallel; it coordinates them as a team. The <strong>Agent Communication
              Protocol</strong> defines 14 modules for discovery, message passing, role assignment and task delegation.
            </p>
            <p>
              Five roles drive the work. The <strong>planner</strong> splits a query into sub-tasks, <strong>workers</strong>{" "}
              research and draft, the <strong>critic</strong> challenges weak arguments, the <strong>judge</strong> scores quality,
              and the <strong>synthesizer</strong> merges the best parts into one answer. A supervisor watches agent health with
              heartbeats and retries failed work with backoff.
            </p>
            <ACPWidget />
            <p>
              The message bus carries pub/sub traffic between agents. Hash-based anchors let a model point at a specific part of
              another response during cross-examination, and an audit trail records every decision.
            </p>
          </Chapter>

          <Chapter id="ch6" num="06" title="RAG pipeline">
            <p>
              Models only know what they were trained on. <strong>Retrieval-augmented generation</strong> injects relevant
              documents into the prompt at query time. The pipeline ingests PDF, DOCX, XLSX, Markdown and PPTX, chunks them,
              embeds the chunks and retrieves the closest ones per query.
            </p>
            <p>
              Chunks are 512 tokens with 50 tokens of overlap, so context survives a boundary. Embeddings come from
              sentence-transformers and live in Oracle Vector DB in production or SQLite locally. A query is embedded, matched by
              cosine similarity, and the top-k chunks go into the prompt; the answer cites the chunk it used.
            </p>
            <RAGPipelineWidget />
            <p>
              Multi-source fusion weights chunks from different documents by relevance. A precedent store keeps past decisions in
              the vector database, so the system can cite its own earlier reasoning the way a court cites case law.
            </p>
          </Chapter>

          <Chapter id="ch7" num="07" title="Resilience and coordination">
            <p>
              Depending on several models means failures are normal: a model crashes, VRAM runs out, a response takes too long. The
              system borrows the standard patterns from distributed systems.
            </p>
            <p>
              A <strong>circuit breaker</strong> tracks failures per model, opens after consecutive failures and routes around the
              model; after a cooldown it half-opens to test recovery. <strong>Adaptive timeouts</strong> follow an exponential
              moving average of response time, so fast models get tight deadlines. When enough models fail, the ensemble degrades
              from full to simplified to a single model.
            </p>
            <CircuitBreakerWidget />
            <p>
              The concurrency governor reads nvidia-smi and throttles parallel requests under memory pressure, which prevents the
              OOM crash that would take the whole council down. Coalition formation groups similar responses before voting to save
              redundant work.
            </p>
          </Chapter>

          <Chapter id="ch8" num="08" title="Learning and adaptation">
            <p>
              The council also learns which models answer best. A <strong>dynamic weight system</strong> keeps ELO ratings, as in
              chess, and exponential moving averages, updated from voting outcomes and feedback.
            </p>
            <p>
              A win raises a model&apos;s rating and nudges its weight up; a loss does the reverse. The EMA formula (
              <code>w_new = alpha * win + (1 - alpha) * w_old</code>) keeps adaptation smooth, so recent performance counts more
              than old history without overreacting to one bad answer. Thumbs up or down from a user adjust the same weights
              directly.
            </p>
            <ELORatingWidget />
            <p>
              Prompt templates are A/B tested and the strongest kept. Personality state persists across sessions, so an
              agent&apos;s mood carries over. All of it reuses inference that already happened, so learning costs no extra tokens.
            </p>
          </Chapter>

          <Chapter id="ch9" num="09" title="Congressional simulation">
            <p>
              The flagship mode is a <strong>full congressional simulation</strong>: agents role-play legislators debating a policy
              proposal through six phases, from introduction and committee to floor debate, amendments, final arguments and the
              vote, streamed tick by tick.
            </p>
            <p>
              Each agent takes a personality from the US Congress dataset (47 real senators and representatives with party and
              policy positions), from Hollywood or from YouTube. Amendments can rewrite the bill and are voted on before the final
              vote; sentiment tracks each agent&apos;s mood, and a persuasion graph shows who is moving whom.
            </p>
            <CongressSimWidget />
            <p>
              A Rust TUI gives the closest view: the layout changes with the phase and shows the persuasion graph, amendment diffs,
              filibuster alerts and a vote prediction. Transcripts export as Markdown or JSON.
            </p>
          </Chapter>

          <Chapter id="ch10" num="10" title="Personality and emotional voting">
            <p>
              Agents are not identical reasoning machines. Each carries a <strong>Big Five profile</strong> (openness,
              conscientiousness, extraversion, agreeableness, neuroticism) that shapes how it argues and votes. Agreeable agents
              compromise sooner; neurotic ones hedge more.
            </p>
            <p>
              Emotional state persists between sessions, so a frustrated agent arrives frustrated. Communication style follows the
              profile: formal agents cite evidence, casual ones talk plainly. <strong>Emotional voting</strong> then weights each
              ballot by state, so confidence counts for more than anxiety.
            </p>
            <PersonalityWidget />
            <p>
              Three personality sets ship with the project: US Congress, Hollywood and YouTubers. Custom profiles come from the
              five trait sliders.
            </p>
          </Chapter>

          <section className="section reveal">
            <div className="chapter-head">
              <span className="chapter-num">—</span>
              <h2>The full picture</h2>
            </div>
            <div className="prose" style={{ marginTop: 24 }}>
              <p>
                A query enters through any interface (web UI, CLI, TUI, API), gets routed to a reasoning mode, goes to a swarm of
                agents that debate and vote, learns from the outcome and returns a consensus answer, backed by retrieval and
                protected by the resilience layer.
              </p>
            </div>

            <dl className="figures">
              {figures.map((f, i) => (
                <div key={f.label} className="figure-cell">
                  <dd className={i === 4 ? "value accent" : "value"}>{f.value}</dd>
                  <dt className="label">{f.label}</dt>
                </div>
              ))}
            </dl>

            <div className="prose" style={{ marginTop: 32 }}>
              <p>
                The system runs on local Ollama models with no API cost, keeps its learning state in Oracle 26ai Free, and ships
                with Docker for deployment. It is a working implementation, not a diagram of one: every chapter above is a piece
                of the same codebase.
              </p>
            </div>
          </section>
        </div>
      </main>

      <footer className="page" style={{ borderTop: "1px solid var(--line)", marginTop: 8 }}>
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "baseline",
            justifyContent: "space-between",
            gap: 16,
            padding: "32px 0 48px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <SeatedMark size={16} filled={3} />
            <span className="display" style={{ fontSize: "0.9375rem" }}>
              AI Congress
            </span>
            <span style={{ color: "var(--line-strong)" }}>·</span>
            <span style={{ fontSize: "0.8125rem", color: "var(--ink-3)" }}>Weighted ensemble verdicts</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 20 }}>
            <span style={{ fontSize: "0.8125rem", color: "var(--ink-3)" }}>FastAPI · Svelte · Rust TUI · Ollama</span>
            <a
              href="https://github.com/jasperan/ai-congress"
              target="_blank"
              rel="noopener noreferrer"
              style={{ fontSize: "0.8125rem", color: "var(--ink-2)", textDecoration: "underline", textUnderlineOffset: 3 }}
            >
              GitHub
            </a>
          </div>
        </div>
      </footer>
    </>
  );
}
