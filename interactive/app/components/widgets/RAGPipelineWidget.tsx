"use client";

import { useState, useEffect, useRef, useCallback } from "react";

/* ------------------------------------------------------------------ */
/*  Data & constants                                                   */
/* ------------------------------------------------------------------ */

const STAGES = [
  { key: "document", label: "Document", icon: "DOC" },
  { key: "chunk",    label: "Chunk",    icon: "CHK" },
  { key: "embed",    label: "Embed",    icon: "VEC" },
  { key: "store",    label: "Store",    icon: "DB"  },
  { key: "retrieve", label: "Retrieve", icon: "QRY" },
  { key: "generate", label: "Generate", icon: "GEN" },
] as const;

type StageKey = (typeof STAGES)[number]["key"];

const SAMPLE_DOC =
  "AI Congress uses a multi-agent architecture where autonomous LLM agents " +
  "collaborate through structured debate and weighted voting to produce " +
  "consensus answers. Each agent can leverage tools including web search, " +
  "RAG retrieval, and chain-of-thought reasoning. The swarm orchestrator " +
  "coordinates parallel execution across models like Mistral, Phi-3, and " +
  "LLaMA, collecting responses that are ranked by a voting engine using " +
  "confidence-based ensemble methods.";

const CC = ["#24211c", "#4b4438", "#6d5833", "#746a58", "#a89c83"];

const CHUNKS = [
  { text: "AI Congress uses a multi-agent architecture where autonomous LLM agents collaborate through structured debate and weighted voting", c: CC[0] },
  { text: "weighted voting to produce consensus answers. Each agent can leverage tools including web search, RAG retrieval", c: CC[1] },
  { text: "RAG retrieval, and chain-of-thought reasoning. The swarm orchestrator coordinates parallel execution across models", c: CC[2] },
  { text: "parallel execution across models like Mistral, Phi-3, and LLaMA, collecting responses that are ranked", c: CC[3] },
  { text: "ranked by a voting engine using confidence-based ensemble methods.", c: CC[4] },
];

const EMB = [
  [0.23, -0.15, 0.87, 0.42, -0.31, 0.09, 0.55, -0.72],
  [0.18, 0.61, -0.44, 0.33, 0.07, -0.56, 0.29, 0.81],
  [-0.39, 0.47, 0.12, -0.68, 0.54, 0.21, -0.15, 0.63],
  [0.71, -0.22, 0.38, 0.15, -0.49, 0.66, -0.08, 0.44],
  [-0.11, 0.34, -0.57, 0.82, 0.26, -0.41, 0.73, -0.19],
];

type QData = { qv: number[]; m: number[]; d: number[]; a: string };

const QUERIES: Record<string, QData> = {
  "How do agents collaborate?": {
    qv: [0.21, -0.12, 0.83, 0.38, -0.28, 0.11, 0.52, -0.69],
    m: [0, 1, 2],
    d: [0.034, 0.187, 0.241],
    a: "Agents collaborate through a multi-agent architecture [1] where they " +
       "engage in structured debate and weighted voting to reach consensus [1]. " +
       "Each agent leverages specialized tools including RAG retrieval and " +
       "chain-of-thought reasoning [2], coordinated by a swarm orchestrator " +
       "that manages parallel execution [3].",
  },
  "What models are used?": {
    qv: [0.68, -0.19, 0.35, 0.11, -0.45, 0.62, -0.05, 0.41],
    m: [3, 4, 2],
    d: [0.029, 0.156, 0.312],
    a: "The system runs models including Mistral, Phi-3, and LLaMA in " +
       "parallel execution [1]. Responses from these models are collected " +
       "and ranked by a voting engine [2] that uses confidence-based ensemble " +
       "methods. The swarm orchestrator coordinates this parallel model " +
       "execution [3].",
  },
  "How does voting work?": {
    qv: [0.15, 0.58, -0.40, 0.30, 0.10, -0.52, 0.25, 0.77],
    m: [1, 4, 0],
    d: [0.042, 0.118, 0.274],
    a: "Voting works through weighted consensus: each agent produces an answer " +
       "with a confidence score [1], then a voting engine applies " +
       "confidence-based ensemble methods to rank all responses [2]. The " +
       "multi-agent architecture uses structured debate combined with " +
       "weighted voting to produce consensus answers [3].",
  },
};

const Q_OPTS = Object.keys(QUERIES);

const mono = { fontFamily: "var(--font-mono)" } as const;
const labelS = { ...mono, fontSize: "0.75rem", color: "#746a58", marginBottom: 8 } as const;
const panelBg = { background: "var(--surface-2)", borderRadius: 8, border: "1px solid var(--line)" } as const;

function useTypewriter(text: string, speed: number, active: boolean) {
  const [out, setOut] = useState("");
  const [done, setDone] = useState(false);
  useEffect(() => {
    if (!active) { setOut(""); setDone(false); return; }
    let i = 0; setOut(""); setDone(false);
    const iv = setInterval(() => {
      i++; setOut(text.slice(0, i));
      if (i >= text.length) { clearInterval(iv); setDone(true); }
    }, speed);
    return () => clearInterval(iv);
  }, [text, speed, active]);
  return { out, done };
}

export default function RAGPipelineWidget() {
  const [mounted, setMounted] = useState(false);
  useEffect(() => { setMounted(true); }, []);

  const [query, setQuery] = useState(Q_OPTS[0]);
  const [running, setRunning] = useState(false);
  const [activeStage, setActiveStage] = useState<StageKey | null>(null);
  const [completed, setCompleted] = useState<Set<StageKey>>(new Set());
  const [frozen, setFrozen] = useState<StageKey | null>(null);
  const [stageReady, setStageReady] = useState<Record<string, boolean>>({});
  const [genOn, setGenOn] = useState(false);
  const timers = useRef<ReturnType<typeof setTimeout>[]>([]);

  const q = QUERIES[query];
  const { out: genText, done: genDone } = useTypewriter(q.a, 18, genOn);

  const clearTimers = useCallback(() => { timers.current.forEach(clearTimeout); timers.current = []; }, []);
  const reset = useCallback(() => { clearTimers(); setRunning(false); setActiveStage(null); setCompleted(new Set()); setFrozen(null); setStageReady({}); setGenOn(false); }, [clearTimers]);
  const sched = useCallback((fn: () => void, ms: number) => { const t = setTimeout(fn, ms); timers.current.push(t); }, []);

  /* Animate through all pipeline stages */
  const runPipeline = useCallback(() => {
    reset();
    setRunning(true);
    const dur = [800, 1000, 900, 700, 1000, 100];
    let acc = 200;

    STAGES.forEach((s, i) => {
      sched(() => {
        setActiveStage(s.key);
        setStageReady((p) => ({ ...p, [s.key]: true }));
        if (s.key === "generate") setGenOn(true);
      }, acc);
      acc += dur[i];
      if (i < STAGES.length - 1) {
        sched(() => {
          setCompleted((p) => new Set([...p, s.key]));
          setActiveStage(null);
        }, acc);
      }
    });

    const typeTime = q.a.length * 18 + 400;
    sched(() => {
      setCompleted((p) => new Set([...p, "generate"]));
      setActiveStage(null);
      setRunning(false);
    }, acc + typeTime);
  }, [reset, sched, q.a.length]);

  /* Which stage detail to show */
  const inspect = frozen ?? activeStage;

  /* Render citation-highlighted text */
  const cited = (text: string) =>
    text.split(/(\[\d\])/g).map((part, i) => {
      const m = part.match(/^\[(\d)\]$/);
      if (m) {
        const idx = +m[1] - 1;
        const col = q.m[idx] !== undefined ? CHUNKS[q.m[idx]].c : "#746a58";
        return (
          <span key={i} style={{ color: col, fontWeight: 500, fontSize: "0.75rem", verticalAlign: "super", cursor: "pointer" }} title={`Chunk ${q.m[idx]}`}>
            {part}
          </span>
        );
      }
      return <span key={i}>{part}</span>;
    });

  if (!mounted) return null;

  /* CSS class for each stage box */
  const cls = (k: StageKey) =>
    ["pipeline-stage", activeStage === k && "active", completed.has(k) && "completed", frozen === k && "active"]
      .filter(Boolean)
      .join(" ");

  /* ---------------------------------------------------------------- */
  /*  Stage detail renderer                                            */
  /* ---------------------------------------------------------------- */

  const detail = (k: StageKey) => {
    const fade = {} as const;

    switch (k) {
      case "document":
        return (
          <div style={fade}>
            <div style={labelS}>Parsed document (PDF / DOCX / MD)</div>
            <div style={{ ...panelBg, padding: "12px 16px", ...mono, fontSize: "0.8125rem", lineHeight: 1.7, color: "#625a4b" }}>
              {SAMPLE_DOC}
            </div>
            <div style={{ marginTop: 8, fontSize: "0.75rem", color: "#746a58" }}>
              {SAMPLE_DOC.split(" ").length} words | ~{Math.ceil(SAMPLE_DOC.length / 4)} tokens
            </div>
          </div>
        );

      case "chunk":
        return (
          <div style={fade}>
            <div style={labelS}>Chunked (512 tokens, 50 token overlap)</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {CHUNKS.map((ch, i) => (
                <div key={i} style={{ display: "flex", alignItems: "flex-start", gap: 8,  }}>
                  <span style={{ flexShrink: 0, width: 20, height: 20, borderRadius: 4, background: ch.c, display: "flex", alignItems: "center", justifyContent: "center", fontSize: "0.6875rem", color: "var(--surface)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
                    {i}
                  </span>
                  <span style={{ fontSize: "0.75rem", color: "#625a4b", borderLeft: `2px solid ${ch.c}`, paddingLeft: 8, lineHeight: 1.5 }}>
                    {ch.text}
                  </span>
                </div>
              ))}
            </div>
            <div style={{ marginTop: 10, fontSize: "0.75rem", color: "#746a58" }}>
              Overlapping regions shown where chunks share tokens
            </div>
          </div>
        );

      case "embed":
        return (
          <div style={fade}>
            <div style={labelS}>sentence-transformers embedding (768-dim, first 8 shown)</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              {EMB.map((v, i) => (
                <div key={i} style={{ display: "flex", alignItems: "center", gap: 8,  }}>
                  <span style={{ flexShrink: 0, width: 8, height: 8, borderRadius: 2, background: CC[i] }} />
                  <span style={{ ...mono, fontSize: "0.75rem", color: "#625a4b" }}>
                    [{v.map((n) => n.toFixed(2)).join(", ")}, ...]
                  </span>
                </div>
              ))}
            </div>
          </div>
        );

      case "store":
        return (
          <div style={fade}>
            <div style={labelS}>Vector Store (Oracle Vector DB)</div>
            <div style={{ position: "relative", height: 120, ...panelBg, overflow: "hidden" }}>
              {EMB.map((v, i) => {
                const x = ((v[0] + 1) / 2) * 80 + 5;
                const y = ((v[1] + 1) / 2) * 70 + 10;
                return (
                  <div
                    key={i}
                    title={`Chunk ${i}`}
                    style={{
                      position: "absolute",
                      left: `${x}%`,
                      top: `${y}%`,
                      width: 10,
                      height: 10,
                      borderRadius: "50%",
                      background: CC[i],
                      transform: "translate(-50%,-50%)",
                    }}
                  />
                );
              })}
              <div style={{ position: "absolute", bottom: 8, right: 12, ...mono, fontSize: "0.6875rem", color: "#746a58" }}>
                5 vectors stored
              </div>
            </div>
          </div>
        );

      case "retrieve":
        return (
          <div style={fade}>
            <div style={labelS}>Similarity search: top-3 nearest chunks</div>
            <div style={{ ...panelBg, padding: "10px 12px", marginBottom: 8 }}>
              <div style={{ ...mono, fontSize: "0.6875rem", color: "#746a58", marginBottom: 4 }}>
                Query vector
              </div>
              <div style={{ ...mono, fontSize: "0.75rem", color: "#625a4b" }}>
                [{q.qv.map((n) => n.toFixed(2)).join(", ")}, ...]
              </div>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {q.m.map((ci, rank) => (
                <div
                  key={rank}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 8,
                    padding: "8px 12px",
                    borderRadius: 6,
                    background: "var(--surface)",
                    border: `1px solid ${CHUNKS[ci].c}33`,
                    
                  }}
                >
                  <span style={{ flexShrink: 0, width: 18, height: 18, borderRadius: 4, background: CHUNKS[ci].c, display: "flex", alignItems: "center", justifyContent: "center", fontSize: "0.6875rem", color: "var(--surface)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
                    {ci}
                  </span>
                  <span style={{ flex: 1, fontSize: "0.75rem", color: "#625a4b", lineHeight: 1.45 }}>
                    {CHUNKS[ci].text.slice(0, 70)}...
                  </span>
                  <span style={{ flexShrink: 0, ...mono, fontSize: "0.6875rem", color: q.d[rank] < 0.1 ? "var(--ok)" : "var(--ink-3)" }}>
                    d={q.d[rank].toFixed(3)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        );

      case "generate":
        return (
          <div style={fade}>
            <div style={labelS}>LLM generation with retrieved context</div>
            <div style={{ ...panelBg, padding: "10px 12px", marginBottom: 10 }}>
              <div style={{ ...mono, fontSize: "0.6875rem", color: "#746a58", marginBottom: 4 }}>
                Prompt context
              </div>
              <div style={{ ...mono, fontSize: "0.75rem", color: "#625a4b", lineHeight: 1.5 }}>
                Given the following context chunks, answer the question.
                <br />
                [Chunk {q.m[0]}] [Chunk {q.m[1]}] [Chunk {q.m[2]}]
                <br />
                Question: {query}
              </div>
            </div>
            <div style={{ fontSize: "0.875rem", color: "#24211c", lineHeight: 1.75, minHeight: 60 }}>
              {genDone ? (
                cited(q.a)
              ) : (
                <span>
                  {cited(genText)}
                  <span className="typewriter-cursor" />
                </span>
              )}
            </div>
            {genDone && (
              <div style={{ marginTop: 12, padding: "8px 12px", background: "var(--surface)", borderRadius: 6, border: "1px solid var(--line)", ...mono, fontSize: "0.6875rem", color: "#625a4b" }}>
                <div style={{ color: "#746a58", marginBottom: 4 }}>
                  Source attribution
                </div>
                {q.m.map((ci, i) => (
                  <div key={i} style={{ display: "flex", gap: 6, alignItems: "center", marginTop: 3 }}>
                    <span style={{ color: CHUNKS[ci].c, fontWeight: 500 }}>[{i + 1}]</span>
                    <span>Chunk {ci}: {CHUNKS[ci].text.slice(0, 55)}...</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        );

      default:
        return null;
    }
  };

  /* Arrow connector between stage boxes */
  const Arrow = () => (
    <svg width="24" height="16" viewBox="0 0 24 16" style={{ flexShrink: 0, opacity: 0.3 }}>
      <path d="M0 8 L18 8 M14 3 L20 8 L14 13" stroke="#746a58" strokeWidth="1.5" fill="none" />
    </svg>
  );

  /* ---------------------------------------------------------------- */
  /*  Render                                                           */
  /* ---------------------------------------------------------------- */

  return (
    <div className="widget-container">
      <div className="widget-label">Retrieval pipeline</div>

      {/* Query selector */}
      <div style={{ marginBottom: 16 }}>
        <div style={{ ...mono, fontSize: "0.75rem", color: "#746a58", marginBottom: 8 }}>
          Query
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {Q_OPTS.map((o) => (
            <button
              key={o}
              className={`btn-mono${query === o ? " active" : ""}`}
              disabled={running}
              style={{ opacity: running && query !== o ? 0.55 : 1 }}
              onClick={() => {
                if (!running) { setQuery(o); reset(); }
              }}
            >
              {o}
            </button>
          ))}
        </div>
      </div>

      {/* Pipeline stage boxes */}
      <div
        className="scrollbar-hide"
        style={{ display: "flex", alignItems: "center", gap: 6, overflowX: "auto", paddingBottom: 4, marginBottom: 16 }}
      >
        {STAGES.map((s, i) => (
          <div key={s.key} style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <div
              className={cls(s.key)}
              onClick={() => {
                if (completed.has(s.key) || activeStage === s.key)
                  setFrozen((p) => (p === s.key ? null : s.key));
              }}
              style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 4, padding: "10px 12px", minWidth: 84, minHeight: 64, position: "relative" }}
            >
              <span
                style={{
                  ...mono,
                  fontSize: "0.6875rem",
                  color: activeStage === s.key || frozen === s.key ? "var(--brass-deep)" : completed.has(s.key) ? "var(--ok)" : "var(--ink-3)",
                }}
              >
                {s.icon}
              </span>
              <span
                style={{
                  fontSize: "0.75rem",
                  color: activeStage === s.key || frozen === s.key ? "var(--ink)" : completed.has(s.key) ? "var(--ink-2)" : "var(--ink-3)",
                }}
              >
                {s.label}
              </span>
              {frozen === s.key && (
                <span style={{ position: "absolute", top: -6, right: -6, width: 16, height: 16, borderRadius: "50%", background: "var(--brass-deep)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "0.6875rem", color: "var(--surface)" }}>
                  i
                </span>
              )}
            </div>
            {i < STAGES.length - 1 && <Arrow />}
          </div>
        ))}
      </div>

      {/* Controls */}
      <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 16 }}>
        <button className="btn-mono" onClick={runPipeline} disabled={running}>
          {running ? "Running" : "Run pipeline"}
        </button>
        {(completed.size > 0 || running) && (
          <button className="btn-mono" onClick={reset}>Reset</button>
        )}
        {frozen && (
          <span style={{ ...mono, fontSize: "0.75rem", color: "#746a58", display: "flex", alignItems: "center", gap: 8 }}>
            Inspecting {frozen}
            <button className="btn-mono" style={{ height: 26, padding: "0 8px" }} onClick={() => setFrozen(null)}>
              Close
            </button>
          </span>
        )}
      </div>

      {/* Progress bar */}
      {running && (
        <div style={{ height: 2, background: "rgba(36,33,28,0.05)", borderRadius: 1, marginBottom: 16, overflow: "hidden" }}>
          <div
            style={{
              height: "100%",
              background: "var(--brass)",
              borderRadius: 1,
              width: `${((completed.size + (activeStage ? 0.5 : 0)) / STAGES.length) * 100}%`,
              transition: "width 400ms cubic-bezier(0.22, 1, 0.36, 1)",
            }}
          />
        </div>
      )}

      {/* Stage detail panel */}
      {inspect && stageReady[inspect] && (
        <div style={{ background: "var(--surface-2)", border: "1px solid var(--line)", borderRadius: 10, padding: 16, marginBottom: 12 }}>
          <div style={{ ...mono, fontSize: "0.6875rem", color: "#746a58", marginBottom: 12 }}>
            Stage {STAGES.findIndex((s) => s.key === inspect) + 1} / {STAGES.length} &mdash;{" "}
            {STAGES.find((s) => s.key === inspect)?.label}
          </div>
          {detail(inspect)}
        </div>
      )}

      {/* Idle hint */}
      {!running && completed.size === 0 && (
        <div style={{ textAlign: "center", padding: "32px 16px", color: "#625a4b", ...mono, fontSize: "0.8125rem" }}>
          Pick a query above, then run the pipeline to watch retrieval work.
          <br />
          <span style={{ fontSize: "0.75rem", color: "#746a58", marginTop: 6, display: "inline-block" }}>
            Any completed stage can be inspected for its intermediate output.
          </span>
        </div>
      )}

      {/* Completed summary */}
      {!running && completed.size === STAGES.length && !frozen && (
        <div style={{ background: "var(--ok-bg)", border: "1px solid rgba(51,100,63,0.20)", borderRadius: 8, padding: "12px 16px" }}>
          <div style={{ ...mono, fontSize: "0.75rem", color: "#33643f", marginBottom: 8 }}>
            Pipeline complete
          </div>
          <div style={{ fontSize: "0.8125rem", color: "#625a4b", lineHeight: 1.7 }}>
            {cited(q.a)}
          </div>
          <div style={{ marginTop: 10, display: "flex", flexWrap: "wrap", gap: 6, ...mono, fontSize: "0.6875rem" }}>
            {q.m.map((ci, i) => (
              <span
                key={i}
                style={{
                  padding: "2px 8px",
                  borderRadius: 4,
                  background: `${CHUNKS[ci].c}18`,
                  border: `1px solid ${CHUNKS[ci].c}33`,
                  color: CHUNKS[ci].c,
                }}
              >
                [{i + 1}] chunk {ci} (d={q.d[i].toFixed(3)})
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
