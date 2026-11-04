"use client";

import React, { useState, useEffect, useCallback, useRef } from "react";

/* ------------------------------------------------------------------ */
/*  Types                                                             */
/* ------------------------------------------------------------------ */

type CircuitState = "closed" | "open" | "half-open";
type HealthStatus = "healthy" | "slow" | "failed";
type DegradationLevel = "full" | "simplified" | "single";

interface ModelState {
  name: string;
  status: HealthStatus;
  circuit: CircuitState;
  responseTime: number; // ms
  timeoutThreshold: number; // ms — EMA-adjusted
  failures: number;
  vram: number; // MB
}

const MODEL_NAMES = ["phi3", "mistral", "llama3", "qwen", "deepseek"] as const;

const INITIAL_MODELS: ModelState[] = MODEL_NAMES.map((name, i) => ({
  name,
  status: "healthy",
  circuit: "closed",
  responseTime: 120 + i * 30,
  timeoutThreshold: 500,
  failures: 0,
  vram: 1200 + i * 400,
}));

const TOTAL_VRAM = 24_000; // 24 GB
const ACCENT = "#8c7444";

/* ------------------------------------------------------------------ */
/*  Helpers                                                           */
/* ------------------------------------------------------------------ */

function statusColor(s: HealthStatus) {
  if (s === "healthy") return "#33643f";
  if (s === "slow") return "#96692b";
  return "#9a3f36";
}

function circuitBadgeColor(c: CircuitState) {
  if (c === "closed") return "#33643f";
  if (c === "open") return "#9a3f36";
  return "#96692b";
}

function degradationColor(d: DegradationLevel) {
  if (d === "full") return "#33643f";
  if (d === "simplified") return "#96692b";
  return "#9a3f36";
}

function degradationLabel(d: DegradationLevel) {
  if (d === "full") return "Full (5 models)";
  if (d === "simplified") return "Simplified (3 models)";
  return "Single (1 model)";
}

/* ------------------------------------------------------------------ */
/*  Component                                                         */
/* ------------------------------------------------------------------ */

export default function CircuitBreakerWidget() {
  const [mounted, setMounted] = useState(false);
  const [models, setModels] = useState<ModelState[]>(INITIAL_MODELS);
  const [degradation, setDegradation] = useState<DegradationLevel>("full");
  const [eventLog, setEventLog] = useState<string[]>([]);
  const [routingAnim, setRoutingAnim] = useState<string | null>(null);
  const tickRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    setMounted(true);
    return () => {
      if (tickRef.current) clearInterval(tickRef.current);
    };
  }, []);

  /* Live response-time jitter */
  useEffect(() => {
    if (!mounted) return;
    tickRef.current = setInterval(() => {
      setModels((prev) =>
        prev.map((m) => {
          if (m.status === "failed") return m;
          const jitter = (Math.random() - 0.5) * 40;
          const base = m.status === "slow" ? 420 : 140;
          const next = Math.max(50, Math.min(600, base + jitter));
          return { ...m, responseTime: Math.round(next) };
        })
      );
    }, 800);
    return () => {
      if (tickRef.current) clearInterval(tickRef.current);
    };
  }, [mounted]);

  /* Derive degradation level from active model count */
  useEffect(() => {
    const active = models.filter((m) => m.circuit !== "open").length;
    if (active >= 4) setDegradation("full");
    else if (active >= 2) setDegradation("simplified");
    else setDegradation("single");
  }, [models]);

  const log = useCallback((msg: string) => {
    setEventLog((prev) => [msg, ...prev].slice(0, 12));
  }, []);

  /* ---- Actions ---- */

  const simulateFailure = useCallback(() => {
    setModels((prev) => {
      const healthy = prev.filter((m) => m.status !== "failed");
      if (healthy.length === 0) return prev;
      const pick = healthy[Math.floor(Math.random() * healthy.length)];
      setRoutingAnim(pick.name);
      setTimeout(() => setRoutingAnim(null), 1500);
      log(`Circuit OPEN on ${pick.name} -- routing around`);
      return prev.map((m) =>
        m.name === pick.name
          ? { ...m, status: "failed" as HealthStatus, circuit: "open" as CircuitState, failures: m.failures + 1, responseTime: 0 }
          : m
      );
    });
  }, [log]);

  const simulateSlow = useCallback(() => {
    setModels((prev) => {
      const candidates = prev.filter((m) => m.status === "healthy");
      if (candidates.length === 0) return prev;
      const pick = candidates[Math.floor(Math.random() * candidates.length)];
      const newTimeout = Math.round(pick.timeoutThreshold * 1.35);
      log(`${pick.name} latency spike -- timeout EMA adjusted to ${newTimeout}ms`);
      return prev.map((m) =>
        m.name === pick.name
          ? { ...m, status: "slow" as HealthStatus, responseTime: 420, timeoutThreshold: newTimeout }
          : m
      );
    });
  }, [log]);

  const recovery = useCallback(() => {
    setModels((prev) => {
      const broken = prev.filter((m) => m.circuit === "open");
      if (broken.length === 0) {
        /* Try recovering slow models */
        const slow = prev.filter((m) => m.status === "slow");
        if (slow.length === 0) return prev;
        const pick = slow[0];
        log(`${pick.name} recovered -- circuit closed, timeout normalized`);
        return prev.map((m) =>
          m.name === pick.name
            ? { ...m, status: "healthy" as HealthStatus, timeoutThreshold: 500, responseTime: 150 }
            : m
        );
      }
      const pick = broken[0];
      /* First press: half-open */
      if (pick.circuit === "open") {
        log(`${pick.name} entering HALF-OPEN -- probing...`);
        return prev.map((m) =>
          m.name === pick.name
            ? { ...m, circuit: "half-open" as CircuitState, status: "slow" as HealthStatus, responseTime: 300 }
            : m
        );
      }
      return prev;
    });

    /* Delayed full close */
    setTimeout(() => {
      setModels((prev) => {
        const halfOpen = prev.filter((m) => m.circuit === "half-open");
        if (halfOpen.length === 0) return prev;
        const pick = halfOpen[0];
        log(`${pick.name} probe succeeded -- circuit CLOSED`);
        return prev.map((m) =>
          m.name === pick.name
            ? { ...m, circuit: "closed" as CircuitState, status: "healthy" as HealthStatus, responseTime: 150, timeoutThreshold: 500 }
            : m
        );
      });
    }, 1200);
  }, [log]);

  const resetAll = useCallback(() => {
    setModels(INITIAL_MODELS.map((m) => ({ ...m })));
    setEventLog([]);
    setRoutingAnim(null);
    log("All models reset to healthy");
  }, [log]);

  /* ---- Derived values ---- */
  const totalVram = models.reduce((sum, m) => (m.circuit !== "open" ? sum + m.vram : sum), 0);
  const vramPct = Math.min(100, Math.round((totalVram / TOTAL_VRAM) * 100));
  const totalFailures = models.reduce((sum, m) => sum + m.failures, 0);

  if (!mounted) return null;

  /* ================================================================ */
  /*  Render                                                          */
  /* ================================================================ */

  return (
    <div className="widget-container">
      <div className="widget-label">Resilience</div>

      {/* ---- Header Stats ---- */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "1.25rem", flexWrap: "wrap", gap: "0.75rem" }}>
        <div style={{ display: "flex", gap: "1.5rem", alignItems: "center", flexWrap: "wrap" }}>
          {/* Degradation mode */}
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <span style={{ fontSize: "0.75rem", color: "#746a58", fontFamily: "var(--font-mono), ui-monospace, monospace", letterSpacing: "0" }}>Mode</span>
            <span
              style={{
                fontSize: "0.78rem",
                fontFamily: "var(--font-mono), ui-monospace, monospace",
                fontWeight: 500,
                color: degradationColor(degradation),
                padding: "4px 10px",
                borderRadius: 4,
                border: "1px solid var(--line)",
                background: "var(--surface-2)",
                transition: "color 140ms cubic-bezier(0.22, 1, 0.36, 1)",
              }}
            >
              {degradationLabel(degradation)}
            </span>
          </div>
          {/* Failure count */}
          <div style={{ display: "flex", alignItems: "center", gap: "0.4rem" }}>
            <span style={{ fontSize: "0.75rem", color: "#746a58", fontFamily: "var(--font-mono), ui-monospace, monospace", letterSpacing: "0" }}>Failures</span>
            <span style={{ fontSize: "0.85rem", fontFamily: "var(--font-mono), ui-monospace, monospace", fontWeight: 500, color: totalFailures > 0 ? "#9a3f36" : "#33643f" }}>{totalFailures}</span>
          </div>
        </div>

        {/* Controls */}
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button className="btn-mono" onClick={simulateFailure}>Fail a model</button>
          <button className="btn-mono" onClick={simulateSlow}>Slow a model</button>
          <button className="btn-mono" onClick={recovery} style={{ color: "#6d5833" }}>Recover</button>
          <button className="btn-mono" onClick={resetAll}>Reset</button>
        </div>
      </div>

      {/* ---- Model Cards ---- */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(5, 1fr)",
          gap: "0.65rem",
          marginBottom: "1.25rem",
        }}
      >
        {models.map((m) => (
          <ModelCard key={m.name} model={m} isRouting={routingAnim === m.name} />
        ))}
      </div>

      {/* ---- Routing animation overlay text ---- */}
      {routingAnim && (
        <div
          style={{
            textAlign: "center",
            fontSize: "0.75rem",
            fontFamily: "var(--font-mono), ui-monospace, monospace",
            color: "#6d5833",
            marginBottom: 12,
          }}
        >
          Routing traffic around <span style={{ color: "#9a3f36", fontWeight: 500 }}>{routingAnim}</span> &rarr; remaining healthy models
        </div>
      )}

      {/* ---- VRAM Bar ---- */}
      <div style={{ marginBottom: "1rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.35rem" }}>
          <span style={{ fontSize: "0.7rem", fontFamily: "var(--font-mono), ui-monospace, monospace", color: "#746a58", letterSpacing: "0" }}>
            GPU VRAM utilization
          </span>
          <span style={{ fontSize: "0.75rem", fontFamily: "var(--font-mono), ui-monospace, monospace", color: vramPct > 85 ? "#9a3f36" : vramPct > 60 ? "#96692b" : "#33643f" }}>
            {totalVram.toLocaleString()} / {TOTAL_VRAM.toLocaleString()} MB ({vramPct}%)
          </span>
        </div>
        <div style={{ height: 8, borderRadius: 4, background: "rgba(36,33,28,0.05)", overflow: "hidden" }}>
          <div
            style={{
              height: "100%",
              width: `${vramPct}%`,
              borderRadius: 4,
              background: vramPct > 85 ? "#9a3f36" : vramPct > 60 ? "#96692b" : "#6d5833",
              transition: "width 400ms cubic-bezier(0.22, 1, 0.36, 1), background-color 400ms cubic-bezier(0.22, 1, 0.36, 1)",
            }}
          />
        </div>
        <div style={{ display: "flex", justifyContent: "space-between", marginTop: "0.25rem" }}>
          {models.map((m) => (
            <span
              key={m.name}
              style={{
                fontSize: "0.6875rem",
                fontFamily: "var(--font-mono), ui-monospace, monospace",
                color: m.circuit === "open" ? "var(--line-strong)" : "var(--ink-3)",
                textDecoration: m.circuit === "open" ? "line-through" : "none",
              }}
            >
              {m.name} {m.circuit === "open" ? "—" : `${m.vram} MB`}
            </span>
          ))}
        </div>
      </div>

      {/* ---- Event Log ---- */}
      <div
        style={{
          background: "var(--surface-2)",
          borderRadius: 8,
          border: "1px solid var(--line)",
          padding: "10px 12px",
          maxHeight: 120,
          overflowY: "auto",
          fontFamily: "var(--font-mono), ui-monospace, monospace",
          fontSize: "0.75rem",
          lineHeight: 1.7,
          color: "#625a4b",
        }}
        className="scrollbar-hide"
      >
        {eventLog.length === 0 ? (
          <span style={{ color: "#746a58" }}>No events yet. Use the controls above.</span>
        ) : (
          eventLog.map((entry, i) => (
            <div key={`${entry}-${i}`} style={{ opacity: Math.max(0.55, 1 - i * 0.05) }}>
              <span style={{ color: "#6d5833", marginRight: 8 }}>·</span>
              {entry}
            </div>
          ))
        )}
      </div>
    </div>
  );
}

/* ================================================================== */
/*  ModelCard                                                         */
/* ================================================================== */

function ModelCard({ model: m, isRouting }: { model: ModelState; isRouting: boolean }) {
  const isFailed = m.status === "failed";
  const barPct = isFailed ? 0 : Math.min(100, (m.responseTime / 600) * 100);
  const thresholdPct = Math.min(100, (m.timeoutThreshold / 600) * 100);

  return (
    <div
      style={{
        background: isFailed ? "var(--alert-bg)" : "var(--surface)",
        border: `1px solid ${isFailed || isRouting ? "rgba(127,50,43,0.25)" : "var(--line)"}`,
        borderRadius: 8,
        padding: "12px 10px",
        display: "flex",
        flexDirection: "column",
        gap: 8,
        transition: "border-color 140ms cubic-bezier(0.22, 1, 0.36, 1), background-color 140ms cubic-bezier(0.22, 1, 0.36, 1)",
        position: "relative",
        overflow: "hidden",
      }}
    >
      {/* Skipped-route overlay */}
      {isRouting && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            background: "rgba(127,50,43,0.07)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 2,
            borderRadius: 8,
          }}
        >
          <span style={{ fontSize: "0.8125rem", color: "#7f322b", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>Routed around</span>
        </div>
      )}

      {/* Header row */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
          {/* Status dot */}
          <span
            style={{
              width: 7,
              height: 7,
              borderRadius: "50%",
              background: statusColor(m.status),
              display: "inline-block",
              transition: "background-color 140ms cubic-bezier(0.22, 1, 0.36, 1)",
            }}
          />
          <span
            style={{
              fontSize: "0.78rem",
              fontFamily: "var(--font-mono), ui-monospace, monospace",
              fontWeight: 500,
              color: isFailed ? "var(--ink-3)" : "var(--ink)",
              textDecoration: isFailed ? "line-through" : "none",
            }}
          >
            {m.name}
          </span>
        </div>
        {/* Circuit badge */}
        <span
          style={{
            fontSize: "0.6875rem",
            fontFamily: "var(--font-mono), ui-monospace, monospace",
            padding: "2px 6px",
            borderRadius: 4,
            color: circuitBadgeColor(m.circuit),
            border: "1px solid var(--line)",
            background: "var(--surface-2)",
          }}
        >
          {m.circuit === "half-open" ? "Half" : m.circuit === "closed" ? "Closed" : "Open"}
        </span>
      </div>

      {/* Response time + threshold bar */}
      <div style={{ position: "relative", height: 18 }}>
        {/* Track */}
        <div style={{ position: "absolute", top: 7, left: 0, right: 0, height: 4, borderRadius: 2, background: "rgba(36,33,28,0.05)" }} />
        {/* Response time fill */}
        <div
          style={{
            position: "absolute",
            top: 7,
            left: 0,
            width: `${barPct}%`,
            height: 4,
            borderRadius: 2,
            background: statusColor(m.status),
            transition: "width 400ms cubic-bezier(0.22, 1, 0.36, 1), background-color 400ms cubic-bezier(0.22, 1, 0.36, 1)",
          }}
        />
        {/* Timeout threshold line */}
        <div
          style={{
            position: "absolute",
            top: 3,
            left: `${thresholdPct}%`,
            width: 1,
            height: 12,
            background: "var(--ink-3)",
            transition: "left 400ms cubic-bezier(0.22, 1, 0.36, 1)",
          }}
        />
      </div>

      {/* Latency value */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
        <span style={{ fontSize: "0.6875rem", color: "#746a58", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>Latency</span>
        <span
          style={{
            fontSize: "0.82rem",
            fontFamily: "var(--font-mono), ui-monospace, monospace",
            fontWeight: 500,
            color: isFailed ? "var(--ink-3)" : statusColor(m.status),
            transition: "color 140ms cubic-bezier(0.22, 1, 0.36, 1)",
          }}
        >
          {isFailed ? "—" : `${m.responseTime} ms`}
        </span>
      </div>

      {/* Failure count */}
      {m.failures > 0 && (
        <div style={{ fontSize: "0.6875rem", fontFamily: "var(--font-mono), ui-monospace, monospace", color: "#7f322b", textAlign: "right" }}>
          {m.failures} failure{m.failures > 1 ? "s" : ""}
        </div>
      )}
    </div>
  );
}
