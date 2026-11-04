"use client";

import React, { useState, useEffect, useCallback } from "react";

// ── Palette ──────────────────────────────────────────────────────────────────
const C = {
  bg: "#fbf8f1",
  text: "#24211c",
  muted: "#746a58",
  border: "rgba(36,33,28,0.06)",
  accent: "#af925d",
  green: "#33643f",
  amber: "#96692b",
  rose: "#9a3f36",
  cyan: "#8c7444",
  purple: "#6d5833",
  sky: "#4b4438",
} as const;

// ── Seeded random ────────────────────────────────────────────────────────────
function seededRandom(seed: number) {
  let s = seed;
  return () => { s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
}

// ── Types ────────────────────────────────────────────────────────────────────
type TabKey = "congress" | "hollywood" | "custom";
type Emotion = "calm" | "excited" | "concerned" | "optimistic";
type CommStyle = "Formal" | "Casual" | "Analytical";

interface BigFive {
  openness: number;
  conscientiousness: number;
  extraversion: number;
  agreeableness: number;
  neuroticism: number;
}

interface Agent {
  name: string;
  color: string;
  traits: BigFive;
  emotion: Emotion;
  style: CommStyle;
  quote: string;
}

const TRAIT_KEYS: (keyof BigFive)[] = [
  "openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism",
];
const TRAIT_SHORT = ["O", "C", "E", "A", "N"];
const TRAIT_LABELS = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"];
const EMOTION_COLORS: Record<Emotion, string> = {
  calm: "#625a4b", excited: "#6d5833", concerned: "#7f322b", optimistic: "#33643f",
};

// ── Personality sets ─────────────────────────────────────────────────────────
const rng = seededRandom(7749);
const r = (lo: number, hi: number) => Math.round(lo + rng() * (hi - lo));

const CONGRESS: Agent[] = [
  { name: "Sen. Johnson", color: "#24211c",
    traits: { openness: r(30,50), conscientiousness: r(70,90), extraversion: r(50,70), agreeableness: r(40,60), neuroticism: r(20,40) },
    emotion: "calm", style: "Formal",
    quote: "We must consider the long-term fiscal implications before proceeding." },
  { name: "Rep. Vasquez", color: "#4b4438",
    traits: { openness: r(60,80), conscientiousness: r(50,70), extraversion: r(70,90), agreeableness: r(60,80), neuroticism: r(30,50) },
    emotion: "optimistic", style: "Casual",
    quote: "This is exactly the kind of bold move our constituents need!" },
  { name: "Sen. Park", color: "#6d5833",
    traits: { openness: r(70,90), conscientiousness: r(60,80), extraversion: r(30,50), agreeableness: r(50,70), neuroticism: r(40,60) },
    emotion: "concerned", style: "Analytical",
    quote: "The data suggests a 73% probability of unintended consequences." },
  { name: "Rep. Clarke", color: "#746a58",
    traits: { openness: r(40,60), conscientiousness: r(80,95), extraversion: r(60,80), agreeableness: r(30,50), neuroticism: r(50,70) },
    emotion: "excited", style: "Formal",
    quote: "I move to table this amendment pending a full committee review." },
];

const HOLLYWOOD: Agent[] = [
  { name: "Morgan Freeman", color: "#24211c",
    traits: { openness: r(75,90), conscientiousness: r(70,85), extraversion: r(50,65), agreeableness: r(80,95), neuroticism: r(10,25) },
    emotion: "calm", style: "Formal",
    quote: "Every story has its own wisdom, if you listen closely enough." },
  { name: "Zendaya", color: "#4b4438",
    traits: { openness: r(80,95), conscientiousness: r(65,80), extraversion: r(60,80), agreeableness: r(70,85), neuroticism: r(25,40) },
    emotion: "optimistic", style: "Casual",
    quote: "I think we should just go for it and see what happens!" },
  { name: "Keanu Reeves", color: "#6d5833",
    traits: { openness: r(70,85), conscientiousness: r(55,70), extraversion: r(30,45), agreeableness: r(85,98), neuroticism: r(15,30) },
    emotion: "calm", style: "Casual",
    quote: "Whoa. That is... actually a really thoughtful approach." },
  { name: "Meryl Streep", color: "#746a58",
    traits: { openness: r(85,98), conscientiousness: r(80,95), extraversion: r(55,70), agreeableness: r(60,75), neuroticism: r(35,50) },
    emotion: "concerned", style: "Analytical",
    quote: "We need to examine every angle before committing to this." },
];

const CUSTOM_DEFAULT: Agent[] = [
  { name: "Agent Alpha", color: "#24211c",
    traits: { openness: 50, conscientiousness: 50, extraversion: 50, agreeableness: 50, neuroticism: 50 },
    emotion: "calm", style: "Formal",
    quote: "Balanced perspective, awaiting your configuration." },
  { name: "Agent Beta", color: "#4b4438",
    traits: { openness: 70, conscientiousness: 30, extraversion: 80, agreeableness: 60, neuroticism: 20 },
    emotion: "excited", style: "Casual",
    quote: "Ready to shake things up with some fresh ideas!" },
  { name: "Agent Gamma", color: "#6d5833",
    traits: { openness: 30, conscientiousness: 90, extraversion: 40, agreeableness: 40, neuroticism: 70 },
    emotion: "concerned", style: "Analytical",
    quote: "Proceeding with caution based on risk assessment." },
  { name: "Agent Delta", color: "#746a58",
    traits: { openness: 85, conscientiousness: 60, extraversion: 60, agreeableness: 80, neuroticism: 30 },
    emotion: "optimistic", style: "Formal",
    quote: "I see great potential in collaborative solutions here." },
];

const SAMPLE_QUESTION = "Should we adopt a fully autonomous AI governance model?";

// ── Derived personality functions ────────────────────────────────────────────
function deriveEmotion(t: BigFive): Emotion {
  if (t.neuroticism > 65) return "concerned";
  if (t.extraversion > 70 && t.openness > 60) return "excited";
  if (t.agreeableness > 70 && t.openness > 60) return "optimistic";
  return "calm";
}

function deriveStyle(t: BigFive): CommStyle {
  if (t.conscientiousness > 70) return "Formal";
  if (t.extraversion > 65 && t.openness > 60) return "Casual";
  return "Analytical";
}

function voteWeight(t: BigFive): number {
  const agree = t.agreeableness / 100 * 0.3;
  const consc = t.conscientiousness / 150;
  const neuro = t.neuroticism / 200;
  return Math.max(0.3, Math.min(1.0, 0.5 + agree + consc - neuro));
}

function voteStance(t: BigFive, em: Emotion): { label: string; value: number } {
  let base = (t.openness * 0.4 + t.agreeableness * 0.3 - t.neuroticism * 0.3) / 100;
  if (em === "optimistic") base += 0.15;
  if (em === "concerned") base -= 0.2;
  if (em === "excited") base += 0.1;
  const v = Math.max(0, Math.min(1, base * 0.5 + 0.5));
  if (v > 0.6) return { label: "For", value: v };
  if (v < 0.4) return { label: "Against", value: v };
  return { label: "Abstain", value: v };
}

function emotionModifier(em: Emotion): string {
  return em === "optimistic" ? "+0.15" : em === "excited" ? "+0.10"
    : em === "concerned" ? "-0.20" : "+0.00";
}

const stanceColor = (l: string) =>
  l === "For" ? C.green : l === "Against" ? C.rose : C.amber;

// ── SVG Radar chart ──────────────────────────────────────────────────────────
function RadarChart({ traits, color, size = 90 }: { traits: BigFive; color: string; size?: number }) {
  const cx = size / 2;
  const cy = size / 2;
  const radius = size * 0.32;
  const values = TRAIT_KEYS.map((k) => traits[k] / 100);
  const angles = TRAIT_KEYS.map((_, i) => (2 * Math.PI * i) / 5);

  const polarToXY = (angle: number, r: number) => ({
    x: cx + r * Math.cos(angle - Math.PI / 2),
    y: cy + r * Math.sin(angle - Math.PI / 2),
  });

  const ringScales = [0.25, 0.5, 0.75, 1.0];
  const dataPts = angles.map((a, i) => polarToXY(a, radius * values[i]));
  const axisPts = angles.map((a) => polarToXY(a, radius));
  const labelPts = angles.map((a) => polarToXY(a, radius + 13));

  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
      {ringScales.map((s, i) => (
        <polygon key={i}
          points={angles.map((a) => { const p = polarToXY(a, radius * s); return `${p.x},${p.y}`; }).join(" ")}
          fill="none" stroke="rgba(36,33,28,0.05)" strokeWidth={0.5} />
      ))}
      {axisPts.map((p, i) => (
        <line key={i} x1={cx} y1={cy} x2={p.x} y2={p.y}
          stroke="rgba(36,33,28,0.05)" strokeWidth={0.5} />
      ))}
      <polygon
        points={dataPts.map((p) => `${p.x},${p.y}`).join(" ")}
        fill={`${color}20`} stroke={color} strokeWidth={1.5}
      />
      {dataPts.map((p, i) => (
        <circle key={i} cx={p.x} cy={p.y} r={2.5} fill={color} />
      ))}
      {labelPts.map((p, i) => (
        <text key={i} x={p.x} y={p.y} textAnchor="middle" dominantBaseline="middle"
          fill={C.muted} fontSize={10} fontFamily="var(--font-mono), ui-monospace, monospace">{TRAIT_SHORT[i]}</text>
      ))}
    </svg>
  );
}

// ── Main component ───────────────────────────────────────────────────────────
export default function PersonalityWidget() {
  const [mounted, setMounted] = useState(false);
  const [tab, setTab] = useState<TabKey>("congress");
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null);
  const [showVoting, setShowVoting] = useState(false);
  const [voteAnim, setVoteAnim] = useState(0);

  const [congressAgents, setCongressAgents] = useState<Agent[]>(CONGRESS);
  const [hollywoodAgents, setHollywoodAgents] = useState<Agent[]>(HOLLYWOOD);
  const [customAgents, setCustomAgents] = useState<Agent[]>(CUSTOM_DEFAULT);

  useEffect(() => { setMounted(true); }, []);

  const agents = tab === "congress"
    ? congressAgents : tab === "hollywood"
    ? hollywoodAgents : customAgents;

  const setAgents = useCallback(
    (fn: (prev: Agent[]) => Agent[]) => {
      if (tab === "congress") setCongressAgents(fn);
      else if (tab === "hollywood") setHollywoodAgents(fn);
      else setCustomAgents(fn);
    },
    [tab],
  );

  const updateTrait = useCallback(
    (agentIdx: number, key: keyof BigFive, value: number) => {
      setAgents((prev) => {
        const next = [...prev];
        const a = { ...next[agentIdx], traits: { ...next[agentIdx].traits, [key]: value } };
        a.emotion = deriveEmotion(a.traits);
        a.style = deriveStyle(a.traits);
        next[agentIdx] = a;
        return next;
      });
    },
    [setAgents],
  );

  const runVote = useCallback(() => {
    setShowVoting(true);
    setVoteAnim(0);
    let frame = 0;
    const id = setInterval(() => {
      frame++;
      setVoteAnim(Math.min(frame / 30, 1));
      if (frame >= 30) clearInterval(id);
    }, 50);
  }, []);

  const handleTab = useCallback((t: TabKey) => {
    setTab(t);
    setExpandedIdx(null);
    setShowVoting(false);
    setVoteAnim(0);
  }, []);

  if (!mounted) {
    return (
      <div className="widget-container">
        <div className="widget-label">Personality</div>
        <div style={{ height: 400 }} />
      </div>
    );
  }

  return (
    <div className="widget-container">
      <div className="widget-label">Personality</div>

      {/* ── Tab bar ───────────────────────────────────────────────────── */}
      <div style={{ display: "flex", gap: 6, marginBottom: 16 }}>
        {(["congress", "hollywood", "custom"] as TabKey[]).map((t) => (
          <button
            key={t}
            className={`btn-mono${tab === t ? " active" : ""}`}
            onClick={() => handleTab(t)}
            style={{ textTransform: "capitalize" }}
          >
            {t === "congress" ? "Congress" : t === "hollywood" ? "Hollywood" : "Custom"}
          </button>
        ))}
      </div>

      {/* ── Agent cards grid ──────────────────────────────────────────── */}
      <div style={{
        display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 16,
      }}>
        {agents.map((agent, idx) => {
          const expanded = expandedIdx === idx;
          const stance = voteStance(agent.traits, agent.emotion);
          const weight = voteWeight(agent.traits);

          return (
            <div
              key={`${tab}-${idx}`}
              onClick={() => setExpandedIdx(expanded ? null : idx)}
              style={{
                background: expanded ? "var(--surface-2)" : "var(--surface)",
                border: `1px solid ${expanded ? "var(--line-strong)" : C.border}`,
                borderRadius: 10,
                padding: expanded ? 16 : 12,
                cursor: "pointer",
                transition: "background-color 140ms cubic-bezier(0.22, 1, 0.36, 1), border-color 140ms cubic-bezier(0.22, 1, 0.36, 1)",
                gridColumn: expanded ? "1 / -1" : "auto",
              }}
            >
              {/* Header row */}
              <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
                <div style={{
                  width: 10, height: 10, borderRadius: "50%",
                  background: agent.color, flexShrink: 0,
                }} />
                <span style={{
                  color: C.text, fontSize: 13, fontFamily: "var(--font-mono), ui-monospace, monospace", fontWeight: 500,
                }}>
                  {agent.name}
                </span>
                <span style={{
                  marginLeft: "auto", fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace",
                  padding: "2px 6px", borderRadius: 4,
                  background: "var(--surface-2)", color: "#625a4b",
                  border: "1px solid var(--line)",
                }}>
                  {agent.style}
                </span>
              </div>

              {/* Radar chart + info column */}
              <div style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
                <div style={{ flexShrink: 0 }}>
                  <RadarChart traits={agent.traits} color={agent.color} size={expanded ? 128 : 96} />
                </div>
                <div style={{ flex: 1, minWidth: 0 }}>
                  {/* Emotional state */}
                  <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 6 }}>
                    <div style={{
                      width: 7, height: 7, borderRadius: "50%",
                      background: EMOTION_COLORS[agent.emotion],
                    }} />
                    <span style={{
                      fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace",
                      color: EMOTION_COLORS[agent.emotion],
                      textTransform: "capitalize",
                    }}>
                      {agent.emotion}
                    </span>
                  </div>
                  {/* Quote */}
                  <div style={{
                    fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", color: C.muted,
                    lineHeight: 1.45,
                  }}>
                    &ldquo;{agent.quote}&rdquo;
                  </div>
                  {/* Inline vote badge when voting active */}
                  {showVoting && (
                    <div style={{
                      marginTop: 6, display: "flex", alignItems: "center", gap: 6,
                      opacity: voteAnim, transition: "opacity 0.3s ease",
                    }}>
                      <span style={{
                        fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace",
                        color: stanceColor(stance.label), fontWeight: 500,
                      }}>
                        {stance.label}
                      </span>
                      <span style={{ fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", color: C.muted }}>
                        w={weight.toFixed(2)}
                      </span>
                    </div>
                  )}
                </div>
              </div>

              {/* ── Expanded: Big Five sliders ───────────────────────── */}
              {expanded && (
                <div
                  style={{ marginTop: 12, paddingTop: 10, borderTop: `1px solid ${C.border}` }}
                  onClick={(e) => e.stopPropagation()}
                >
                  <div style={{
                    fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", color: C.muted, marginBottom: 8,
                  }}>
                    Adjust Big Five Traits
                  </div>
                  {TRAIT_KEYS.map((key, ti) => (
                    <div key={key} style={{
                      display: "flex", alignItems: "center", gap: 8, marginBottom: 6,
                    }}>
                      <span style={{
                        width: 110, fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", color: C.text,
                      }}>
                        {TRAIT_LABELS[ti]}
                      </span>
                      <input
                        type="range" min={0} max={100}
                        value={agent.traits[key]}
                        onChange={(e) => updateTrait(idx, key, parseInt(e.target.value, 10))}
                        style={{ flex: 1, accentColor: agent.color, height: 4, cursor: "pointer" }}
                      />
                      <span style={{
                        width: 28, textAlign: "right", fontSize: 11,
                        fontFamily: "var(--font-mono), ui-monospace, monospace", color: agent.color,
                      }}>
                        {agent.traits[key]}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div style={{ marginTop: 12, marginBottom: 16, fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", color: C.muted, lineHeight: 1.6 }}>
        O openness · C conscientiousness · E extraversion · A agreeableness · N neuroticism
      </div>

      {/* ── Voting section ────────────────────────────────────────────── */}
      <div style={{
        background: "rgba(36,33,28,0.02)",
        border: `1px solid ${C.border}`, borderRadius: 10, padding: 14,
      }}>
        <div style={{
          fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", color: C.muted,
          marginBottom: 6,
        }}>
          Sample Question
        </div>
        <div style={{
          fontSize: 13, fontFamily: "var(--font-mono), ui-monospace, monospace", color: C.text,
          marginBottom: 14, lineHeight: 1.4,
        }}>
          &ldquo;{SAMPLE_QUESTION}&rdquo;
        </div>

        <button
          className="btn-mono"
          onClick={runVote}
          style={{ marginBottom: 14 }}
        >
          {showVoting ? "Re-run vote" : "Run vote"}
        </button>

        {/* Vote result rows */}
        {showVoting && (
          <div>
            {agents.map((agent, idx) => {
              const stance = voteStance(agent.traits, agent.emotion);
              const weight = voteWeight(agent.traits);
              const barWidth = Math.max(5, stance.value * 100 * voteAnim);

              return (
                <div key={`vote-${tab}-${idx}`} style={{
                  display: "flex", alignItems: "center", gap: 8, marginBottom: 8,
                  opacity: Math.min(voteAnim * 2 - idx * 0.2, 1),
                  transition: "opacity 0.3s ease",
                }}>
                  <span style={{
                    width: 100, fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", color: agent.color,
                    overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap",
                  }}>
                    {agent.name}
                  </span>
                  <div style={{
                    flex: 1, height: 8, background: "rgba(36,33,28,0.035)",
                    borderRadius: 4, overflow: "hidden",
                  }}>
                    <div style={{
                      height: "100%", width: `${barWidth}%`,
                      background: stanceColor(stance.label),
                      borderRadius: 4, opacity: 0.85, transition: "width 400ms cubic-bezier(0.22, 1, 0.36, 1)",
                    }} />
                  </div>
                  <span style={{
                    width: 50, fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", fontWeight: 500,
                    color: stanceColor(stance.label), textAlign: "center",
                  }}>
                    {stance.label}
                  </span>
                  <span style={{
                    fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", padding: "1px 5px", borderRadius: 3,
                    background: "var(--surface-2)",
                    color: "#746a58", whiteSpace: "nowrap",
                  }}>
                    {emotionModifier(agent.emotion)}
                  </span>
                  <span style={{
                    fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace", color: C.muted,
                    width: 40, textAlign: "right",
                  }}>
                    x{weight.toFixed(2)}
                  </span>
                </div>
              );
            })}

            {/* Consensus result banner */}
            {voteAnim >= 1 && (
              <div style={{
                marginTop: 10, padding: "8px 12px",
                background: "var(--ok-bg)", border: "1px solid rgba(51,100,63,0.20)",
                borderRadius: 8, fontSize: 12, fontFamily: "var(--font-mono), ui-monospace, monospace", color: "#33643f",
                display: "flex", justifyContent: "space-between", alignItems: "center",
              }}>
                <span>
                  {(() => {
                    let forW = 0, againstW = 0, abstainW = 0;
                    agents.forEach((a) => {
                      const s = voteStance(a.traits, a.emotion);
                      const w = voteWeight(a.traits);
                      if (s.label === "For") forW += w;
                      else if (s.label === "Against") againstW += w;
                      else abstainW += w;
                    });
                    const total = forW + againstW + abstainW;
                    const winner = forW >= againstW && forW >= abstainW
                      ? "For" : againstW >= forW && againstW >= abstainW
                      ? "Against" : "Abstain";
                    const pct = (winner === "For" ? forW : winner === "Against" ? againstW : abstainW) / total;
                    return `Consensus: ${winner} (${(pct * 100).toFixed(0)}% weighted)`;
                  })()}
                </span>
                <span style={{ color: C.muted, fontSize: 9 }}>personality-weighted vote</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* ── Footer hint ───────────────────────────────────────────────── */}
      <div style={{
        marginTop: 12, fontSize: 11, fontFamily: "var(--font-mono), ui-monospace, monospace",
        color: C.muted, lineHeight: 1.5,
      }}>
        Click an agent card to expand and adjust Big Five traits. Personality shapes emotional
        state, communication style, and vote weight. Agreeable agents compromise more; neurotic
        agents vote more cautiously.
      </div>
    </div>
  );
}
