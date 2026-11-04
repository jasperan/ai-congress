# Design system — the chamber

The single source of truth is `frontend/src/styles/app.css` (tokens + component
classes) and `frontend/tailwind.config.js` (ramps and radii). Nothing in a
component defines a colour, a radius or a shadow of its own.

## Direction

- **Product.** A local council of LLMs that debates a question and returns a
  weighted verdict, for people who want to see how the ensemble decided.
- **Character.** Deliberate, procedural, a little ceremonial.
- **World.** A marble chamber with parchment records and brass fittings.
- **Moments.** (1) The division tally: each model a seated row with its weight
  and its vote. (2) The debate transcript as a bound record with numbered rounds.
- **Signature.** A seated row: one small vertical bar per seat, filled when that
  member has voted. It repeats in the header, the tally and the control room.

## Colour

One warm neutral ramp plus one brass accent. Status colours appear on state only.

| Role | Light | Dark | CSS var |
| --- | --- | --- | --- |
| Page | `#f7f4ec` | `#171511` | `--bg` |
| Surface (panel) | `#fffdf8` | `#24211c` | `--surface` |
| Surface 2 (inset) | `#f0ebdf` | `#2b271f` | `--surface-2` |
| Surface 3 (track) | `#e7e0d1` | `#332e26` | `--surface-3` |
| Ink | `#24211c` | `#f7f4ec` | `--ink` |
| Ink 2 (secondary) | `#625a4b` | `#c9bfa9` | `--ink-2` |
| Ink 3 (muted) | `#7d7361` | `#a89c83` | `--ink-3` |
| Line | `#e0d8c7` | `#3a342b` | `--line` |
| Line strong | `#c9bfa9` | `#4b4438` | `--line-strong` |
| Brass | `#af925d` | `#c3a874` | `--brass` |
| Brass text | `#6d5833` | `#d3bf95` | `--brass-deep` |

Semantic: `--ok`, `--warn`, `--alert` with matching `-bg` tints, exposed as
`.state-ok`, `.state-warn`, `.state-alert`, `.state-brass`. Never used for
chrome, never as a gradient.

Utilities `.bg-page`, `.bg-surface`, `.bg-surface-2`, `.bg-surface-3`,
`.bg-ink`, `.bg-brass`, `.text-ink`, `.text-ink-2`, `.text-ink-3`, `.text-brass`,
`.border-line`, `.border-line-strong`, `.border-brass`, `.border-warn` read the
variables, so a component states a role and dark mode arrives without a
`dark:` variant. Do not add `dark:` colour classes.

## Type

| Role | Family | Size | Class |
| --- | --- | --- | --- |
| Wordmark, verdict headline | Cinzel 500 | 18–52px | `.display` |
| Section title | Geist 500 | 14px | — |
| Body | Geist 400 | 15px / 1.6 | — |
| Small body | Geist 400 | 13–14px | — |
| Label | Geist 500 | 12px | `.label` |
| Meta, captions | Geist Mono 400 | 12px | `.meta` |
| Eyebrow | Geist Mono 400 | 11px | `.eyebrow` |
| Figures | Geist Mono | as needed | `.figure` |

Cinzel is for the wordmark and the verdict headline only — never labels or
buttons. No uppercase, no letter-spacing above `0.02em`; display text may go to
`-0.01em`. Never weight 700.

## Spacing and layout

4px grid. Page gutters 24 / 32 (`.sheet`, max 1280). Panel padding 16–20. Row
gap 12, section gap 16–24. Control height 32 (icon) or 36 (button).

## Radius

Controls 8, panels 12, drawers 0 (edge-anchored), nowhere a pill except the
toggle track. Nested radius = outer − padding.

## Depth and motion

A hairline (`--line`) plus one surface step. No drop shadows beyond
`.panel`'s border, no glows, no blur.

One recording: `.animate-fade-in` — 180ms, `cubic-bezier(0.22, 1, 0.36, 1)`,
6px rise. Colour transitions run 150ms. No looping animation except the spinner
while work is in flight.

## Icons

`src/components/ui/Icon.svelte`, Lucide geometry, 16px, stroke 1.5, colour of
`--ink-3` or the label it sits beside, 8px gap. No emoji anywhere in the
interface, in copy or in headings.

## Components

`.panel` + `.panel-head`, `.record` (numbered list), `.tally-row` +
`.tally-track` + `.tally-fill.leading`, `.seated-row` + `.seat.filled`,
`.btn-primary` (ink) / `.btn-secondary` / `.btn-ghost` / `.btn-icon`,
`.input-field`, `.select-field`, `.toggle-switch`, `.state*`, `.tabs` + `.tab`,
`.msg-user`, `.msg-answer`, `.msg-other`, `.drawer` + `.drawer-backdrop`,
`.masthead` + `.seats`, `.skeleton`, `.scroll`.

Brass is reserved for the tally, the leading member and the product mark. A
second accent is not allowed; if a surface needs emphasis, use ink or a border.
