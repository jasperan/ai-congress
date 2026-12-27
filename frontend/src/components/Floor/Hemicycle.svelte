<script>
  // The chamber: one bench per member. A bench fills while its member speaks,
  // turns solid when it votes, and after the count each side sits together:
  // brass carried, ink dissented.
  import { blocIndex, shadeOf } from '../../lib/session.js'

  export let session

  const CX = 440
  const CY = 322
  const INNER = 158
  const OUTER = 262
  const GAP = 5 // pixels between benches, equal at every radius
  const FULL_STATEMENT = 700 // characters at which a speaking bench looks full

  const side = (seat) => blocIndex(session, seat.name)

  $: ordered = session.result
    ? [...session.seats].sort((a, b) => (side(a) < 0 ? 99 : side(a)) - (side(b) < 0 ? 99 : side(b)))
    : session.seats

  const point = (r, a) => `${(CX + r * Math.cos(a)).toFixed(2)} ${(CY - r * Math.sin(a)).toFixed(2)}`

  /** An annular sector from angle `from` down to `to`, inset so gaps stay parallel. */
  function bench(from, to, inner, outer) {
    const trimOut = GAP / 2 / outer
    const trimIn = GAP / 2 / inner
    return [
      `M ${point(outer, from - trimOut)}`,
      `A ${outer} ${outer} 0 0 1 ${point(outer, to + trimOut)}`,
      `L ${point(inner, to + trimIn)}`,
      `A ${inner} ${inner} 0 0 0 ${point(inner, from - trimIn)}`,
      'Z',
    ].join(' ')
  }

  $: benches = ordered.map((seat, i, all) => {
    const width = Math.PI / all.length
    const from = Math.PI - i * width
    const to = from - width
    const middle = (from + to) / 2
    const spoken = seat.state === 'speaking' ? Math.min(1, seat.text.length / FULL_STATEMENT) : 0
    const lean = Math.cos(middle)
    return {
      seat,
      side: side(seat),
      shape: bench(from, to, INNER, OUTER),
      fill: spoken > 0.02 ? bench(from, to, INNER, INNER + (OUTER - INNER) * spoken) : '',
      moved: `M ${point(OUTER + 9, from - 0.03)} A ${OUTER + 9} ${OUTER + 9} 0 0 1 ${point(OUTER + 9, to + 0.03)}`,
      x: CX + (OUTER + 22) * lean,
      y: CY - (OUTER + 22) * Math.sin(middle),
      anchor: lean < -0.12 ? 'end' : lean > 0.12 ? 'start' : 'middle',
    }
  })
  $: summary = session.seats
    .map((s) => `${s.title}: ${s.votes.length ? s.votes[s.votes.length - 1] || 'no clear vote' : s.state}`)
    .join('; ')
</script>

<div class="chamber">
  <svg viewBox="0 16 880 312" role="img" aria-label={`The chamber. ${summary}`}>
    {#each benches as b (b.seat.name)}
      <g class={b.seat.state} class:lead={b.side === 0 && session.result.outcome !== 'tie'} class:dissent={b.side > 0 || (b.side === 0 && session.result.outcome === 'tie')} class:voted={b.seat.votes.length > 0}>
        <path class="bench" d={b.shape} style:opacity={b.side >= 0 ? shadeOf(session.result, b.side) : 1} />
        {#if b.fill}<path class="spoken" d={b.fill} />{/if}
        {#if b.seat.changed}<path class="moved" d={b.moved} />{/if}
        {#if benches.length <= 12}
          <text x={b.x} y={b.y} text-anchor={b.anchor} dominant-baseline="middle">{b.seat.title}</text>
        {/if}
      </g>
    {/each}
  </svg>
  <div class="well"><slot /></div>
</div>

<style>
  .chamber {
    position: relative;
    max-width: 1000px;
    margin: 0 auto;
  }

  svg {
    display: block;
    width: 100%;
    height: auto;
  }

  .bench {
    fill: var(--surface-2);
    stroke: none;
    transition: fill 260ms;
  }

  .thinking .bench,
  .speaking .bench {
    fill: var(--surface-3);
  }

  .spoken {
    fill: var(--line-strong);
  }

  .voted .bench {
    fill: var(--line-strong);
  }

  /* A member who voted earlier and is speaking again. */
  .voted.thinking .bench,
  .voted.speaking .bench,
  .voted.waiting .bench {
    fill: var(--surface-3);
  }

  .lead .bench {
    fill: var(--brass);
  }

  .dissent .bench {
    fill: var(--ink);
  }

  .failed .bench {
    fill: none;
    stroke: var(--alert);
    stroke-dasharray: 3 5;
  }

  .moved {
    fill: none;
    stroke: var(--ink-3);
    stroke-width: 2;
    stroke-dasharray: 1 6;
    stroke-linecap: round;
  }

  text {
    font-family: 'Geist Mono Variable', ui-monospace, monospace;
    font-size: 13px;
    fill: var(--ink-2);
  }

  .well {
    position: absolute;
    left: 50%;
    bottom: 0;
    transform: translateX(-50%);
    width: 31%;
    height: 42%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-end;
    text-align: center;
  }

  @media (max-width: 640px) {
    /* The cards below carry the names; at this width they would not be legible. */
    text {
      display: none;
    }

    /* Without names the arc can use the full width. */
    .chamber {
      overflow: hidden;
    }

    svg {
      width: 146%;
      margin-left: -23%;
    }

    .well {
      width: 48%;
    }
  }
</style>
