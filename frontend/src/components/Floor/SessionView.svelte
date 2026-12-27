<script>
  // A session from the first word to the count. Live and saved sessions are the
  // same data, so both are drawn here.
  import Icon from '../ui/Icon.svelte'
  import Prose from '../ui/Prose.svelte'
  import SourcesPanel from '../Chat/SourcesPanel.svelte'
  import Count from './Count.svelte'
  import Hemicycle from './Hemicycle.svelte'
  import Seat from './Seat.svelte'
  import { argumentOf, blocIndex, headline, seatLabel, toMarkdown } from '../../lib/session.js'

  export let session

  let copied = ''

  $: result = session.result
  $: verdict = result && headline(result)
  $: stage = session.stages[session.stages.length - 1]
  $: voted = session.seats.filter((s) => s.state === 'done').length
  $: seats = result
    ? [...session.seats].sort((a, b) => order(a) - order(b))
    : session.seats
  $: moved = session.seats.filter((s) => s.changed)
  $: rounds = (result?.rounds || []).map((r) => ({ ...r, title: ROUND_TITLES[r.name] || r.name }))
  $: usage = result?.usage

  const ROUND_TITLES = { round1: 'Opening statements', round2: 'Cross-examination', round3: 'Closing statements' }
  const order = (seat) => (blocIndex(session, seat.name) < 0 ? 99 : blocIndex(session, seat.name))

  const duration = (s) => (s < 90 ? `${Math.max(1, Math.round(s))} seconds` : `${Math.round(s / 60)} minutes`)

  async function copy() {
    try {
      await navigator.clipboard.writeText(toMarkdown(session))
      copied = 'Copied'
    } catch {
      copied = 'Clipboard blocked'
    }
    setTimeout(() => (copied = ''), 1800)
  }
</script>

<div aria-live="polite" class="sr-only">
  {#if verdict}{verdict.decision}. {verdict.detail}.{:else if stage}{stage.title}{/if}
</div>

{#if session.status === 'failed'}
  <section class="panel p-6" role="alert">
    <h3 class="text-base text-ink">The council could not answer</h3>
    <p class="text-sm text-ink-2 mt-2 max-w-[70ch] leading-relaxed">{session.error}</p>
  </section>
{:else}
  {#if session.seats.length}
    <Hemicycle {session}>
      {#if verdict}
        <p class="display verdict" class:small={verdict.decision.length > 12} class:tiny={verdict.decision.length > 28}>{verdict.decision}</p>
        <p class="figure text-sm text-ink-2 mt-2">{verdict.detail}</p>
      {:else}
        <p class="text-ink text-lg">{stage?.title || 'Convening'}</p>
        <p class="meta mt-1">{voted} of {session.seats.length} done</p>
      {/if}
    </Hemicycle>
  {:else}
    <p class="meta py-16 text-center">Convening the council</p>
  {/if}

  {#if result}
    <div class="split">
      <section aria-labelledby="case-title">
        <h3 id="case-title" class="section-title">{result.outcome === 'tie' ? 'One side of the tie' : result.outcome === 'plurality' ? 'The leading case' : 'The case that carried'}</h3>
        {#if argumentOf(result.final_answer)}
          <Prose text={argumentOf(result.final_answer)} />
        {:else}
          <p class="text-sm text-ink-2">The leading members voted without giving a reason.</p>
        {/if}
      </section>
      <section aria-labelledby="count-title">
        <h3 id="count-title" class="section-title">The count</h3>
        <Count {result} />
        {#if result.ballots}
          <p class="moves">
            {#each moved as s}
              <span><b>{s.title}</b> changed its vote: <s>{s.votes[0]}</s> {s.votes[1]}</span>
            {:else}
              <span>Nobody changed their vote after the debate.</span>
            {/each}
          </p>
        {/if}
      </section>
    </div>

    {#if result.restate?.warning}
      <section class="notice">
        <h3 class="text-sm text-ink">The members read the question differently</h3>
        <ul>
          {#each result.restate.restates.filter((r) => r.alt_framing) as r}
            <li><span class="text-ink">{seatLabel(r.agent).title}</span> {r.alt_framing}</li>
          {/each}
        </ul>
      </section>
    {/if}
  {/if}

  <section class="mt-10" aria-label="Statements">
    {#if result}<h3 class="section-title">Statements</h3>{/if}
    <div class="statements">
      {#each seats as seat (seat.name)}
        <Seat {seat} {session} />
      {/each}
    </div>
  </section>

  {#if result?.steelman?.length}
    <section class="mt-10">
      <h3 class="section-title">The other side, argued on purpose</h3>
      <p class="text-sm text-ink-2 max-w-[70ch] mb-4">
        The opening vote was too uniform, so {result.steelman.length === 1 ? 'one member was' : `${result.steelman.length} members were`} told to make the best case against it.
      </p>
      <div class="statements">
        {#each result.steelman.filter((o) => o.success) as o}
          <article class="panel p-4">
            <p class="meta mb-2">{seatLabel(o.agent).title}</p>
            <Prose text={argumentOf(o.response)} />
          </article>
        {/each}
      </div>
    </section>
  {/if}

  {#if rounds.length}
    <section class="mt-10">
      <h3 class="section-title">Transcript</h3>
      {#each rounds as round}
        <details class="round">
          <summary><Icon name="chevron" size={14} /> {round.title}</summary>
          {#each round.outputs as o}
            <div class="turn">
              <p class="text-sm text-ink">{seatLabel(o.agent).title}</p>
              <div>
                {#if o.success}<Prose text={argumentOf(o.response)} />{:else}<p class="meta">{o.error || 'did not answer'}</p>{/if}
                {#if o.decision}<p class="meta mt-2">Voted {o.decision}</p>{/if}
              </div>
            </div>
          {/each}
        </details>
      {/each}
    </section>
  {/if}

  {#if result?.sources?.length || result?.web_search_results?.length}
    <div class="mt-10"><SourcesPanel sources={result.sources || []} webSearchResults={result.web_search_results || []} /></div>
  {/if}

  {#if result}
    <footer class="foot">
      <p class="meta">
        {#if usage}
          {usage.calls} model calls{#if usage.completion_tokens}, {usage.completion_tokens.toLocaleString()} tokens written{/if}, {duration(usage.seconds)}
        {/if}
      </p>
      <button class="btn-secondary" on:click={copy}><Icon name="file" size={14} /> {copied || 'Copy as Markdown'}</button>
    </footer>
  {/if}
{/if}

<style>
  .verdict {
    font-size: clamp(28px, 5vw, 60px);
    color: var(--ink);
    margin: 0;
    overflow-wrap: anywhere;
  }

  .verdict.small {
    font-size: clamp(17px, 2.5vw, 28px);
    line-height: 1.16;
  }

  .verdict.tiny {
    font-size: clamp(14px, 1.7vw, 19px);
    line-height: 1.2;
  }

  .split {
    display: grid;
    grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr);
    gap: 32px 64px;
    margin-top: 36px;
    padding-top: 28px;
    border-top: 1px solid var(--line);
  }

  .moves {
    margin: 16px 0 0;
    padding-top: 14px;
    border-top: 1px solid var(--line);
    font-size: 14px;
    color: var(--ink-2);
  }

  .moves span {
    display: block;
  }

  .moves b {
    font-weight: 500;
    color: var(--ink);
  }

  .notice {
    margin-top: 28px;
    padding: 16px 20px;
    border-radius: 10px;
    background: var(--warn-bg);
  }

  .notice ul {
    margin: 8px 0 0;
    padding: 0;
    list-style: none;
    font-size: 14px;
    line-height: 1.6;
    color: var(--ink-2);
  }

  .notice li + li {
    margin-top: 6px;
  }

  .statements {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 320px), 1fr));
    gap: 16px;
    align-items: start;
  }

  .round {
    border-top: 1px solid var(--line);
  }

  .round:last-child {
    border-bottom: 1px solid var(--line);
  }

  summary {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 14px 0;
    font-size: 14px;
    cursor: pointer;
    list-style: none;
  }

  summary::-webkit-details-marker {
    display: none;
  }

  summary :global(svg) {
    transition: transform 150ms;
  }

  details[open] summary :global(svg) {
    transform: rotate(90deg);
  }

  .turn {
    display: grid;
    grid-template-columns: 180px minmax(0, 72ch);
    gap: 8px 32px;
    padding: 16px 0 20px 24px;
    border-top: 1px solid var(--line);
  }

  .foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid var(--line);
  }

  @media (max-width: 800px) {
    .split {
      grid-template-columns: minmax(0, 1fr);
    }

    .turn {
      grid-template-columns: minmax(0, 1fr);
      padding-left: 0;
    }
  }
</style>
