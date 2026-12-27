<script>
  // One member's statement and its vote.
  import { argumentOf, blocIndex } from '../../lib/session.js'
  import Prose from '../ui/Prose.svelte'

  export let seat
  export let session

  let expanded = false
  $: side = blocIndex(session, seat.name)
  $: tied = session.result?.outcome === 'tie'
  $: argument = argumentOf(seat.text)
  $: long = argument.length > 420
  $: latest = seat.votes[seat.votes.length - 1]
  $: status = { waiting: 'Waiting', thinking: 'Reading the question', speaking: 'Speaking' }[seat.state]
</script>

<article class="seat-card" class:lead={side === 0 && !tied} class:dissent={side > 0 || (side === 0 && tied)}>
  <header>
    <div class="min-w-0">
      <h4>{seat.title}</h4>
      {#if seat.detail}<p class="meta">{seat.detail}</p>{/if}
    </div>
    {#if seat.votes.length}
      <p class="vote">
        {#if seat.votes.length > 1 && seat.changed}<s>{seat.votes[0] || 'no clear vote'}</s>{/if}
        {latest || 'no clear vote'}
      </p>
    {/if}
  </header>

  {#if seat.state === 'failed'}
    <p class="text-sm failed">{seat.error}</p>
  {:else if argument}
    <div class="body scroll" class:clipped={long && !expanded && session.status === 'done'} class:live={session.status === 'running'}>
      <Prose text={argument} />
    </div>
    {#if long && session.status === 'done'}
      <button class="more" on:click={() => (expanded = !expanded)} aria-expanded={expanded}>
        {expanded ? 'Show less' : 'Read the full statement'}
      </button>
    {/if}
  {:else if status}
    <p class="meta">{status}</p>
  {:else}
    <p class="meta">Voted without giving a reason.</p>
  {/if}
</article>

<style>
  .seat-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-top: 3px solid var(--line-strong);
    border-radius: 4px 4px 10px 10px;
    padding: 14px 16px 16px;
    min-width: 0;
  }

  .lead {
    border-top-color: var(--brass);
  }

  .dissent {
    border-top-color: var(--ink);
  }

  header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 2px 16px;
    margin-bottom: 10px;
  }

  h4 {
    font-size: 14px;
    overflow-wrap: anywhere;
  }

  .vote {
    margin: 0;
    font-size: 14px;
    font-weight: 500;
    overflow-wrap: anywhere;
  }

  .vote s {
    color: var(--ink-3);
    font-weight: 400;
    margin-right: 6px;
  }

  .clipped {
    max-height: 176px;
    overflow: hidden;
  }

  .live {
    max-height: 176px;
    overflow-y: auto;
    /* Keep the newest words in view while a member speaks. */
    display: flex;
    flex-direction: column-reverse;
  }

  .failed {
    color: var(--alert);
  }

  .more {
    margin-top: 10px;
    padding: 0;
    border: 0;
    background: none;
    color: var(--brass-deep);
    font: inherit;
    font-size: 13px;
    cursor: pointer;
  }

  .more:hover {
    text-decoration: underline;
    text-underline-offset: 3px;
  }
</style>
