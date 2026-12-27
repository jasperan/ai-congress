<script>
  // Every counted session is saved on the server; this lists and reopens them.
  import { onMount } from 'svelte'
  import SessionView from './SessionView.svelte'
  import Icon from '../ui/Icon.svelte'
  import { fromRecord } from '../../lib/session.js'

  let rows = null
  let open = null
  let error = ''

  onMount(load)

  async function get(path) {
    error = ''
    const response = await fetch(path)
    if (!response.ok) throw new Error(`The server answered ${response.status}.`)
    return response.json()
  }

  async function load() {
    try {
      rows = (await get('/api/replays')).replays
    } catch (e) {
      error = e.message
    }
  }

  async function show(id) {
    try {
      open = fromRecord(await get(`/api/replays/${id}`))
      window.scrollTo({ top: 0 })
    } catch (e) {
      error = e.message
    }
  }

  const when = (seconds) =>
    new Date(seconds * 1000).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
</script>

{#if open}
  <button class="btn-ghost -ml-3 mb-4" on:click={() => (open = null)}>All records</button>
  <h2 class="text-2xl leading-snug max-w-[34ch] mb-7">{open.question}</h2>
  <SessionView session={open} />
{:else}
  <h2 class="text-3xl mb-8">Record</h2>
  {#if error}
    <p class="text-sm text-ink-2">{error} <button class="btn-ghost" on:click={load}><Icon name="refresh" size={14} /> Try again</button></p>
  {:else if rows?.length === 0}
    <p class="text-ink-2 max-w-[52ch]">Nothing on record yet. Every question you put to the council is kept here, with its votes and its dissent.</p>
  {:else if rows}
    <ul>
      {#each rows as row}
        <li>
          <button on:click={() => show(row.session_id)}>
            <span class="q">{row.query}</span>
            <span class="d">{row.decision || 'No clear decision'}</span>
            <span class="figure-s">{row.division || ''}</span>
            <span class="meta">{when(row.saved_at)}</span>
          </button>
        </li>
      {/each}
    </ul>
  {/if}
{/if}

<style>
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    border-bottom: 1px solid var(--line);
  }

  li button {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 220px) 40px 170px;
    gap: 24px;
    align-items: baseline;
    width: 100%;
    padding: 16px 4px;
    border: 0;
    border-top: 1px solid var(--line);
    background: none;
    color: var(--ink);
    font: inherit;
    text-align: left;
    cursor: pointer;
  }

  li button:hover {
    background: var(--surface-2);
  }

  .d {
    color: var(--brass-deep);
    font-weight: 500;
    overflow-wrap: anywhere;
  }

  .q {
    overflow-wrap: anywhere;
  }

  @media (max-width: 720px) {
    li button {
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 4px 16px;
    }

    .q {
      grid-column: 1 / -1;
    }

    .meta {
      grid-column: 1 / -1;
    }
  }
</style>
