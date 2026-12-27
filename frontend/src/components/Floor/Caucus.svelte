<script>
  // One model speaking as several characters. Played for contrast, not accuracy.
  import { onDestroy, onMount } from 'svelte'
  import Icon from '../ui/Icon.svelte'
  import SessionView from './SessionView.svelte'
  import { convene } from '../../lib/council.js'

  export let models = []

  const LIST_NAMES = { hollywood: 'Hollywood', us_congress: 'US Congress', youtubers: 'YouTubers' }
  const MAX_SPEAKERS = 12

  let model = ''
  let cast = []
  let lists = []
  let seated = []
  let question = ''
  let session = null
  let halt = null
  let error = ''
  let draft = null

  $: if (!model && models.length) model = models[0].name
  $: running = session?.status === 'running'
  $: names = new Set(seated.map((p) => p.name))

  onDestroy(() => halt?.())
  onMount(async () => {
    try {
      ;[cast, lists] = await Promise.all([load('/api/personalities'), load('/api/personality-lists')])
      seated = cast.slice(0, 4)
    } catch (e) {
      error = `The cast could not be loaded. ${e.message}`
    }
  })

  async function load(path, options) {
    const response = await fetch(path, options)
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || `Status ${response.status}.`)
    return response.json()
  }

  async function openList(list) {
    const people = await load(`/api/personality-list/${list}`)
    const known = new Set(cast.map((p) => p.name))
    cast = [...cast, ...people.filter((p) => !known.has(p.name))]
    seated = people.slice(0, 5)
    lists = lists.filter((l) => l !== list)
  }

  function toggle(person) {
    seated = names.has(person.name) ? seated.filter((p) => p.name !== person.name) : [...seated, person]
  }

  async function save() {
    try {
      const person = await load('/api/personalities', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(draft),
      })
      cast = [...cast, person]
      seated = [...seated, person]
      draft = null
      error = ''
    } catch (e) {
      error = `The character was not saved. ${e.message}`
    }
  }

  function ask() {
    if (!question.trim() || seated.length < 2 || running) return
    halt = convene(question.trim(), { mode: 'personality', models: [model], personalities: seated }, (s) => (session = s))
  }
</script>

{#if session}
  <div class="flex items-start justify-between gap-8 mb-7 flex-wrap">
    <h2 class="text-2xl leading-snug max-w-[34ch]">{session.question}</h2>
    {#if running}
      <button class="btn-secondary" on:click={() => { halt?.(); session = null }}><Icon name="x" size={14} /> Stop</button>
    {:else}
      <button class="btn-primary" on:click={() => { session = null; question = '' }}><Icon name="plus" size={14} /> New question</button>
    {/if}
  </div>
  <SessionView {session} />
{:else}
  <h2 class="text-3xl">Caucus</h2>
  <p class="text-ink-2 max-w-[60ch] mt-3 mb-8 leading-relaxed">
    One model answers in several voices. It shows how a brief changes an answer. It is not a second opinion, because every voice shares the same model.
  </p>

  <form on:submit|preventDefault={ask} class="flex gap-3 flex-wrap mb-8">
    <input class="input-field flex-1 min-w-[260px]" bind:value={question} placeholder="Put a question to the caucus" aria-label="Question" />
    <select class="select-field" bind:value={model} aria-label="Model">
      {#each models as m}<option value={m.name}>{m.name}</option>{/each}
    </select>
    <button class="btn-primary h-auto" disabled={!question.trim() || seated.length < 2}>Ask <Icon name="arrow" size={14} /></button>
  </form>

  <div class="flex items-center justify-between gap-4 flex-wrap mb-3">
    <p class="text-sm text-ink-2">
      {seated.length} speaking{#if seated.length < 2}. Seat at least two.{:else if seated.length > MAX_SPEAKERS}. This many voices will be slow on one machine.{/if}
    </p>
    <div class="flex gap-2 flex-wrap">
      {#each lists as list}<button class="btn-secondary" on:click={() => openList(list)}>{LIST_NAMES[list] || list}</button>{/each}
      <button class="btn-secondary" on:click={() => (draft = draft ? null : { name: '', system_prompt: '' })}><Icon name="plus" size={14} /> Character</button>
    </div>
  </div>

  {#if draft}
    <form class="panel p-5 mb-4 grid gap-3" on:submit|preventDefault={save}>
      <label class="label">Name<input class="input-field mt-1" bind:value={draft.name} /></label>
      <label class="label">How this character thinks and argues<textarea class="input-field mt-1" rows="3" bind:value={draft.system_prompt}></textarea></label>
      <div><button class="btn-primary" disabled={!draft.name.trim() || !draft.system_prompt.trim()}>Save character</button></div>
    </form>
  {/if}
  {#if error}<p class="text-sm mb-4" role="alert">{error}</p>{/if}

  <div class="flex flex-wrap gap-2">
    {#each cast as person (person.name)}
      <button
        class="h-9 px-3 rounded-lg border text-sm {names.has(person.name) ? 'bg-surface border-brass text-ink' : 'border-line-strong text-ink-2'}"
        aria-pressed={names.has(person.name)}
        title={person.system_prompt}
        on:click={() => toggle(person)}
      >{person.name}</button>
    {/each}
  </div>
{/if}
