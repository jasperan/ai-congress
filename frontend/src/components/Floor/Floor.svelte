<script>
  // The floor: put a question, watch the members answer, read the count.
  import { onDestroy, onMount, tick } from 'svelte'
  import Icon from '../ui/Icon.svelte'
  import DocumentList from '../Documents/DocumentList.svelte'
  import DocumentUpload from '../Documents/DocumentUpload.svelte'
  import VoiceInput from '../Voice/VoiceInput.svelte'
  import SessionView from './SessionView.svelte'
  import { convene } from '../../lib/council.js'

  export let models = []
  export let selectedModels = []
  export let session = null

  const METHODS = [
    { id: 'multi_model', label: 'Vote', note: 'Each member answers alone, then the votes are counted.' },
    { id: 'deliberation', label: 'Debate', note: 'Members vote, read each other, argue, and vote again.' },
    { id: 'multi_request', label: 'Sample one', note: 'One model answers five times. A cheap test of how sure it is.' },
  ]
  const EXAMPLES = [
    'Should a five-person startup build its first product as microservices?',
    'Is a four-day work week worth trying at a company of 40 people?',
    'A bat and a ball cost $1.10. The bat costs $1 more than the ball. What does the ball cost?',
  ]
  const TEMPERATURES = [0.7, 0.7, 0.7, 0.7, 0.7]

  let question = ''
  let method = 'multi_model'
  let triad = ''
  let triads = []
  let evidence = false
  let searchWeb = false
  let showDocuments = false
  let documents = []
  let refresh = 0
  let halt = null
  let box
  let top

  onDestroy(() => halt?.())
  onMount(() => {
    fetch('/api/triads').then((r) => r.json()).then((d) => (triads = d.triads || [])).catch(() => {})
  })

  $: running = session?.status === 'running'
  $: members = method === 'deliberation' && triad ? 3 : method === 'multi_request' ? 1 : selectedModels.length
  $: missing =
    method === 'multi_request' ? selectedModels.length < 1 && 'Seat a model.'
    : members < 2 && 'Seat at least two models.'
  $: calls = { multi_model: members, multi_request: TEMPERATURES.length, deliberation: members * 3 + 2 }[method]
  $: panel = triads.find((t) => t.name === triad)

  function toggle(name) {
    selectedModels = selectedModels.includes(name)
      ? selectedModels.filter((m) => m !== name)
      : [...selectedModels, name]
  }

  async function ask() {
    const asked = question.trim()
    if (!asked || missing || running) return
    halt = convene(asked, {
      models: selectedModels,
      mode: method,
      temperatures: method === 'multi_request' ? TEMPERATURES : null,
      triad: method === 'deliberation' && triad ? triad : null,
      evidence: method === 'deliberation' && evidence ? true : null,
      search_web: searchWeb,
      use_rag: documents.length > 0,
      document_ids: documents.length ? documents : null,
    }, (next) => (session = next))
    await tick()
    top?.scrollIntoView({ block: 'start' })
  }

  function stop() {
    halt?.()
    session = null
  }

  async function another() {
    question = ''
    session = null
    await tick()
    box?.focus()
  }

  function onKey(event) {
    if (event.key === 'Enter' && (event.metaKey || event.ctrlKey || !event.shiftKey)) {
      event.preventDefault()
      ask()
    }
  }
</script>

<div bind:this={top} class="anchor"></div>

{#if session}
  <div class="asked">
    <h2>{session.question}</h2>
    {#if running}
      <button class="btn-secondary" on:click={stop}><Icon name="x" size={14} /> Stop</button>
    {:else}
      <button class="btn-primary" on:click={another}><Icon name="plus" size={14} /> New question</button>
    {/if}
  </div>
  <SessionView {session} />
{:else}
  <form class="composer" on:submit|preventDefault={ask}>
    <label for="question" class="ask-label">Put a question to the council</label>
    <div class="paper">
      <textarea
        id="question"
        bind:this={box}
        bind:value={question}
        on:keydown={onKey}
        rows="3"
        placeholder="A decision, a problem with an answer, or something you want argued"
      ></textarea>
      <div class="paper-foot">
        <div class="methods" role="radiogroup" aria-label="Method">
          {#each METHODS as m}
            <button type="button" role="radio" aria-checked={method === m.id} class:on={method === m.id} on:click={() => (method = m.id)}>
              {m.label}
            </button>
          {/each}
        </div>
        <div class="flex items-center gap-2">
          <VoiceInput onTranscription={(text) => (question = text)} />
          <button type="submit" class="btn-primary" disabled={!question.trim() || Boolean(missing)}>
            Ask <Icon name="arrow" size={14} />
          </button>
        </div>
      </div>
    </div>
    <p class="note">
      {METHODS.find((m) => m.id === method).note}
      {#if missing}<strong>{missing}</strong>{:else}<span class="figure">About {calls} model calls.</span>{/if}
    </p>

    <div class="setup">
      <section aria-labelledby="members-title">
        <h3 id="members-title">{method === 'multi_request' ? 'Model' : 'Members'}</h3>
        <div class="members">
          {#each models as model (model.name)}
            {@const on = method === 'multi_request' ? selectedModels[0] === model.name : selectedModels.includes(model.name)}
            <button
              type="button"
              aria-pressed={on}
              class="member"
              class:on
              on:click={() => (method === 'multi_request' ? (selectedModels = [model.name, ...selectedModels.filter((m) => m !== model.name)]) : toggle(model.name))}
            >
              <i aria-hidden="true"></i>{model.name}
              {#if model.backend !== 'ollama'}<span class="meta">{model.backend}</span>{/if}
            </button>
          {/each}
        </div>
      </section>

      {#if method === 'deliberation'}
        <section aria-labelledby="panel-title">
          <h3 id="panel-title">Roles</h3>
          <select class="select-field" bind:value={triad} aria-labelledby="panel-title">
            <option value="">No roles, just the members</option>
            {#each triads as t}<option value={t.name}>{t.name}: {(t.roles || []).join(', ')}</option>{/each}
          </select>
          {#if panel}<p class="meta mt-2">{panel.description}</p>{/if}
        </section>
      {/if}

      <section aria-labelledby="sources-title">
        <h3 id="sources-title">Sources</h3>
        <div class="flex flex-wrap items-center gap-x-6 gap-y-3">
          {#if method === 'deliberation'}
            <label class="check"><input type="checkbox" class="toggle-switch" bind:checked={evidence} /> Search the web for evidence</label>
          {:else}
            <label class="check"><input type="checkbox" class="toggle-switch" bind:checked={searchWeb} /> Search the web first</label>
          {/if}
          <button type="button" class="link" aria-expanded={showDocuments} on:click={() => (showDocuments = !showDocuments)}>
            {documents.length ? `${documents.length} documents attached` : 'Attach documents'}
          </button>
        </div>
        {#if showDocuments}
          <div class="mt-4 grid gap-4">
            <DocumentUpload onUploadComplete={(r) => r.success && refresh++} />
            <DocumentList refreshTrigger={refresh} bind:selectedDocuments={documents} />
          </div>
        {/if}
      </section>
    </div>

    <section class="examples" aria-labelledby="examples-title">
      <h3 id="examples-title">Try one</h3>
      {#each EXAMPLES as example}
        <button type="button" on:click={() => { question = example; box?.focus() }}>{example}</button>
      {/each}
    </section>
  </form>
{/if}

<style>
  .anchor {
    scroll-margin-top: 88px;
  }

  .asked {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 32px;
    margin-bottom: 28px;
  }

  .asked h2 {
    font-size: clamp(20px, 2.4vw, 28px);
    line-height: 1.3;
    letter-spacing: -0.015em;
    max-width: 34ch;
    text-wrap: balance;
    overflow-wrap: anywhere;
  }

  .composer {
    max-width: 860px;
    margin: 0 auto;
    padding-top: clamp(16px, 5vh, 56px);
  }

  .ask-label {
    display: block;
    font-size: clamp(28px, 4vw, 44px);
    font-weight: 500;
    line-height: 1.12;
    letter-spacing: -0.025em;
    margin-bottom: 24px;
  }

  .paper {
    background: var(--surface);
    border: 1px solid var(--line-strong);
    border-radius: 12px;
    transition: border-color 150ms;
  }

  .paper:focus-within {
    border-color: var(--brass);
  }

  textarea {
    display: block;
    width: 100%;
    padding: 20px 22px 8px;
    border: 0;
    background: transparent;
    color: var(--ink);
    font: inherit;
    font-size: 18px;
    line-height: 1.5;
    resize: none;
    outline: none;
  }

  textarea::placeholder {
    color: var(--ink-3);
  }

  .paper-foot {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px;
  }

  .methods {
    display: inline-flex;
    gap: 2px;
    padding: 3px;
    border-radius: 8px;
    background: var(--surface-2);
  }

  .methods button {
    height: 30px;
    padding: 0 14px;
    border: 0;
    border-radius: 6px;
    background: transparent;
    color: var(--ink-2);
    font: inherit;
    font-size: 14px;
    cursor: pointer;
  }

  .methods button.on {
    background: var(--ink);
    color: var(--bg);
  }

  .note {
    margin: 12px 2px 0;
    font-size: 14px;
    color: var(--ink-2);
  }

  .note strong {
    font-weight: 500;
    color: var(--alert);
  }

  .note .figure {
    font-size: 12px;
    color: var(--ink-3);
    margin-left: 6px;
  }

  .setup {
    margin-top: 40px;
    border-top: 1px solid var(--line);
  }

  .setup section {
    display: grid;
    grid-template-columns: 120px minmax(0, 1fr);
    gap: 16px;
    padding: 18px 0;
    border-bottom: 1px solid var(--line);
  }

  .setup section > :global(:nth-child(n + 3)) {
    grid-column: 2;
  }

  h3 {
    font-size: 14px;
    line-height: 32px;
    color: var(--ink-2);
  }

  .members {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }

  .member {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    height: 32px;
    padding: 0 12px;
    border: 1px solid var(--line-strong);
    border-radius: 8px;
    background: transparent;
    color: var(--ink-2);
    font-family: 'Geist Mono Variable', ui-monospace, monospace;
    font-size: 12.5px;
    cursor: pointer;
  }

  .member i {
    width: 4px;
    height: 12px;
    border-radius: 1px;
    background: var(--line-strong);
  }

  .member.on {
    background: var(--surface);
    color: var(--ink);
    border-color: var(--ink-3);
  }

  .member.on i {
    background: var(--brass);
  }

  .check {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    min-height: 32px;
    font-size: 14px;
    cursor: pointer;
  }

  .link {
    padding: 0;
    border: 0;
    background: none;
    color: var(--brass-deep);
    font: inherit;
    font-size: 14px;
    cursor: pointer;
  }

  .link:hover {
    text-decoration: underline;
    text-underline-offset: 3px;
  }

  .examples {
    padding: 18px 0 0;
  }

  .examples button {
    display: block;
    width: 100%;
    padding: 10px 0;
    border: 0;
    background: none;
    color: var(--ink);
    font: inherit;
    font-size: 15px;
    text-align: left;
    cursor: pointer;
  }

  .examples button:hover {
    color: var(--brass-deep);
  }

  @media (max-width: 640px) {
    .paper-foot > :last-child {
      margin-left: auto;
    }

    .asked {
      flex-direction: column;
      gap: 16px;
    }

    .setup section {
      grid-template-columns: minmax(0, 1fr);
      gap: 4px;
    }

    .setup section > :global(:nth-child(n + 3)) {
      grid-column: 1;
    }
  }
</style>
