<script>
  import { onMount } from 'svelte'
  import Caucus from './components/Floor/Caucus.svelte'
  import Floor from './components/Floor/Floor.svelte'
  import Records from './components/Floor/Records.svelte'
  import Icon from './components/ui/Icon.svelte'
  import Mark from './components/ui/Mark.svelte'

  const TABS = [
    { id: 'floor', label: 'Floor' },
    { id: 'record', label: 'Record' },
    { id: 'caucus', label: 'Caucus' },
  ]
  const STARTERS = ['llama3.2:3b', 'qwen2.5:3b', 'gemma3:4b']

  let models = []
  let selectedModels = []
  let session = null
  let state = 'loading'
  let error = ''
  let dark = document.documentElement.classList.contains('dark')
  let tab = fromHash()

  function fromHash() {
    const id = window.location.hash.slice(1)
    return TABS.some((t) => t.id === id) ? id : 'floor'
  }

  onMount(load)

  async function load() {
    state = 'loading'
    try {
      const [list, council] = await Promise.all(['/api/models', '/api/models/council'].map(async (path) => {
        const response = await fetch(path)
        if (!response.ok) throw new Error(`The server answered ${response.status}.`)
        return response.json()
      }))
      models = list
      selectedModels = council.models
      state = models.length ? 'ready' : 'empty'
    } catch (e) {
      error = e.message
      state = 'error'
    }
  }

  function toggleTheme() {
    dark = !dark
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('theme', dark ? 'dark' : 'light')
  }
</script>

<svelte:window on:hashchange={() => (tab = fromHash())} />

<div class="min-h-[100dvh] flex flex-col">
  <a href="#main-content" class="skip-link">Skip to content</a>

  <header class="bar">
    <div class="sheet flex items-center gap-x-8 gap-y-0 h-14">
      <a href="#floor" class="mark" aria-label="AI Congress, go to the floor">
        <Mark />
        <span class="display">AI Congress</span>
      </a>
      <nav aria-label="Views">
        {#each TABS as t}
          <a href="#{t.id}" aria-current={tab === t.id ? 'page' : undefined}>{t.label}</a>
        {/each}
      </nav>
      <button on:click={toggleTheme} class="btn-icon ml-auto" aria-label={dark ? 'Use the light theme' : 'Use the dark theme'}>
        <Icon name={dark ? 'sun' : 'moon'} size={16} />
      </button>
    </div>
  </header>

  <main id="main-content" class="sheet flex-1 py-10">
    {#if tab === 'record'}
      <Records />
    {:else if state === 'loading'}
      <p class="meta py-24 text-center">Looking for models</p>
    {:else if state === 'error'}
      <section class="setup-help">
        <h2>The server is not answering</h2>
        <p>{error} Start it, then try again.</p>
        <pre>ai-congress serve</pre>
        <button on:click={load} class="btn-primary"><Icon name="refresh" /> Try again</button>
      </section>
    {:else if state === 'empty'}
      <section class="setup-help">
        <h2>No models yet</h2>
        <p>A council needs at least two. These three are small, come from different makers, and run on a laptop.</p>
        <pre>{STARTERS.map((m) => `ollama pull ${m}`).join('\n')}</pre>
        <button on:click={load} class="btn-primary"><Icon name="refresh" /> Look again</button>
      </section>
    {:else if tab === 'caucus'}
      <Caucus {models} />
    {:else}
      <Floor {models} bind:selectedModels bind:session />
    {/if}
  </main>

  <footer class="sheet py-6 meta flex justify-between gap-4 flex-wrap">
    <span>Models run on your machine through Ollama unless you connect a remote backend.</span>
    <a href="https://github.com/jasperan/ai-congress" class="hover:text-ink">Source</a>
  </footer>
</div>

<style>
  .bar {
    position: sticky;
    top: 0;
    z-index: 50;
    background: var(--bg);
    border-bottom: 1px solid var(--line);
  }

  .mark {
    display: inline-flex;
    align-items: center;
    gap: 12px;
    color: var(--ink);
    font-size: 18px;
    text-decoration: none;
    white-space: nowrap;
  }

  nav {
    display: flex;
    gap: 24px;
    align-self: stretch;
    overflow-x: auto;
    scrollbar-width: none;
  }

  nav a {
    display: inline-flex;
    align-items: center;
    border-bottom: 2px solid transparent;
    border-top: 2px solid transparent;
    color: var(--ink-2);
    font-size: 14px;
    text-decoration: none;
    white-space: nowrap;
  }

  nav a:hover {
    color: var(--ink);
  }

  nav a[aria-current] {
    color: var(--ink);
    border-bottom-color: var(--brass);
  }

  .setup-help {
    max-width: 560px;
    margin: 8vh auto 0;
  }

  .setup-help h2 {
    font-size: 30px;
    letter-spacing: -0.02em;
  }

  .setup-help p {
    margin: 12px 0 20px;
    color: var(--ink-2);
    line-height: 1.6;
  }

  .setup-help pre {
    margin: 0 0 20px;
    padding: 16px 18px;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: var(--surface);
    font-family: 'Geist Mono Variable', ui-monospace, monospace;
    font-size: 13px;
    line-height: 1.8;
    overflow-x: auto;
  }

  @media (max-width: 640px) {
    .bar .sheet {
      flex-wrap: wrap;
      height: auto;
      padding-top: 10px;
    }

    nav {
      order: 3;
      width: 100%;
      height: 42px;
    }
  }
</style>
