<script>
  import { onMount } from 'svelte'
  import AssemblyHeader from './components/AssemblyHeader.svelte'
  import ChatInterface from './components/Chat/ChatInterface.svelte'
  import PersonalityChat from './components/Personality/PersonalityChat.svelte'
  import ObservabilityDashboard from './components/Observability/ObservabilityDashboard.svelte'
  import Icon from './components/ui/Icon.svelte'
  import SeatedRow from './components/ui/SeatedRow.svelte'

  let models = []
  let selectedModels = []
  let isLoading = true
  let error = null
  let darkMode = false
  let activeTab = 'models'

  const tabs = [
    { id: 'models', label: 'Model Assembly', short: 'Assembly', icon: 'layers' },
    { id: 'personalities', label: 'Character Caucus', short: 'Caucus', icon: 'message' },
    { id: 'observability', label: 'Control Room', short: 'Control', icon: 'gauge' },
  ]

  onMount(async () => {
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
      darkMode = true
      document.documentElement.classList.add('dark')
    }

    try {
      const response = await fetch('/api/models')
      if (!response.ok) throw new Error('Failed to load models')
      models = await response.json()

      const preferredModels = ['phi3:3.8b', 'mistral:7b', 'llama3.2:3b']
      selectedModels = models
        .filter(m => preferredModels.includes(m.name))
        .map(m => m.name)

      if (selectedModels.length === 0 && models.length > 0) {
        selectedModels = models.slice(0, Math.min(2, models.length)).map(m => m.name)
      }
    } catch (e) {
      console.error('Error loading models:', e)
      error = e.message
    } finally {
      isLoading = false
    }
  })

  function toggleDarkMode() {
    darkMode = !darkMode
    if (darkMode) {
      document.documentElement.classList.add('dark')
    } else {
      document.documentElement.classList.remove('dark')
    }
  }
</script>

<!--
  DESIGN SYSTEM: the chamber (one system, see src/styles/app.css)
  Aesthetic: procedural civic record — marble surfaces, parchment, brass.
  Colour: capitol (warm neutral) and gold (brass accent). No second palette.
  Type: Cinzel (wordmark, verdict) + Geist (UI) + Geist Mono (figures).
-->

<div class="min-h-[100dvh] flex flex-col">
  <a href="#main-content" class="skip-link">Skip to content</a>

  <!-- The bench: calm chrome, one hairline, no glow -->
  <nav class="sticky top-0 z-50 bg-page border-b border-line">
    <div class="sheet">
      <div class="flex items-center justify-between gap-6 h-14">
        <div class="flex items-center gap-3">
          <span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i></span>
          <div>
            <h1 class="display text-ink text-[18px] leading-none">AI Congress</h1>
            <p class="meta mt-1">Weighted ensemble verdicts</p>
          </div>
        </div>

        {#if models.length > 0}
          <div class="hidden md:flex items-center gap-3">
            <SeatedRow total={models.length} filled={selectedModels.length} label={`${selectedModels.length} of ${models.length} models seated`} />
            <span class="meta">
              {models.length} models · {selectedModels.length} seated
            </span>
          </div>
        {/if}

        <div class="flex items-center gap-1">
          <button on:click={toggleDarkMode} class="btn-icon" aria-label="Toggle dark mode">
            <Icon name={darkMode ? 'sun' : 'moon'} size={16} />
          </button>
          <a
            href="https://github.com/jasperan/ai-congress"
            target="_blank"
            rel="noopener noreferrer"
            class="btn-icon"
            aria-label="View on GitHub"
          >
            <svg width="16" height="16" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
              <path fill-rule="evenodd" d="M10 0C4.477 0 0 4.484 0 10.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.531 1.032 1.531 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0110 4.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.203 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.942.359.31.678.921.678 1.856 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0020 10.017C20 4.484 15.522 0 10 0z" clip-rule="evenodd"/>
            </svg>
          </a>
        </div>
      </div>
    </div>
  </nav>

  <main id="main-content" class="sheet flex-1 py-8">
    {#if isLoading}
      <!-- Loading: the chamber fills, left to right, in silence -->
      <section class="grid md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-10 md:gap-16 items-center min-h-[60vh] py-8">
        <div class="space-y-4">
          <p class="eyebrow">Session opening</p>
          <h2 class="display text-ink text-[clamp(32px,4vw,48px)]">
            Assembling the<br/>chamber.
          </h2>
          <p class="text-sm text-ink-2 max-w-[40ch] leading-relaxed">
            Gathering representatives from Ollama. The first response lands in a moment.
          </p>
          <p class="meta pt-2">ollama · localhost:11434</p>
        </div>
        <div class="space-y-3" aria-hidden="true">
          {#each Array(4) as _}
            <div class="skeleton h-14"></div>
          {/each}
        </div>
      </section>
    {:else if error}
      <!-- Error: the record says what happened and what to do -->
      <section class="grid md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-10 md:gap-16 items-start min-h-[60vh] py-8">
        <div class="space-y-5">
          <p class="eyebrow flex items-center gap-2">
            <span class="inline-block w-1.5 h-1.5 rounded-full bg-alert"></span>
            Session adjourned
          </p>
          <h2 class="display text-ink text-[clamp(32px,4vw,48px)]">
            The chamber<br/>is not responding.
          </h2>
          <p class="figure text-sm text-ink-2 bg-surface-2 border-l-2 border-line-strong pl-3 py-2 max-w-[50ch]">
            {error}
          </p>
          <button
            on:click={() => window.location.reload()}
            class="btn-primary"
          >
            <Icon name="refresh" />
            Reconvene
          </button>
        </div>
        <div>
          <p class="eyebrow mb-4">Remedy</p>
          <ol class="record border-y border-line">
            <li>
              <span class="record-num">01</span>
              <div class="min-w-0">
                <p class="text-sm text-ink">Ensure Ollama is running</p>
                <code class="meta">ollama serve</code>
              </div>
            </li>
            <li>
              <span class="record-num">02</span>
              <div class="min-w-0">
                <p class="text-sm text-ink">Check the API server</p>
                <code class="meta">python run_server.py</code>
              </div>
            </li>
            <li>
              <span class="record-num">03</span>
              <div class="min-w-0">
                <p class="text-sm text-ink">Verify the network</p>
                <code class="meta">curl :8100/api/models</code>
              </div>
            </li>
          </ol>
        </div>
      </section>
    {:else if models.length === 0}
      <!-- Empty: no representatives, one command block -->
      <section class="grid md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-10 md:gap-16 items-start min-h-[60vh] py-8">
        <div class="space-y-5">
          <p class="eyebrow">Empty chamber</p>
          <h2 class="display text-ink text-[clamp(32px,4vw,48px)]">
            No representatives<br/>have been seated.
          </h2>
          <p class="text-sm text-ink-2 max-w-[40ch] leading-relaxed">
            Pull at least two models and AI Congress will call them to the floor.
          </p>
        </div>
        <div class="rounded-xl border border-line bg-capitol-950 overflow-hidden">
          <div class="flex items-center justify-between px-4 py-3 border-b border-capitol-800">
            <span class="meta text-capitol-400">terminal · ollama</span>
            <span class="meta text-capitol-400">3 models</span>
          </div>
          <pre class="figure text-[13px] leading-6 p-4 text-capitol-200 overflow-x-auto"><span class="text-capitol-400"># Pull three representatives to seat the chamber.</span>
<span class="text-gold-400">$</span> ollama pull phi3:3.8b
<span class="text-gold-400">$</span> ollama pull mistral:7b
<span class="text-gold-400">$</span> ollama pull llama3.2:3b</pre>
        </div>
      </section>
    {:else}
      <AssemblyHeader {models} {selectedModels} />

      <div class="mb-6 overflow-x-auto">
        <div class="tabs" aria-label="Workspace views">
          {#each tabs as tab}
            <button
              on:click={() => activeTab = tab.id}
              aria-pressed={activeTab === tab.id}
              class="tab"
            >
              <Icon name={tab.icon} />
              <span class="hidden sm:inline">{tab.label}</span>
              <span class="sm:hidden">{tab.short}</span>
            </button>
          {/each}
        </div>
      </div>

      <div class="animate-fade-in">
        {#if activeTab === 'models'}
          <ChatInterface {models} bind:selectedModels />
        {:else if activeTab === 'personalities'}
          <PersonalityChat />
        {:else if activeTab === 'observability'}
          <ObservabilityDashboard />
        {/if}
      </div>
    {/if}
  </main>

  <footer class="border-t border-line">
    <div class="sheet py-5">
      <div class="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <p class="meta">
          <span class="display text-[13px] text-ink">AI Congress</span>
          <span class="mx-2 opacity-40">·</span>
          Open-source multi-agent system
        </p>
        <div class="flex items-center gap-4 meta">
          <a href="https://ollama.com" target="_blank" rel="noopener noreferrer" class="hover:text-ink transition-colors">Powered by Ollama</a>
          <a href="https://github.com/jasperan/ai-congress" target="_blank" rel="noopener noreferrer" class="hover:text-ink transition-colors">GitHub</a>
        </div>
      </div>
    </div>
  </footer>
</div>

<style>
  /* The mark: five seats, three filled, drawn flat in ink and brass. */
  .brand-mark {
    display: inline-flex;
    align-items: flex-end;
    gap: 2px;
    height: 18px;
    padding: 3px 0;
  }

  .brand-mark i {
    display: block;
    width: 3px;
    height: 12px;
    border-radius: 1px;
    background: var(--ink-3);
  }

  .brand-mark i:nth-child(2) {
    height: 18px;
    background: var(--brass);
  }
</style>
