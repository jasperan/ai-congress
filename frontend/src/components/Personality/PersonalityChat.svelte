<script>
  import ModelResponse from '../Models/ModelResponse.svelte'
  import VoteBreakdown from '../Voting/VoteBreakdown.svelte'
  import Icon from '../ui/Icon.svelte'

  let personalities = []
  let personalityLists = []
  let selectedPersonalities = []
  let prompt = ''
  let mode = 'personality'
  let streamResponses = false
  let messages = []
  let isLoading = false
  let showResponses = false
  let currentResult = null
  let showCreateForm = false
  let websocket = null
  let streamingMessage = null
  let newPersonality = {
    name: '',
    description: '',
    system_prompt: ''
  }

  // Load personalities on mount
  async function loadPersonalities() {
    try {
      const response = await fetch('/api/personalities')
      if (response.ok) {
        personalities = await response.json()
      }
    } catch (e) {
      console.error('Error loading personalities:', e)
    }
  }

  // Load available personality lists
  async function loadPersonalityLists() {
    try {
      const response = await fetch('/api/personality-lists')
      if (response.ok) {
        personalityLists = await response.json()
      }
    } catch (e) {
      console.error('Error loading personality lists:', e)
    }
  }

  // Load personalities when component mounts
  import { onMount } from 'svelte'
  onMount(() => {
    Promise.all([loadPersonalities(), loadPersonalityLists()])
  })

  async function sendMessage() {
    if (!prompt.trim() || selectedPersonalities.length === 0) {
      return
    }

    isLoading = true
    showResponses = false
    const userMessage = { role: 'user', content: prompt, timestamp: Date.now() }
    messages = [...messages, userMessage]
    const currentPrompt = prompt
    prompt = ''

    // Build history: all previous messages except the current user message
    const history = messages.slice(0, -1).map(m => ({ role: m.role, content: m.content }))

    try {
      if (streamResponses) {
        // Use WebSocket for streaming
        websocket = new WebSocket(`ws://localhost:8000/ws/chat`)

        websocket.onopen = () => {
          websocket.send(JSON.stringify({
            prompt: currentPrompt,
            personalities: selectedPersonalities,
            models: [],
            mode: 'personality',
            stream: true,
            history: history
          }))
        }

        websocket.onmessage = (event) => {
          const data = JSON.parse(event.data)

          if (data.type === 'start') {
            // Update loading message
            streamingMessage.content = data.message
            messages = [...messages]
          } else if (data.type === 'model_response') {
            // Add individual personality response as separate message
            messages = [...messages, {
              role: 'assistant',
              content: data.content,
              entity_name: data.model,
              timestamp: Date.now(),
              isIndividual: true
            }]
          } else if (data.type === 'final_answer') {
            // Final result
            streamingMessage.content = data.content
            streamingMessage.result = {
              confidence: data.confidence,
              semantic_confidence: data.semantic_confidence,
              vote_breakdown: data.vote_breakdown,
              responses: [] // Will be populated if available
            }
            currentResult = streamingMessage.result
            streamingMessage.isStreaming = false
            messages = [...messages]
            websocket.close()
            websocket = null
          } else if (data.type === 'error') {
            streamingMessage.content = `Error: ${data.message}`
            streamingMessage.isStreaming = false
            messages = [...messages]
            websocket.close()
            websocket = null
          }
        }

        websocket.onerror = async (error) => {
          console.error('WebSocket error:', error)
          // Fallback to non-streaming
          try {
            const response = await fetch('/api/chat', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                prompt: currentPrompt,
                personalities: selectedPersonalities,
                models: [],
                mode: 'personality',
                history: history
              })
            })
            const result = await response.json()
            currentResult = result
            streamingMessage.content = result.final_answer
            streamingMessage.result = result
            streamingMessage.isStreaming = false
            messages = [...messages]
            isLoading = false
          } catch (fetchError) {
            console.error('Fallback fetch error:', fetchError)
            streamingMessage.content = 'Connection error occurred'
            streamingMessage.isStreaming = false
            messages = [...messages]
            isLoading = false
          }
          if (websocket) {
            websocket.close()
            websocket = null
          }
        }

        websocket.onclose = () => {
          isLoading = false
          websocket = null
        }
      } else {
        // Use HTTP for non-streaming
        const response = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: currentPrompt,
            personalities: selectedPersonalities,
            models: [],
            mode: 'personality',
            history: history
          })
        })

        const result = await response.json()
        currentResult = result

        // Add assistant message to messages
        messages = [...messages, {
          role: 'assistant',
          content: result.final_answer,
          timestamp: Date.now(),
          result: result
        }]
        isLoading = false
      }
    } catch (e) {
      console.error('Error:', e)
      streamingMessage.content = 'Error: ' + e.message
      streamingMessage.isStreaming = false
      messages = [...messages]
      isLoading = false

      if (websocket) {
        websocket.close()
        websocket = null
      }
    }

    isLoading = false
  }

  function togglePersonality(personality) {
    if (selectedPersonalities.find(p => p.name === personality.name)) {
      selectedPersonalities = selectedPersonalities.filter(p => p.name !== personality.name)
    } else {
      selectedPersonalities = [...selectedPersonalities, personality]
    }
  }

  function toggleResponsesView() {
    showResponses = !showResponses
  }

  function toggleCreateForm() {
    showCreateForm = !showCreateForm
    if (!showCreateForm) {
      newPersonality = { name: '', description: '', system_prompt: '' }
    }
  }

  async function createPersonality() {
    if (!newPersonality.name.trim() || !newPersonality.system_prompt.trim()) {
      return
    }

    try {
      const response = await fetch('/api/personalities', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(newPersonality)
      })

      if (response.ok) {
        await loadPersonalities() // Reload personalities
        toggleCreateForm()
      } else {
        alert('Failed to create personality')
      }
    } catch (e) {
      console.error('Error creating personality:', e)
      alert('Error creating personality')
    }
  }

  async function loadGroup(listName) {
    console.log(`[UI][${new Date().toISOString()}][GROUP_LOAD] Loading ${listName} personalities...`)
    try {
      const response = await fetch(`/api/personality-list/${listName}`)
      if (response.ok) {
        const groupPersonalities = await response.json()
        // Add all personalities from the list that aren't already selected
        const newPersonalities = groupPersonalities.filter(p =>
          !selectedPersonalities.find(sp => sp.name === p.name)
        )
        selectedPersonalities = [...selectedPersonalities, ...newPersonalities]
        // Merge uniquely into personalities array for individual selection buttons
        const existingNames = new Set(personalities.map(p => p.name))
        const uniqueNew = newPersonalities.filter(p => !existingNames.has(p.name))
        personalities = [...personalities, ...uniqueNew]
        console.log(`[UI][${new Date().toISOString()}][GROUP_LOADED] Added ${newPersonalities.length} personalities from ${listName} (total selected: ${selectedPersonalities.length}, unique added: ${uniqueNew.length})`)

        // Warn on large selections
        if (selectedPersonalities.length > 50) {
          alert('Large personality selection detected! This may take longer to process. Consider deselecting some personalities for faster responses.')
        }
      } else {
        console.error(`[UI][${new Date().toISOString()}][GROUP_ERROR] Failed to load ${listName} list: ${response.status} ${response.statusText}`)
      }
    } catch (e) {
      console.error(`[UI][${new Date().toISOString()}][GROUP_ERROR] Error loading ${listName}:`, e)
    }
  }

  function handleKeydown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      sendMessage()
    }
  }
</script>

<div class="space-y-4">
  <!-- The caucus: who is speaking -->
  <section class="panel p-5 space-y-4" aria-label="Personalities">
    <div class="flex items-baseline justify-between gap-3 flex-wrap">
      <h3 class="text-sm font-medium text-ink">The caucus</h3>
      <span class="meta">{selectedPersonalities.length} of {personalities.length} speaking</span>
    </div>

    <div class="flex flex-wrap items-center gap-2">
      {#each personalityLists as list}
        <button on:click={() => loadGroup(list)} class="btn-secondary">
          <Icon name="plus" />
          {list.charAt(0).toUpperCase() + list.slice(1)} group
        </button>
      {/each}

      <span class="flex-1"></span>

      <label for="stream-toggle" class="flex items-center gap-2 label cursor-pointer">
        <input id="stream-toggle" type="checkbox" bind:checked={streamResponses} class="toggle-switch" />
        <span>Stream</span>
      </label>

      <button
        on:click={() => selectedPersonalities = []}
        class="btn-ghost"
        disabled={selectedPersonalities.length === 0}
      >
        Clear all
      </button>
      <button on:click={toggleCreateForm} class="btn-secondary">
        <Icon name="plus" />
        New personality
      </button>
    </div>

    <hr class="rule" />

    <div class="flex flex-wrap gap-2">
      {#each personalities as personality}
        {@const isSelected = selectedPersonalities.find(p => p.name === personality.name)}
        <button
          on:click={() => togglePersonality(personality)}
          class="inline-flex items-center gap-2 h-9 px-3 rounded-lg border text-sm transition-colors
                 {isSelected ? 'bg-surface-3 border-line-strong text-ink' : 'border-line-strong text-ink-2 hover:text-ink hover:border-ink-3'}"
          aria-pressed={!!isSelected}
        >
          {#if isSelected}<Icon name="check" size={14} className="text-brass" />{/if}
          <span>{personality.name}</span>
        </button>
      {:else}
        <p class="text-sm text-ink-3">No personalities on file yet.</p>
      {/each}
    </div>
  </section>

  <!-- Create personality -->
  {#if showCreateForm}
    <section class="panel p-5 space-y-4" aria-label="Create personality">
      <div class="flex items-baseline justify-between gap-3">
        <h3 class="text-sm font-medium text-ink">New personality</h3>
        <span class="meta">name and system prompt required</span>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>
          <label for="personality-name" class="label block mb-2">Name</label>
          <input
            id="personality-name"
            type="text"
            bind:value={newPersonality.name}
            placeholder="e.g. Albert Einstein"
            class="input-field"
          />
        </div>

        <div>
          <label for="personality-description" class="label block mb-2">Description</label>
          <input
            id="personality-description"
            type="text"
            bind:value={newPersonality.description}
            placeholder="One line on how this member argues"
            class="input-field"
          />
        </div>
      </div>

      <div>
        <label for="personality-prompt" class="label block mb-2">System prompt</label>
        <textarea
          id="personality-prompt"
          bind:value={newPersonality.system_prompt}
          placeholder="Describe how this personality should respond and behave"
          class="input-field h-32 resize-none"
        />
      </div>

      <div class="flex justify-end gap-2">
        <button on:click={toggleCreateForm} class="btn-secondary">Cancel</button>
        <button
          on:click={createPersonality}
          disabled={!newPersonality.name.trim() || !newPersonality.system_prompt.trim()}
          class="btn-primary"
        >
          Create personality
        </button>
      </div>
    </section>
  {/if}

  <!-- Record -->
  <section class="panel flex flex-col overflow-hidden" aria-label="Session record">
    <div class="panel-head">
      <h3 class="text-sm font-medium text-ink">Record</h3>
      <span class="meta">{messages.length} {messages.length === 1 ? 'entry' : 'entries'}</span>
    </div>

    <div class="scroll px-5 py-4 space-y-5 overflow-y-auto max-h-[52vh] min-h-[280px]">
      {#if messages.length === 0}
        <div class="py-10">
          <p class="display text-lg text-ink">The caucus is seated.</p>
          <p class="text-sm text-ink-2 max-w-[46ch] mt-2 leading-relaxed">
            Load a group or pick individual personalities. Each answers from its own brief, then the chamber votes.
          </p>
        </div>
      {:else}
        {#each messages as message, i}
          {#if message.role === 'user'}
            <div class="flex justify-end">
              <div class="max-w-xl">
                <div class="msg-user">
                  <p class="text-sm leading-relaxed whitespace-pre-wrap">{message.content}</p>
                </div>
                <p class="meta mt-1 text-right">{new Date(message.timestamp).toLocaleTimeString()}</p>
              </div>
            </div>
          {:else}
            <div class="border-l border-line pl-4 space-y-2">
              {#if message.isIndividual && message.entity_name}
                <p class="meta">{message.entity_name}</p>
              {/if}
              <div class={message.isIndividual ? 'msg-other' : 'msg-answer'}>
                <p class="text-sm leading-relaxed whitespace-pre-wrap text-ink">{message.content}</p>
              </div>
              <div class="flex flex-wrap items-center gap-3">
                <span class="meta">{new Date(message.timestamp).toLocaleTimeString()}</span>
                {#if message.result}
                  <button
                    on:click={() => {
                      currentResult = message.result
                      showResponses = !showResponses
                    }}
                    class="btn-ghost h-7 px-2 text-xs"
                    aria-expanded={showResponses}
                    aria-controls="personality-details"
                  >
                    <Icon name="file" size={14} />
                    Open the record
                  </button>
                  {#if message.result.confidence}
                    <span class="state state-brass">
                      {(message.result.confidence * 100).toFixed(1)}% confidence
                    </span>
                  {/if}
                {/if}
              </div>
            </div>
          {/if}
        {/each}
      {/if}

      {#if isLoading}
        <div class="border-l border-line pl-4 flex items-center gap-2 text-ink-2">
          <Icon name="clock" size={14} className="spinner" />
          <span class="text-sm">The caucus is debating.</span>
        </div>
      {/if}
    </div>
  </section>

  <!-- Composer -->
  <section class="panel p-4" aria-label="Composer">
    <div class="flex gap-3">
      <textarea
        bind:value={prompt}
        on:keydown={handleKeydown}
        placeholder="Put the question to the caucus"
        class="input-field resize-none h-20 flex-1"
        disabled={isLoading || selectedPersonalities.length === 0}
      />
      <button
        on:click={sendMessage}
        disabled={isLoading || !prompt.trim() || selectedPersonalities.length === 0}
        class="btn-primary self-end"
      >
        {#if isLoading}
          <Icon name="clock" className="spinner" />
          <span>Sending</span>
        {:else}
          <Icon name="send" />
          <span>Send</span>
        {/if}
      </button>
    </div>

    {#if selectedPersonalities.length === 0}
      <p class="text-xs text-brass mt-2">Load at least one personality to open the floor.</p>
    {/if}
  </section>
</div>

<!-- Response Details Drawer -->
{#if showResponses && currentResult}
  <button
    class="drawer-backdrop"
    on:click={toggleResponsesView}
    on:keydown={(e) => e.key === 'Escape' && toggleResponsesView()}
    aria-label="Close details panel"
  ></button>
  <div class="drawer" id="personality-details">
    <div class="p-6 space-y-6">
      <div class="flex items-start justify-between gap-4 pb-4 border-b border-line">
        <div>
          <p class="eyebrow">Session record</p>
          <h2 class="text-lg font-medium text-ink mt-1">How the caucus decided</h2>
        </div>
        <button on:click={toggleResponsesView} class="btn-icon" aria-label="Close details panel">
          <Icon name="x" size={18} />
        </button>
      </div>

      {#if currentResult.vote_breakdown || currentResult.confidence}
        <VoteBreakdown
          voteBreakdown={currentResult.vote_breakdown || {}}
          confidence={currentResult.confidence || 0}
          semanticConfidence={currentResult.semantic_confidence}
        />
      {/if}

      {#if currentResult.responses && currentResult.responses.length > 0}
        <div class="space-y-3">
          <h3 class="text-sm font-medium text-ink">Individual responses</h3>
          {#each currentResult.responses as response, i}
            <ModelResponse {response} index={i} />
          {/each}
        </div>
      {/if}
    </div>
  </div>
{/if}
