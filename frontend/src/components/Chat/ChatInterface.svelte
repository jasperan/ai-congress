<script>
  import { onDestroy } from 'svelte'
  import ModelResponse from '../Models/ModelResponse.svelte'
  import VoteBreakdown from '../Voting/VoteBreakdown.svelte'
  import DeliberationVerdict from './DeliberationVerdict.svelte'
  import SourcesPanel from './SourcesPanel.svelte'
  import EnhancedResultPanel from './EnhancedResultPanel.svelte'
  import VoiceInput from '../Voice/VoiceInput.svelte'
  import DocumentUpload from '../Documents/DocumentUpload.svelte'
  import DocumentList from '../Documents/DocumentList.svelte'
  import ImageDisplay from '../Images/ImageDisplay.svelte'
  import Icon from '../ui/Icon.svelte'
  import SeatedRow from '../ui/SeatedRow.svelte'
  import { createSocket } from '../../lib/useSocket.js'

  export let models = []
  export let selectedModels = []

  let prompt = ''
  let mode = 'multi_model'
  let triad = null
  let triads = []
  let useEvidence = false
  let streamResponses = false
  let messages = []
  let isLoading = false
  let showResponses = false
  let currentResult = null
  let websocket = null
  let streamingMessage = null
  let stageEvents = []
  let socketStatus = ''
  onDestroy(() => websocket?.close())

  // New feature toggles
  let useRAG = false
  let searchWeb = false
  let showDocuments = false
  let showImageGen = false
  let votingMode = 'classic' // classic | semantic
  let documentsRefresh = 0
  let selectedDocuments = []

  // Image generation
  let imageGenPrompt = ''
  let generatedImage = null
  let isGeneratingImage = false

  // Load the triad catalog once (deliberation mode)
  $: if (mode === 'deliberation' && triads.length === 0) {
    fetch('/api/triads')
      .then(r => r.json())
      .then(d => { triads = d.triads || [] })
      .catch(e => console.error('Failed to load triads:', e))
  }

  function handleVoiceTranscription(text) {
    prompt = text
  }

  function handleDocumentUpload(result) {
    if (result.success) {
      documentsRefresh++
      useRAG = true // Auto-enable RAG when document is uploaded
    }
  }

  function handleDocumentDeleted() {
    documentsRefresh++
  }

  async function generateImage() {
    if (!imageGenPrompt.trim()) return

    try {
      isGeneratingImage = true

      const response = await fetch('/api/images/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: imageGenPrompt
        })
      })

      const result = await response.json()

      if (result.success) {
        generatedImage = result
      } else {
        alert('Failed to generate image: ' + (result.error || 'Unknown error'))
      }

      isGeneratingImage = false
    } catch (error) {
      console.error('Image generation error:', error)
      alert('Error generating image')
      isGeneratingImage = false
    }
  }

  async function sendMessage() {
    if (!prompt.trim()) {
      return
    }
    // Deliberation with a triad resolves its own council; other modes need models.
    const needsModels = !(mode === 'deliberation' && triad)
    if (needsModels && selectedModels.length === 0) {
      return
    }

    isLoading = true
    showResponses = false
    const userMessage = { role: 'user', content: prompt, timestamp: Date.now() }
    messages = [...messages, userMessage]
    const currentPrompt = prompt
    prompt = ''

    // Initialize streaming message
    streamingMessage = {
      role: 'assistant',
      content: '',
      result: null,
      timestamp: Date.now(),
      isStreaming: true
    }
    messages = [...messages, streamingMessage]

    try {
      if (streamResponses || mode === 'enhanced') {
        // 4.3.4: resilient socket (auto-reconnect + backoff + queue) via useSocket.
        stageEvents = []
        const wsUrl = mode === 'enhanced' ? '/ws/chat/enhanced' : '/ws/chat'
        websocket = createSocket(wsUrl, {
          onStatus: (status) => { socketStatus = status },
          onMessage: (data) => {
            if (data.type === 'start') {
              streamingMessage.content = data.message
              messages = [...messages]
            } else if (data.type === 'stage') {
              // 4.2.4: enhanced pipeline stage event
              stageEvents = [...stageEvents, { stage: data.stage, message: data.message || '' }]
              streamingMessage.content = `Stage: ${data.stage}${data.message ? ' — ' + data.message : ''}`
              messages = [...messages]
            } else if (data.type === 'model_response') {
              messages = [...messages, {
                role: 'assistant',
                content: data.content,
                entity_name: data.model,
                timestamp: Date.now(),
                isIndividual: true
              }]
            } else if (data.type === 'final_answer') {
              const d = data.data || {}
              streamingMessage.result = {
                confidence: data.confidence,
                semantic_confidence: data.semantic_confidence,
                vote_breakdown: data.vote_breakdown,
                responses: [],
                mode: data.mode,
                verdict: data.verdict,
                final_answer: data.content,
                sources: data.sources || [],
                rounds: d.rounds || [],
                restate: d.restate || null,
                dissent_report: d.dissent_report || null,
                steelman: d.steelman || [],
                agents_used: d.agents_used || [],
                engagement_compliance: d.engagement_compliance || null,
                metadata: d.metadata || {},
                stage_events: stageEvents,
                data: d
              }
              // Deliberation verdict text leads the inline message
              if (data.mode === 'deliberation' && data.verdict) {
                streamingMessage.content = data.verdict
              } else {
                streamingMessage.content = data.content
              }
              streamingMessage.result = streamingMessage.result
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
          },
        })

        // createSocket queues this until the socket is open (4.3.4).
        websocket.send({
          prompt: currentPrompt,
          models: selectedModels,
          mode,
          stream: true,
          voting_mode: votingMode,
          triad,
          evidence: useEvidence,
          use_rag: useRAG,
          search_web: searchWeb,
          enable_decomposition: true,
          enable_debate: true,
          temperature: 0.7
        })
      } else {
        // Use HTTP for non-streaming
        const requestData = {
          prompt: currentPrompt,
          models: selectedModels,
          mode,
          use_rag: useRAG,
          search_web: searchWeb,
          voting_mode: votingMode,
          triad: triad,
          evidence: useEvidence
        }

        if (useRAG && selectedDocuments.length > 0) {
          requestData.document_ids = selectedDocuments
        }

        const endpoint = mode === 'enhanced' ? '/api/chat/enhanced' : '/api/chat'
        if (mode === 'enhanced') {
          requestData.temperature = 0.7
          requestData.enable_decomposition = true
          requestData.enable_debate = true
        }

        const response = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(requestData)
        })

        const result = await response.json()
        currentResult = result

        // Build final content with web search results if available
        let finalContent = result.final_answer

        // Deliberation verdict text leads the inline message
        if (result.mode === 'deliberation' && result.verdict) {
          finalContent = result.verdict
        }

        if (result.web_search_results && result.web_search_results.length > 0) {
          finalContent = `**Web Search Results:**\n\n${result.web_search_results.map(item => `- **${item.title}**: ${item.description}\n  [${item.url}]`).join('\n\n')}\n\n---\n\n${result.final_answer}`
        }

        // Update the streaming message with final content
        streamingMessage.content = finalContent
        streamingMessage.result = result
        streamingMessage.isStreaming = false
        messages = [...messages]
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
  }

  // Deliberation with a triad resolves its own council; other modes need models.
  $: canSend = !isLoading && prompt.trim() && (mode === 'deliberation' ? (triad || selectedModels.length >= 2) : selectedModels.length >= 1)

  function toggleModel(modelName) {
    if (selectedModels.includes(modelName)) {
      selectedModels = selectedModels.filter(m => m !== modelName)
    } else {
      selectedModels = [...selectedModels, modelName]
    }
  }

  function toggleResponsesView() {
    showResponses = !showResponses
  }

  function handleKeydown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      sendMessage()
    }
  }

  // The tally in the rail reads the same vote data as the record.
  $: council = Math.max(selectedModels.length, 0)
  $: tally = currentResult?.vote_breakdown ? Object.entries(currentResult.vote_breakdown) : []
  $: tallySorted = [...tally].sort((a, b) => (b[1]?.weight || 0) - (a[1]?.weight || 0))
  $: leader = tallySorted.length > 0 ? tallySorted[0][0] : ''
  $: confidence = currentResult?.confidence || 0
</script>

<div class="grid lg:grid-cols-[minmax(0,1fr)_300px] gap-6 items-start">
  <div class="min-w-0 space-y-4">
    <!-- The bench: who is seated, how the chamber will decide -->
    <section class="panel p-5 space-y-4" aria-label="Council and modes">
      <div class="flex items-baseline justify-between gap-3">
        <h3 class="text-sm font-medium text-ink">The council</h3>
        <span class="meta">{selectedModels.length} of {models.length} seated</span>
      </div>

      <div class="flex flex-wrap gap-2">
        {#each models as model}
          {@const isSelected = selectedModels.includes(model.name)}
          <button
            on:click={() => toggleModel(model.name)}
            class="inline-flex items-center gap-2 h-9 px-3 rounded-lg border text-sm transition-colors
                   {isSelected ? 'bg-surface-3 border-line-strong text-ink' : 'border-line-strong text-ink-2 hover:text-ink hover:border-ink-3'}"
            aria-pressed={isSelected}
            aria-label={`Select ${model.name}`}
          >
            {#if isSelected}
              <Icon name="check" size={14} className="text-brass" />
            {/if}
            <span>{model.name}</span>
            <span class="figure-s opacity-60">{(model.weight * 100).toFixed(0)}%</span>
          </button>
        {/each}
      </div>

      <hr class="rule" />

      <div class="flex flex-wrap items-center gap-x-5 gap-y-3">
        <div class="flex items-center gap-2">
          <label for="swarm-mode" class="label">Mode</label>
          <select id="swarm-mode" bind:value={mode} class="select-field">
            <option value="multi_model">Multi-model</option>
            <option value="multi_request">Multi-request</option>
            <option value="hybrid">Hybrid</option>
            <option value="deliberation">Deliberation</option>
            <option value="enhanced">Enhanced</option>
          </select>
        </div>

        {#if mode === 'deliberation'}
          <div class="flex items-center gap-2">
            <label for="triad-select" class="label">Triad</label>
            <select id="triad-select" bind:value={triad} class="select-field">
              <option value={null}>Custom · selected models</option>
              {#each triads as t}
                <option value={t.name}>{t.name}</option>
              {/each}
            </select>
          </div>
          <label for="evidence-toggle" class="flex items-center gap-2 label cursor-pointer">
            <input
              id="evidence-toggle"
              type="checkbox"
              bind:checked={useEvidence}
              class="toggle-switch"
              aria-label="Ground deliberation rounds in web-search evidence"
            />
            <Icon name="globe" size={14} />
            <span>Evidence</span>
          </label>
        {/if}

        <div class="flex items-center gap-2">
          <label for="voting-mode" class="label">Voting</label>
          <select id="voting-mode" bind:value={votingMode} class="select-field">
            <option value="classic">Classic</option>
            <option value="semantic">Semantic</option>
          </select>
        </div>

        <div class="flex items-center gap-4">
          <label for="stream-toggle" class="flex items-center gap-2 label cursor-pointer">
            <input id="stream-toggle" type="checkbox" bind:checked={streamResponses} class="toggle-switch" aria-label="Enable streaming responses" />
            <span>Stream</span>
          </label>
          {#if socketStatus}
            <span class="state {socketStatus === 'open' ? 'state-ok' : 'state-warn'}">{socketStatus}</span>
          {/if}
          <label for="rag-toggle" class="flex items-center gap-2 label cursor-pointer">
            <input id="rag-toggle" type="checkbox" bind:checked={useRAG} class="toggle-switch" aria-label="Enable RAG (Retrieval Augmented Generation)" />
            <Icon name="database" size={14} />
            <span>RAG</span>
          </label>
          <label for="websearch-toggle" class="flex items-center gap-2 label cursor-pointer">
            <input id="websearch-toggle" type="checkbox" bind:checked={searchWeb} class="toggle-switch" aria-label="Enable web search" />
            <Icon name="search" size={14} />
            <span>Web</span>
          </label>
        </div>

        <div class="flex items-center gap-2">
          <button
            on:click={() => showDocuments = !showDocuments}
            class="btn-secondary"
            aria-expanded={showDocuments}
            aria-controls="documents-panel"
          >
            <Icon name="file" />
            Documents
          </button>
          <button
            on:click={() => showImageGen = !showImageGen}
            class="btn-secondary"
            aria-expanded={showImageGen}
            aria-controls="image-gen-panel"
          >
            <Icon name="image" />
            Image
          </button>
        </div>
      </div>
    </section>

    <!-- The record: what was asked, what came back -->
    <section class="panel flex flex-col overflow-hidden" aria-label="Session record">
      <div class="panel-head">
        <h3 class="text-sm font-medium text-ink">Record</h3>
        <span class="meta">{messages.length} {messages.length === 1 ? 'entry' : 'entries'}</span>
      </div>

      <div class="scroll px-5 py-4 space-y-5 overflow-y-auto max-h-[52vh] min-h-[280px]" role="log" aria-live="polite">
        {#if messages.length === 0}
          <div class="py-10">
            <p class="display text-lg text-ink">The floor is open.</p>
            <p class="text-sm text-ink-2 max-w-[46ch] mt-2 leading-relaxed">
              Seated models answer independently, then vote. The weighted verdict and the dissent stay on the record.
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
                <div class="msg-answer">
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
                      aria-controls="response-details"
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
            <span class="text-sm">Congress is deliberating.</span>
          </div>
        {/if}
      </div>
    </section>

    <!-- The composer -->
    <section class="panel p-4" aria-label="Composer">
      <div class="flex gap-3">
        <div class="flex-1 space-y-2">
          <textarea
            bind:value={prompt}
            on:keydown={handleKeydown}
            placeholder="Put the question to the chamber"
            class="input-field resize-none h-20"
            disabled={isLoading || (!(mode === 'deliberation' && triad) && selectedModels.length === 0)}
            aria-describedby="input-help"
          />
          {#if !(mode === 'deliberation' && triad) && selectedModels.length === 0}
            <p class="text-xs text-brass" role="alert">
              Seat at least one model to open the floor.
            </p>
          {/if}
        </div>

        <div class="flex flex-col gap-2">
          <VoiceInput
            onTranscription={handleVoiceTranscription}
            disabled={isLoading || selectedModels.length === 0}
          />
          <button
            on:click={sendMessage}
            disabled={!canSend}
            class="btn-primary flex-1"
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
      </div>
    </section>
  </div>

  <!-- The rail: the division, always visible -->
  <aside class="panel p-5 space-y-4 lg:sticky lg:top-20" aria-label="The tally">
    <div class="flex items-center justify-between gap-2">
      <h3 class="text-sm font-medium text-ink">The tally</h3>
      <SeatedRow total={council} filled={tally.length} label={`${tally.length} of ${council} members have voted`} />
    </div>

    {#if tallySorted.length > 0}
      <div>
        <p class="figure text-2xl text-ink">{(confidence * 100).toFixed(1)}<span class="text-sm text-ink-3">%</span></p>
        <p class="meta mt-1">confidence in the verdict</p>
      </div>

      <ul class="space-y-3">
        {#each tallySorted as [name, data]}
          {@const isLeader = name === leader}
          <li>
            <div class="flex items-baseline justify-between gap-2">
              <span class="text-xs text-ink truncate {isLeader ? 'font-medium' : ''}">{name}</span>
              <span class="figure-s {isLeader ? 'text-brass' : 'text-ink-3'}">{((data?.weight || 0) * 100).toFixed(1)}%</span>
            </div>
            <div class="tally-track mt-1">
              <div class="tally-fill" class:leading={isLeader} style="width: {Math.max(0, (data?.weight || 0) * 100)}%"></div>
            </div>
          </li>
        {/each}
      </ul>

      <button on:click={() => showResponses = true} class="btn-secondary w-full" aria-controls="response-details">
        <Icon name="file" />
        Read the full record
      </button>
    {:else}
      <p class="text-sm text-ink-2 leading-relaxed">
        No division yet. Send a question and each seated model casts a weighted vote.
      </p>
      <p class="meta">{council} {council === 1 ? 'member' : 'members'} ready</p>
    {/if}
  </aside>
</div>

<!-- Response Details Drawer -->
{#if showResponses && currentResult}
  <button
    class="drawer-backdrop"
    on:click={toggleResponsesView}
    on:keydown={(e) => e.key === 'Escape' && toggleResponsesView()}
    aria-label="Close details panel"
  ></button>
  <div class="drawer" id="response-details">
    <div class="p-6 space-y-6">
      <div class="flex items-start justify-between gap-4 pb-4 border-b border-line">
        <div>
          <p class="eyebrow">Session record</p>
          <h2 class="text-lg font-medium text-ink mt-1">How the chamber decided</h2>
        </div>
        <button on:click={toggleResponsesView} class="btn-icon" aria-label="Close details panel">
          <Icon name="x" size={18} />
        </button>
      </div>

      <!-- Deliberation Verdict (4.3.2) -->
      {#if currentResult.mode === 'deliberation'}
        <DeliberationVerdict result={currentResult} />
      {/if}

      <!-- Enhanced pipeline artifacts (3.7.1) -->
      {#if currentResult.mode === 'enhanced' || currentResult.data?.run_id || currentResult.run_id}
        <EnhancedResultPanel result={currentResult} />
      {/if}

      <!-- RAG / web sources (3.7.1) -->
      {#if (currentResult.sources && currentResult.sources.length > 0) || (currentResult.web_search_results && currentResult.web_search_results.length > 0)}
        <SourcesPanel sources={currentResult.sources || []} webSearchResults={currentResult.web_search_results || []} />
      {/if}

      <!-- Stage events (4.2.4) -->
      {#if currentResult.stage_events && currentResult.stage_events.length > 0}
        <section class="panel p-4 space-y-1">
          <h4 class="text-sm font-medium text-ink mb-2 flex items-center gap-2">
            <Icon name="activity" />
            Pipeline stages
          </h4>
          {#each currentResult.stage_events as ev}
            <div class="flex items-start gap-2">
              <span class="figure-s text-brass shrink-0">{ev.stage}</span>
              <span class="meta">{ev.message}</span>
            </div>
          {/each}
        </section>
      {/if}

      <!-- Vote Breakdown -->
      {#if currentResult.vote_breakdown || currentResult.confidence}
        <VoteBreakdown
          voteBreakdown={currentResult.vote_breakdown || {}}
          confidence={currentResult.confidence || 0}
          semanticConfidence={currentResult.semantic_confidence}
          semanticVote={currentResult.semantic_vote || null}
        />
      {/if}

      <!-- Individual Model Responses -->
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

<!-- Documents Panel -->
{#if showDocuments}
  <button
    class="drawer-backdrop"
    on:click={() => showDocuments = false}
    on:keydown={(e) => e.key === 'Escape' && (showDocuments = false)}
    aria-label="Close documents panel"
  ></button>
  <div class="drawer" id="documents-panel">
    <div class="p-6 space-y-6">
      <div class="flex items-start justify-between gap-4 pb-4 border-b border-line">
        <div>
          <p class="eyebrow">Grounding</p>
          <h2 class="text-lg font-medium text-ink mt-1">Documents on file</h2>
        </div>
        <button on:click={() => showDocuments = false} class="btn-icon" aria-label="Close documents panel">
          <Icon name="x" size={18} />
        </button>
      </div>

      <div>
        <h3 class="text-sm font-medium text-ink mb-3">Add a document</h3>
        <DocumentUpload onUploadComplete={handleDocumentUpload} />
      </div>

      <div>
        <DocumentList
          onDocumentDeleted={handleDocumentDeleted}
          refreshTrigger={documentsRefresh}
          {selectedDocuments}
          onSelectionChanged={() => {}}
        />
      </div>
    </div>
  </div>
{/if}

<!-- Image Generation Panel -->
{#if showImageGen}
  <button
    class="drawer-backdrop"
    on:click={() => showImageGen = false}
    on:keydown={(e) => e.key === 'Escape' && (showImageGen = false)}
    aria-label="Close image generation panel"
  ></button>
  <div class="drawer" id="image-gen-panel">
    <div class="p-6 space-y-6">
      <div class="flex items-start justify-between gap-4 pb-4 border-b border-line">
        <div>
          <p class="eyebrow">Illustration</p>
          <h2 class="text-lg font-medium text-ink mt-1">Generate an image</h2>
        </div>
        <button on:click={() => showImageGen = false} class="btn-icon" aria-label="Close image generation panel">
          <Icon name="x" size={18} />
        </button>
      </div>

      <div class="space-y-4">
        <div>
          <label for="image-prompt" class="label block mb-2">Image prompt</label>
          <textarea
            id="image-prompt"
            bind:value={imageGenPrompt}
            placeholder="Describe the image you want to generate"
            class="input-field resize-none h-32"
            disabled={isGeneratingImage}
          />
        </div>

        <button
          on:click={generateImage}
          disabled={isGeneratingImage || !imageGenPrompt.trim()}
          class="btn-primary w-full"
        >
          {#if isGeneratingImage}
            <Icon name="clock" className="spinner" />
            Generating
          {:else}
            <Icon name="image" />
            Generate image
          {/if}
        </button>
      </div>

      {#if generatedImage}
        <div class="pt-2 border-t border-line">
          <h3 class="text-sm font-medium text-ink mb-3">Result</h3>
          <ImageDisplay
            imageUrl={generatedImage.url}
            prompt={generatedImage.prompt}
            metadata={generatedImage.metadata}
          />
        </div>
      {/if}
    </div>
  </div>
{/if}
