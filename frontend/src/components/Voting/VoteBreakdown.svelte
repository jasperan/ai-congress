<script>
  import Icon from '../ui/Icon.svelte'

  export let voteBreakdown = {}
  export let confidence = 0
  export let semanticConfidence = null
  export let semanticVote = null

  $: votes = Object.entries(voteBreakdown)
  $: leader = votes.length > 0
    ? [...votes].sort((a, b) => (b[1]?.weight || 0) - (a[1]?.weight || 0))[0][0]
    : ''
  $: confidenceLevel = confidence > 0.8 ? 'high' : confidence > 0.6 ? 'medium' : 'low'
  $: semanticLevel = semanticConfidence !== null
    ? (semanticConfidence > 0.8 ? 'high' : semanticConfidence > 0.6 ? 'medium' : 'low')
    : null
  $: showSemanticWarning = semanticConfidence !== null && semanticConfidence < 0.6

  // Semantic vote data
  $: clusters = semanticVote?.clusters || []
  $: debateTriggered = semanticVote?.debate_triggered || false
  $: debateRounds = semanticVote?.debate_rounds || 0
  $: debateTranscript = semanticVote?.debate_transcript || []
  $: convictionScores = semanticVote?.conviction_scores || {}
  $: dissentingSummary = semanticVote?.dissenting_summary || ''
  $: winningModel = semanticVote?.winning_model || ''

  let showDebateTranscript = false
</script>

<div class="space-y-6">
  <!-- The division: each seat, its weight, its vote -->
  <section class="panel" aria-label="Vote breakdown">
    <div class="panel-head">
      <div>
        <p class="eyebrow">Division</p>
        <h3 class="display text-lg text-ink mt-1">The weighted tally</h3>
      </div>
      <div class="text-right">
        <p class="figure text-xl text-ink">{(confidence * 100).toFixed(1)}<span class="text-sm text-ink-3">%</span></p>
        <p class="meta">{confidenceLevel} confidence</p>
      </div>
    </div>

    <div class="p-5 space-y-5">
      <div class="tally-track">
        <div class="tally-fill leading" style="width: {Math.min(100, confidence * 100)}%"></div>
      </div>

      {#if semanticConfidence !== null}
        <div>
          <div class="flex items-baseline justify-between gap-2">
            <span class="label">Semantic agreement</span>
            <span class="figure-s text-ink-2">{(semanticConfidence * 100).toFixed(1)}% · {semanticLevel}</span>
          </div>
          <div class="tally-track mt-1.5">
            <div class="tally-fill" style="width: {Math.min(100, semanticConfidence * 100)}%"></div>
          </div>
        </div>
      {/if}

      {#if showSemanticWarning}
        <div class="border-l-2 border-line-strong pl-3 py-1 flex items-start gap-2">
          <Icon name="alert" size={14} className="mt-1 shrink-0 text-ink-3" />
          <div>
            <p class="text-sm text-ink">Low semantic agreement</p>
            <p class="text-xs text-ink-2 mt-0.5">
              Responses differ in meaning even where the votes agreed. Read the individual responses before trusting the tally.
            </p>
          </div>
        </div>
      {/if}

      {#if votes.length > 0}
        <ul class="space-y-3">
          {#each votes as [model, data]}
            {@const isLeader = model === leader}
            <li class="tally-row">
              <div class="min-w-0">
                <p class="text-sm text-ink truncate mb-1.5 {isLeader ? 'font-medium' : ''}">{model}</p>
                <div class="tally-track">
                  <div class="tally-fill" class:leading={isLeader} style="width: {Math.min(100, (data?.weight || 0) * 100)}%"></div>
                </div>
              </div>
              <p class="figure text-xs text-right {isLeader ? 'text-brass' : 'text-ink-3'}">
                {(data?.weight * 100).toFixed(1)}%
              </p>
            </li>
          {/each}
        </ul>
      {:else if clusters.length === 0}
        <p class="text-sm text-ink-2">No vote data yet. Send a question to see the division.</p>
      {/if}
    </div>
  </section>

  <!-- Semantic clusters -->
  {#if clusters.length > 0}
    <section class="panel" aria-label="Semantic clusters">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink flex items-center gap-2">
          <Icon name="layers" />
          Semantic clusters
        </h4>
        <span class="meta">{clusters.length}</span>
      </div>

      <ol class="record px-5 py-2">
        {#each clusters as cluster, i}
          {@const isWinner = cluster.models?.includes(winningModel)}
          <li>
            <span class="record-num">{String(i + 1).padStart(2, '0')}</span>
            <div class="min-w-0 space-y-2">
              <div class="flex items-baseline justify-between gap-2">
                <span class="text-sm text-ink">{cluster.label || `Cluster ${cluster.id}`}</span>
                <span class="meta">{cluster.models?.length || 0} model{(cluster.models?.length || 0) === 1 ? '' : 's'}{isWinner ? ' · carried' : ''}</span>
              </div>

              <div class="flex flex-wrap gap-1.5">
                {#each (cluster.models || []) as model}
                  <span class="state {model === winningModel ? 'state-brass' : ''}">
                    {model}{#if convictionScores[model]} <span class="opacity-70">{convictionScores[model].toFixed(2)}×</span>{/if}
                  </span>
                {/each}
              </div>

              {#if cluster.key_claims && cluster.key_claims.length > 0}
                <ul class="space-y-1">
                  {#each cluster.key_claims as claim}
                    <li class="text-xs text-ink-2 leading-relaxed flex gap-2">
                      <span class="text-ink-3 shrink-0">—</span>
                      <span>{claim}</span>
                    </li>
                  {/each}
                </ul>
              {/if}
            </div>
          </li>
        {/each}
      </ol>
    </section>
  {/if}

  <!-- Debate escalation -->
  {#if debateTriggered}
    <section class="panel" aria-label="Debate escalation">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink flex items-center gap-2">
          <Icon name="message" />
          Debate escalation
        </h4>
        <span class="state state-warn">{debateRounds} round{debateRounds === 1 ? '' : 's'}</span>
      </div>

      <div class="p-5 space-y-3">
        <p class="text-sm text-ink-2 leading-relaxed">
          Consensus stayed below threshold. Models debated for {debateRounds} round{debateRounds === 1 ? '' : 's'} under escalating commitment pressure.
        </p>

        {#if dissentingSummary}
          <div class="border-l-2 border-line-strong pl-3">
            <p class="meta">Dissenting view</p>
            <p class="text-sm text-ink mt-1">{dissentingSummary}</p>
          </div>
        {/if}

        {#if debateTranscript.length > 0}
          <button
            on:click={() => showDebateTranscript = !showDebateTranscript}
            class="btn-ghost h-8 px-2 -ml-2"
            aria-expanded={showDebateTranscript}
          >
            <Icon name="chevron" size={14} className={showDebateTranscript ? 'rotate-90 transition-transform' : 'transition-transform'} />
            {showDebateTranscript ? 'Hide' : 'Show'} debate transcript
          </button>

          {#if showDebateTranscript}
            <ol class="record">
              {#each debateTranscript as entry, i}
                <li>
                  <span class="record-num">R{entry.round || i + 1}</span>
                  <div class="min-w-0">
                    <div class="flex items-baseline justify-between gap-2">
                      <span class="text-xs text-ink">{entry.model || 'Unknown'}</span>
                      {#if entry.indecisive}
                        <span class="state state-warn">indecisive</span>
                      {/if}
                    </div>
                    <p class="text-sm text-ink-2 leading-relaxed mt-1">{entry.response || entry.content || ''}</p>
                  </div>
                </li>
              {/each}
            </ol>
          {/if}
        {/if}
      </div>
    </section>
  {/if}

  <!-- Conviction scores -->
  {#if Object.keys(convictionScores).length > 0}
    <section class="panel" aria-label="Conviction scores">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink">Conviction</h4>
        <span class="meta">position held across rounds</span>
      </div>
      <ul class="p-5 grid grid-cols-2 sm:grid-cols-3 gap-x-6 gap-y-2">
        {#each Object.entries(convictionScores) as [model, score]}
          <li class="flex items-baseline justify-between gap-2">
            <span class="text-xs text-ink-2 truncate">{model}</span>
            <span class="figure-s {score > 1.0 ? 'text-brass' : 'text-ink-3'}">{score.toFixed(2)}×</span>
          </li>
        {/each}
      </ul>
    </section>
  {/if}

  <p class="meta flex items-start gap-2">
    <Icon name="info" size={14} className="mt-0.5 shrink-0" />
    <span>
      {#if clusters.length > 0}
        Semantic voting groups responses by meaning with an LLM judge. Conviction rewards members that hold a consistent position across debate rounds.
      {:else}
        Votes are weighted by model accuracy from MMLU benchmarks; stronger models carry more of the verdict.
      {/if}
    </span>
  </p>
</div>
