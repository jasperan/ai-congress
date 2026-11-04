<script>
  // EnhancedResultPanel — surfaces the enhanced pipeline's observability
  // artifacts (3.7.1): minority report, decision explanation, performance
  // profile waterfall, and the run's event log.
  import Icon from '../ui/Icon.svelte'

  export let result = null

  $: data = result?.data || result || {}
  $: minority = data.minority_report || {}
  $: explanation = data.decision_explanation || ''
  $: profile = data.performance_profile || {}
  $: eventLog = data.event_log || []
  $: reasoningMode = data.reasoning_mode || ''
  $: duration = data.duration_seconds || 0
  $: precedent = data.precedent || null

  $: stages = profile.stages || []
  $: slowest = profile.slowest_stage || ''
  $: totalMs = profile.total_ms || 0

  $: minorityText = minority.summary || minority.text || ''
  $: minorityModels = minority.minority_models || []
  $: maxStageMs = Math.max(1, ...stages.map(s => s.duration_ms || 0))
</script>

<div class="space-y-4">
  {#if reasoningMode || duration}
    <div class="flex flex-wrap items-center gap-2">
      {#if reasoningMode}
        <span class="state state-brass">reasoning · {reasoningMode}</span>
      {/if}
      <span class="state">
        <Icon name="clock" size={12} />
        {duration.toFixed(1)}s
      </span>
    </div>
  {/if}

  <!-- Minority report: the dissenting voice stays on the page -->
  {#if minorityText}
    <section class="border-l-2 border-line-strong pl-4" aria-label="Minority report">
      <h4 class="text-sm font-medium text-ink">Minority report</h4>
      {#if minorityModels.length > 0}
        <p class="meta mt-1">Raised by {minorityModels.join(', ')}</p>
      {/if}
      <p class="text-sm text-ink-2 whitespace-pre-wrap leading-relaxed mt-2">{minorityText}</p>
    </section>
  {/if}

  {#if explanation}
    <section class="panel" aria-label="Decision explanation">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink">Decision explanation</h4>
      </div>
      <p class="p-5 text-sm text-ink-2 whitespace-pre-wrap leading-relaxed">{explanation}</p>
    </section>
  {/if}

  {#if precedent && precedent.cited}
    <section class="panel" aria-label="Precedent cited">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink flex items-center gap-2">
          <Icon name="scale" />
          Precedent cited
        </h4>
        <span class="meta">stare decisis</span>
      </div>
      <p class="p-5 text-sm text-ink-2">
        {precedent.question || 'Prior ruling'} — action: {precedent.action || 'cited'}
      </p>
    </section>
  {/if}

  <!-- Pipeline profile -->
  {#if stages.length > 0}
    <section class="panel" aria-label="Pipeline profile">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink">Pipeline profile</h4>
        <span class="meta">total {(totalMs / 1000).toFixed(1)}s{slowest ? ` · bottleneck ${slowest}` : ''}</span>
      </div>
      <div class="p-5 space-y-2">
        {#each stages as stage}
          {@const isSlowest = stage.name === slowest}
          <div class="grid grid-cols-[minmax(0,160px)_minmax(0,1fr)_56px] items-center gap-3">
            <span class="text-xs text-ink-2 truncate text-right">{stage.name}</span>
            <div class="tally-track">
              <div
                class="tally-fill"
                class:leading={isSlowest}
                style="width: {Math.max(2, ((stage.duration_ms || 0) / maxStageMs) * 100)}%"
              ></div>
            </div>
            <span class="figure-s text-ink-3 text-right">{((stage.duration_ms || 0) / 1000).toFixed(1)}s</span>
          </div>
        {/each}
      </div>
    </section>
  {/if}

  <!-- Event log -->
  {#if eventLog.length > 0}
    <section class="panel" aria-label="Event log">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink">Event log</h4>
        <span class="meta">{eventLog.length} events</span>
      </div>
      <ol class="record px-5 py-2 scroll max-h-56 overflow-y-auto">
        {#each eventLog as event, i}
          <li>
            <span class="record-num">{String(i + 1).padStart(2, '0')}</span>
            <div class="min-w-0 flex flex-wrap items-baseline gap-x-2">
              <span class="figure-s text-brass">{event.event_type}</span>
              <span class="meta break-words">{event.detail || event.message || ''}</span>
            </div>
          </li>
        {/each}
      </ol>
    </section>
  {/if}
</div>
