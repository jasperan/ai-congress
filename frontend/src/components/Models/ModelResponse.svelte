<script>
  export let response
  export let index = 0

  $: isSuccess = response.success
  $: modelName = response.personality_name || response.model || 'Unknown'
  $: content = response.response || response.error || 'No response'
  $: temperature = response.temperature || null
</script>

<div class="panel p-4 space-y-3">
  <div class="flex items-baseline justify-between gap-3">
    <div class="flex items-baseline gap-3 min-w-0">
      <span class="figure-s text-ink-3">{String(index + 1).padStart(2, '0')}</span>
      <h4 class="text-sm font-medium text-ink truncate">{modelName}</h4>
      {#if temperature !== null}
        <span class="figure-s text-ink-3">temp {temperature}</span>
      {/if}
    </div>
    <span class="state {isSuccess ? 'state-ok' : 'state-alert'}">
      {isSuccess ? 'answered' : 'failed'}
    </span>
  </div>

  {#if isSuccess}
    <div class="bg-surface-2 border border-line rounded-lg p-4">
      <p class="text-sm text-ink leading-relaxed whitespace-pre-wrap">{content}</p>
    </div>
  {:else}
    <div class="bg-surface-2 border-l-2 border-line-strong pl-3 py-2">
      <p class="text-sm text-ink">{content}</p>
    </div>
  {/if}

  {#if isSuccess}
    <div class="flex items-center justify-between gap-3 pt-2 border-t border-line">
      <span class="meta">{content.length} chars</span>
      {#if response.weight}
        <span class="figure-s text-ink-2">weight {(response.weight * 100).toFixed(1)}%</span>
      {/if}
    </div>
  {/if}
</div>
