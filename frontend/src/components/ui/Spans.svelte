<script>
  export let spans = []
</script>

{#each spans as span}{#if span.kind === 'strong'}<strong>{span.text}</strong>{:else if span.kind === 'em'}<em>{span.text}</em>{:else if span.kind === 'code'}<code>{span.text}</code>{:else}{span.text}{/if}{/each}
