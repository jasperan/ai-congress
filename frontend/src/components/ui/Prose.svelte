<script>
  // Model output, drawn as elements. Nothing here is inserted as HTML.
  import { blocks } from '../../lib/prose.js'
  import Spans from './Spans.svelte'

  export let text = ''
  $: parsed = blocks(text)
</script>

<div class="prose">
  {#each parsed as block}
    {#if block.kind === 'heading'}
      <h5><Spans spans={block.spans} /></h5>
    {:else if block.kind === 'code'}
      <pre>{block.text}</pre>
    {:else if block.kind === 'list' && block.ordered}
      <ol start={block.start}>{#each block.items as item}<li><Spans spans={item} /></li>{/each}</ol>
    {:else if block.kind === 'list'}
      <ul>{#each block.items as item}<li><Spans spans={item} /></li>{/each}</ul>
    {:else}
      <p><Spans spans={block.spans} /></p>
    {/if}
  {/each}
</div>
