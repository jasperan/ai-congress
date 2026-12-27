<script>
  // SourcesPanel — renders RAG chunk attribution (3.7.1 / 3.6.3):
  // which documents grounded the answer, with similarity + snippet.
  import Icon from '../ui/Icon.svelte'

  export let sources = []
  export let webSearchResults = []

  $: total = sources.length + webSearchResults.length
</script>

{#if total > 0}
  <section class="panel" aria-label="Sources">
    <div class="panel-head">
      <h4 class="text-sm font-medium text-ink flex items-center gap-2">
        <Icon name="file" />
        Sources
      </h4>
      <span class="meta">{total} cited</span>
    </div>

    <div class="px-5 py-4 space-y-5">
      {#if sources.length > 0}
        <div>
          <p class="eyebrow mb-2">Documents on file</p>
          <ol class="record">
            {#each sources as source, i}
              <li>
                <span class="record-num">{String(i + 1).padStart(2, '0')}</span>
                <div class="min-w-0">
                  <div class="flex items-baseline justify-between gap-2">
                    <p class="text-xs text-ink break-all">{source.document_id || `chunk ${i + 1}`}</p>
                    <span class="figure-s text-ink-3 whitespace-nowrap">{Math.round((source.similarity || 0) * 100)}%</span>
                  </div>
                  {#if source.snippet}
                    <p class="text-xs text-ink-2 mt-1 leading-relaxed">{source.snippet}</p>
                  {/if}
                </div>
              </li>
            {/each}
          </ol>
        </div>
      {/if}

      {#if webSearchResults.length > 0}
        <div>
          <p class="eyebrow mb-2">Web search</p>
          <ol class="record">
            {#each webSearchResults as item, i}
              <li>
                <span class="record-num">{String(i + 1).padStart(2, '0')}</span>
                <a
                  href={item.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  class="min-w-0 block group"
                >
                  <p class="text-xs text-ink group-hover:text-brass transition-colors">{item.title}</p>
                  <p class="text-xs text-ink-2 mt-0.5 leading-relaxed">{item.snippet || item.description}</p>
                </a>
              </li>
            {/each}
          </ol>
        </div>
      {/if}
    </div>
  </section>
{/if}
