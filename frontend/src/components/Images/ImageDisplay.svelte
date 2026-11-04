<script>
  import Icon from '../ui/Icon.svelte'

  export let imageUrl = ''
  export let prompt = ''
  export let metadata = {}
  export let onClose = () => {}
  export let onDownload = () => {}

  let isLoading = true

  function handleImageLoad() {
    isLoading = false
  }

  function handleImageError() {
    isLoading = false
  }

  function downloadImage() {
    const link = document.createElement('a')
    link.href = imageUrl
    link.download = imageUrl.split('/').pop() || 'generated_image.png'
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    onDownload()
  }
</script>

<div class="space-y-4">
  <div class="relative rounded-xl border border-line bg-surface-2 overflow-hidden min-h-[200px] flex items-center justify-center">
    {#if isLoading}
      <div class="flex flex-col items-center gap-2 py-8">
        <Icon name="refresh" size={18} className="spinner text-ink-2" />
        <p class="meta">Loading image</p>
      </div>
    {/if}

    <img
      src={imageUrl}
      alt={prompt || 'Generated image'}
      on:load={handleImageLoad}
      on:error={handleImageError}
      class:hidden={isLoading}
      class="w-full h-auto max-h-[600px] object-contain block"
      loading="lazy"
    />

    <div class="absolute top-3 right-3 flex gap-2">
      <button on:click={downloadImage} class="btn-icon bg-surface border border-line" title="Download image" aria-label="Download image">
        <Icon name="download" size={16} />
      </button>
      <button on:click={onClose} class="btn-icon bg-surface border border-line" title="Close" aria-label="Close image">
        <Icon name="x" size={16} />
      </button>
    </div>
  </div>

  {#if prompt}
    <section class="panel" aria-label="Image details">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink">Prompt</h4>
        {#if metadata.width && metadata.height}
          <span class="meta">{metadata.width}×{metadata.height}</span>
        {/if}
      </div>
      <p class="p-4 text-sm text-ink leading-relaxed">{prompt}</p>

      {#if metadata.steps || metadata.seed !== null && metadata.seed !== undefined || metadata.negative_prompt}
        <dl class="px-4 pb-4 grid grid-cols-2 gap-x-6 gap-y-2 border-t pt-3">
          {#if metadata.steps}
            <div class="flex items-baseline justify-between gap-2">
              <dt class="meta">Steps</dt>
              <dd class="figure-s text-ink-2">{metadata.steps}</dd>
            </div>
          {/if}
          {#if metadata.seed !== null && metadata.seed !== undefined}
            <div class="flex items-baseline justify-between gap-2">
              <dt class="meta">Seed</dt>
              <dd class="figure-s text-ink-2">{metadata.seed}</dd>
            </div>
          {/if}
          {#if metadata.negative_prompt}
            <div class="col-span-2">
              <dt class="meta">Negative prompt</dt>
              <dd class="text-xs text-ink-2 mt-1 leading-relaxed">{metadata.negative_prompt}</dd>
            </div>
          {/if}
        </dl>
      {/if}
    </section>
  {/if}
</div>
