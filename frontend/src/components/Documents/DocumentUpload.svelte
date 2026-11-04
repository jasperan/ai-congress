<script>
  import Icon from '../ui/Icon.svelte'

  export let onUploadComplete = (result) => {}

  let isDragging = false
  let isUploading = false
  let uploadProgress = 0
  let errorMessage = ''
  let fileInput

  function handleDragOver(event) {
    event.preventDefault()
    isDragging = true
  }

  function handleDragLeave() {
    isDragging = false
  }

  function handleDrop(event) {
    event.preventDefault()
    isDragging = false

    const files = event.dataTransfer.files
    if (files.length > 0) {
      uploadFile(files[0])
    }
  }

  function handleFileSelect(event) {
    const files = event.target.files
    if (files.length > 0) {
      uploadFile(files[0])
    }
  }

  async function uploadFile(file) {
    try {
      isUploading = true
      errorMessage = ''
      uploadProgress = 0

      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch('/api/documents/upload', {
        method: 'POST',
        body: formData
      })

      uploadProgress = 100

      if (!response.ok) {
        throw new Error('Upload failed')
      }

      const result = await response.json()

      if (result.success) {
        onUploadComplete(result)
      } else {
        errorMessage = result.error || 'Upload failed'
      }

      isUploading = false

      // Reset file input
      if (fileInput) {
        fileInput.value = ''
      }

    } catch (error) {
      console.error('Upload error:', error)
      errorMessage = error.message || 'Failed to upload document'
      isUploading = false
    }
  }

  function triggerFileSelect() {
    fileInput?.click()
  }
</script>

<div>
  <div
    class="border border-dashed rounded-xl p-8 text-center cursor-pointer transition-colors
           {isDragging ? 'border-brass bg-brass-soft' : 'border-line-strong hover:border-ink-3'}
           {isUploading ? 'opacity-60 cursor-not-allowed' : ''}"
    on:dragover={handleDragOver}
    on:dragleave={handleDragLeave}
    on:drop={handleDrop}
    on:click={triggerFileSelect}
    on:keydown={(e) => (e.key === 'Enter' || e.key === ' ') && triggerFileSelect()}
    role="button"
    tabindex="0"
    aria-label="Upload document"
  >
    <input
      bind:this={fileInput}
      type="file"
      on:change={handleFileSelect}
      accept=".pdf,.docx,.txt,.pptx,.csv,.json,.md,.xlsx"
      style="display: none"
    />

    {#if isUploading}
      <div class="flex flex-col items-center gap-2">
        <Icon name="refresh" size={18} className="spinner text-ink-2" />
        <p class="text-sm text-ink">Processing the document</p>
        {#if uploadProgress > 0}
          <div class="tally-track w-40 mt-1">
            <div class="tally-fill leading" style="width: {uploadProgress}%"></div>
          </div>
        {/if}
      </div>
    {:else}
      <Icon name="upload" size={18} className="mx-auto text-ink-3" />
      <p class="text-sm text-ink mt-2">Drop a document here, or browse</p>
      <p class="meta mt-1">PDF · DOCX · TXT · PPTX · CSV · JSON · MD · XLSX</p>
    {/if}
  </div>

  {#if errorMessage}
    <div class="border-l-2 border-line-strong pl-3 py-2 mt-3 flex items-start gap-2">
      <Icon name="alert" size={14} className="mt-0.5 shrink-0 text-ink-3" />
      <p class="text-sm text-ink">{errorMessage}</p>
    </div>
  {/if}
</div>
