<script>
  import { onMount } from 'svelte'
  import Icon from '../ui/Icon.svelte'

  export let onDocumentDeleted = () => {}
  export let refreshTrigger = 0
  export let selectedDocuments = []
  export let onSelectionChanged = () => {}

  let documents = []
  let isLoading = false
  let errorMessage = ''

  $: if (refreshTrigger) {
    loadDocuments()
  }

  onMount(() => {
    loadDocuments()
  })

  async function loadDocuments() {
    try {
      isLoading = true
      errorMessage = ''

      const response = await fetch('/api/documents/list')

      if (!response.ok) {
        throw new Error('Failed to load documents')
      }

      const result = await response.json()
      documents = result.documents || []

      isLoading = false
    } catch (error) {
      console.error('Load documents error:', error)
      errorMessage = error.message
      isLoading = false
    }
  }

  async function deleteDocument(documentId) {
    if (!confirm('Are you sure you want to delete this document?')) {
      return
    }

    try {
      const response = await fetch(`/api/documents/${documentId}`, {
        method: 'DELETE'
      })

      if (!response.ok) {
        throw new Error('Failed to delete document')
      }

      // Refresh list
      await loadDocuments()
      onDocumentDeleted()

    } catch (error) {
      console.error('Delete error:', error)
      alert('Failed to delete document')
    }
  }

  function formatDate(dateString) {
    if (!dateString) return 'N/A'
    const date = new Date(dateString)
    return date.toLocaleDateString() + ' ' + date.toLocaleTimeString()
  }
</script>

<div>
  <div class="flex items-baseline justify-between gap-3 mb-3">
    <h3 class="text-sm font-medium text-ink">Documents on file ({documents.length})</h3>
    <button on:click={loadDocuments} disabled={isLoading} class="btn-ghost h-8 px-2" title="Refresh list">
      <Icon name="refresh" size={14} className={isLoading ? 'spinner' : ''} />
      <span class="text-xs">Refresh</span>
    </button>
  </div>

  {#if isLoading && documents.length === 0}
    <p class="text-sm text-ink-2 flex items-center gap-2 py-6">
      <Icon name="refresh" className="spinner" />
      Reading the file list.
    </p>
  {:else if errorMessage}
    <div class="border-l-2 border-line-strong pl-3 py-1">
      <p class="text-sm text-ink">{errorMessage}</p>
    </div>
  {:else if documents.length === 0}
    <div class="panel p-6 text-center">
      <p class="text-sm text-ink-2">No documents on file. Add one above to ground the answers.</p>
    </div>
  {:else}
    <ul class="space-y-2">
      {#each documents as doc}
        <li class="panel p-4">
          <div class="flex items-start gap-3">
            <input
              type="checkbox"
              checked={selectedDocuments.includes(doc.document_id)}
              on:change={() => {
                if (selectedDocuments.includes(doc.document_id)) {
                  selectedDocuments = selectedDocuments.filter(id => id !== doc.document_id)
                } else {
                  selectedDocuments = [...selectedDocuments, doc.document_id]
                }
                onSelectionChanged()
              }}
              class="mt-1 w-4 h-4 accent-[var(--brass)] cursor-pointer"
              aria-label={`Select ${doc.metadata?.filename || doc.document_id}`}
            />
            <Icon name="file" className="mt-0.5 shrink-0 text-ink-3" />
            <div class="flex-1 min-w-0">
              <p class="text-sm text-ink truncate">{doc.metadata?.filename || doc.document_id}</p>
              <div class="flex flex-wrap items-center gap-3 mt-1">
                <span class="meta">{doc.chunk_count} chunks</span>
                {#if doc.created_at}
                  <span class="meta">{formatDate(doc.created_at)}</span>
                {/if}
              </div>
            </div>
            <button
              on:click={() => deleteDocument(doc.document_id)}
              class="btn-icon hover-alert"
              title="Delete document"
              aria-label="Delete document"
            >
              <Icon name="trash" size={16} />
            </button>
          </div>
        </li>
      {/each}
    </ul>
  {/if}
</div>
