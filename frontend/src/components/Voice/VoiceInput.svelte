<script>
  import { onDestroy } from 'svelte'
  import Icon from '../ui/Icon.svelte'

  export let onTranscription = (text) => {}
  export let disabled = false

  let isRecording = false
  let mediaRecorder = null
  let audioChunks = []
  let errorMessage = ''
  let isProcessing = false

  async function startRecording() {
    try {
      errorMessage = ''
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })

      mediaRecorder = new MediaRecorder(stream)
      audioChunks = []

      mediaRecorder.addEventListener('dataavailable', event => {
        audioChunks.push(event.data)
      })

      mediaRecorder.addEventListener('stop', async () => {
        const audioBlob = new Blob(audioChunks, { type: 'audio/wav' })
        await transcribeAudio(audioBlob)

        // Stop all tracks
        stream.getTracks().forEach(track => track.stop())
      })

      mediaRecorder.start()
      isRecording = true
    } catch (error) {
      console.error('Error accessing microphone:', error)
      errorMessage = 'Could not access microphone. Please check permissions.'
    }
  }

  function stopRecording() {
    if (mediaRecorder && isRecording) {
      mediaRecorder.stop()
      isRecording = false
    }
  }

  async function transcribeAudio(audioBlob) {
    try {
      isProcessing = true
      errorMessage = ''

      const formData = new FormData()
      formData.append('file', audioBlob, 'recording.wav')

      const response = await fetch('/api/audio/transcribe', {
        method: 'POST',
        body: formData
      })

      if (!response.ok) {
        throw new Error('Transcription failed')
      }

      const result = await response.json()

      if (result.success && result.text) {
        onTranscription(result.text)
      } else {
        errorMessage = 'No transcription received'
      }

      isProcessing = false
    } catch (error) {
      console.error('Transcription error:', error)
      errorMessage = 'Failed to transcribe audio'
      isProcessing = false
    }
  }

  function toggleRecording() {
    if (isRecording) {
      stopRecording()
    } else {
      startRecording()
    }
  }

  onDestroy(() => {
    if (isRecording) {
      stopRecording()
    }
  })
</script>

<div class="space-y-1">
  <button
    on:click={toggleRecording}
    disabled={disabled || isProcessing}
    class="btn-secondary w-full px-0 {isRecording ? 'border-brass text-brass' : ''}"
    title={isRecording ? 'Stop recording' : 'Start voice input'}
    aria-pressed={isRecording}
    aria-label={isRecording ? 'Stop voice input' : 'Start voice input'}
  >
    {#if isProcessing}
      <Icon name="refresh" className="spinner" />
    {:else if isRecording}
      <span class="inline-block w-2.5 h-2.5 rounded-[1px] bg-brass"></span>
    {:else}
      <Icon name="mic" />
    {/if}
  </button>

  {#if isRecording}
    <p class="meta text-brass text-center">Recording</p>
  {:else if isProcessing}
    <p class="meta text-center">Transcribing</p>
  {/if}

  {#if errorMessage}
    <p class="meta leading-tight">{errorMessage}</p>
  {/if}
</div>
