<script>
  import SeatedRow from './ui/SeatedRow.svelte'

  export let models = []
  export let selectedModels = []

  $: available = models.length
  $: seated = selectedModels.length
</script>

<section class="masthead" aria-labelledby="assembly-title">
  <div>
    <p class="eyebrow">The deliberation workspace</p>
    <h2 id="assembly-title">More perspectives.<br /><em>A considered answer.</em></h2>
    <p class="masthead-sub">Convene a council of models. Compare their reasoning, weigh the evidence, and keep the dissent in view.</p>
  </div>

  <aside class="seats" aria-label="Current model selection">
    <div class="seats-head">
      <span class="eyebrow">The chamber</span>
      <span class="eyebrow">Ollama · local</span>
    </div>

    <div class="seats-body">
      <div>
        <p class="seats-count text-ink">{seated}</p>
        <p class="meta mt-2">of {available} seated</p>
      </div>
      <SeatedRow total={available} filled={seated} label={`${seated} of ${available} models seated`} />
    </div>

    <div class="seat-chips">
      {#each selectedModels as model}<span>{model}</span>{:else}<span>Select a model to begin</span>{/each}
    </div>

    <p class="meta mt-3">Your selection defines the council.</p>
  </aside>
</section>
