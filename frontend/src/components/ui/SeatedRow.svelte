<script>
  // The product's signature: one small vertical bar per seat in the council,
  // filled when that member has voted. Repeats in the header, the tally and
  // the control room so the same motif carries the identity.
  export let total = 0
  export let filled = 0
  export let leading = -1
  export let label = ''
</script>

<span class="seated-row" role="img" aria-label={label || `${filled} of ${total} seated`}>
  {#each Array(Math.max(0, Math.min(total, 48))) as _, i}
    <span class="seat" class:filled={i < filled} class:leading={i === leading}></span>
  {/each}
</span>
