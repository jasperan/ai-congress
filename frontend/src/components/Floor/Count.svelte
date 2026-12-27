<script>
  // The division: every bloc, its members and its share of the vote.
  import { seatLabel, shadeOf } from '../../lib/session.js'

  export let result

  const ONE_VOTE = { multi_request: 'One answer, one vote.', hybrid: 'One answer, one vote.', personality: 'One voice, one vote, all from the same model.' }

  $: names = (voters) => voters.map((v) => seatLabel(v)).map((l) => l.title).join(', ')
  $: weighted = new Set(result.weights || []).size > 1
</script>

<ol class="count">
  {#each result.blocs as bloc, i}
    <li class:lead={i === 0 && result.outcome !== 'tie'}>
      <p class="decision">{bloc.decision || 'No clear vote'}</p>
      <div class="track" aria-hidden="true"><span style:width="{bloc.share * 100}%" style:opacity={shadeOf(result, i)}></span></div>
      <p class="figure tally">{bloc.voters.length}</p>
      <p class="voters">{names(bloc.voters)}</p>
    </li>
  {/each}
</ol>
<p class="meta mt-3">
  {weighted ? 'Bars show votes weighted by measured accuracy.' : ONE_VOTE[result.mode] || 'One model, one vote.'}
  Agreement is not proof: models can share a mistake.
</p>

<style>
  .count {
    list-style: none;
    margin: 0;
    padding: 0;
  }

  li {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 24px;
    gap: 6px 16px;
    align-items: center;
    padding: 14px 0;
    border-top: 1px solid var(--line);
  }

  li:first-child {
    border-top: 0;
    padding-top: 0;
  }

  p {
    margin: 0;
  }

  .decision {
    grid-column: 1 / -1;
    font-weight: 500;
    overflow-wrap: anywhere;
  }

  .track {
    height: 10px;
    background: var(--surface-3);
    border-radius: 2px;
    overflow: hidden;
  }

  .track span {
    display: block;
    height: 100%;
    background: var(--ink);
    transition: width 420ms cubic-bezier(0.22, 1, 0.36, 1);
  }

  .lead .track span {
    background: var(--brass);
  }

  .tally {
    text-align: right;
    font-size: 15px;
  }

  .voters {
    grid-column: 1 / -1;
    font-size: 13px;
    color: var(--ink-2);
    overflow-wrap: anywhere;
  }
</style>
