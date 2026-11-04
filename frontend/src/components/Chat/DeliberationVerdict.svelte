<script>
  // DeliberationVerdict — renders the 3-round council verdict structure (4.3.2):
  // Question-Reframing Warning, Unresolved Questions, Recommended Next Steps,
  // Steelmanned Dissent, Final Positions (with evidence alignment), and the
  // Weighted Majority winner, plus Round-2 engagement compliance stats.
  import Icon from '../ui/Icon.svelte'

  export let result = null

  $: verdict = result?.verdict || ''
  $: restate = result?.restate || null
  $: dissentReport = result?.dissent_report || null
  $: steelman = result?.steelman || []
  $: finalPositions = result?.responses || []
  $: rounds = result?.rounds || []
  $: engagement = result?.engagement_compliance || null
  $: metadata = result?.metadata || {}
  $: finalAnswer = result?.final_answer || ''
  $: confidence = result?.confidence || 0

  $: restateWarning = restate?.warning || ''
  $: restates = restate?.restates || []
  $: alternativeFramings = restates.filter(r => r.alt_framing)

  // Engagement compliance summary
  $: compliancePct = engagement && engagement.total
      ? Math.round((engagement.compliant / engagement.total) * 100)
      : null

  // Evidence alignment reads as a state, not a colour
  function alignmentState(score) {
    if (score == null) return ''
    if (score >= 0.7) return 'state-ok'
    if (score >= 0.4) return 'state-warn'
    return 'state-alert'
  }

  function roundLabel(name) {
    return { round1: 'Round 1 — Independent analysis', round2: 'Round 2 — Cross-examination', round3: 'Round 3 — Final position', steelman: 'Steelmanned dissent' }[name] || name
  }
</script>

<div class="space-y-6">
  <!-- Verdict header -->
  <div class="flex items-end justify-between flex-wrap gap-3">
    <div>
      <p class="eyebrow">Council verdict</p>
      <h3 class="display text-2xl text-ink mt-1">The chamber ruled.</h3>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      {#if metadata.evidence_grounded}
        <span class="state state-brass">
          <Icon name="globe" size={12} />
          evidence-grounded
        </span>
      {/if}
      {#if compliancePct !== null}
        <span
          class="state {compliancePct === 100 ? 'state-ok' : 'state-warn'}"
          title="Round-2 protocol compliance: each member must engage ≥ {engagement?.min_peers} peers by name"
        >
          {compliancePct}% engaged{engagement?.re_prompted ? ` · ${engagement.re_prompted} re-prompted` : ''}
        </span>
      {/if}
    </div>
  </div>

  <!-- Question-Reframing Warning -->
  {#if restateWarning}
    <section class="border-l-2 border-warn pl-4 space-y-2" aria-label="Question-reframing warning">
      <h4 class="text-sm font-medium text-ink flex items-center gap-2">
        <Icon name="alert" />
        Question-reframing warning
      </h4>
      <p class="text-sm text-ink-2 leading-relaxed">{restateWarning}</p>
      {#if alternativeFramings.length > 0}
        <ol class="record">
          {#each alternativeFramings as r, i}
            <li>
              <span class="record-num">{String(i + 1).padStart(2, '0')}</span>
              <p class="text-sm text-ink-2">
                <span class="text-ink">{r.agent}</span> — {r.alt_framing}
              </p>
            </li>
          {/each}
        </ol>
      {/if}
    </section>
  {/if}

  <!-- Unresolved questions / verdict body -->
  <section class="panel" aria-label="Unresolved questions">
    <div class="panel-head">
      <h4 class="text-sm font-medium text-ink">Unresolved questions</h4>
    </div>
    <div class="p-5">
      {#if verdict}
        {#if verdict.includes('## Unresolved Questions')}
          <p class="text-sm text-ink-2 whitespace-pre-wrap leading-relaxed">{verdict}</p>
        {:else}
          <p class="text-sm text-ink-2 whitespace-pre-wrap leading-relaxed">{finalAnswer}</p>
        {/if}
      {:else}
        <p class="text-sm text-ink-3">No verdict returned.</p>
      {/if}
    </div>
  </section>

  <!-- Weighted majority: the outcome, given the room -->
  {#if finalAnswer}
    <section class="panel border-l-2 border-brass" aria-label="Weighted majority">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink flex items-center gap-2">
          <Icon name="scale" />
          Weighted majority
        </h4>
        <span class="figure text-sm text-brass">{Math.round(confidence * 100)}%</span>
      </div>
      <div class="p-5">
        <p class="text-sm text-ink whitespace-pre-wrap leading-relaxed">{finalAnswer}</p>
        {#if dissentReport}
          <p class="meta mt-3">
            Round-1 agreement {Math.round((dissentReport.agreement_ratio || 0) * 100)}% — consensus ranking is placed last, because where the council disagrees matters more than where it agrees.
          </p>
        {/if}
      </div>
    </section>
  {/if}

  <!-- Steelmanned dissent -->
  {#if steelman && steelman.length > 0}
    <section class="panel" aria-label="Steelmanned dissent">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink">Steelmanned dissent</h4>
        <span class="meta">forced opposition after round 1</span>
      </div>
      <p class="px-5 pt-4 text-xs text-ink-3 leading-relaxed">
        Premature consensus was detected, so these members had to argue the strongest opposing view.
      </p>
      <ol class="record px-5 py-2">
        {#each steelman as item, i}
          <li>
            <span class="record-num">{String(i + 1).padStart(2, '0')}</span>
            <div class="min-w-0">
              <p class="text-xs text-ink">{item.agent || item.role || item.model}</p>
              <p class="text-sm text-ink-2 whitespace-pre-wrap leading-relaxed mt-1">{item.response}</p>
            </div>
          </li>
        {/each}
      </ol>
    </section>
  {/if}

  <!-- Dissent report -->
  {#if dissentReport}
    <p class="meta">
      Round-1 agreement {Math.round((dissentReport.agreement_ratio || 0) * 100)}%{dissentReport.method ? ` · method ${dissentReport.method}` : ''}{dissentReport.premature ? ' · premature consensus' : ''}
    </p>
  {/if}

  <!-- Final positions -->
  {#if finalPositions.length > 0}
    <section class="panel" aria-label="Final positions">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink">Final positions · round 3</h4>
        <span class="meta">{finalPositions.filter(p => p.success).length} submitted</span>
      </div>
      <ol class="record px-5 py-2">
        {#each finalPositions as pos, i}
          {#if pos.success}
            <li>
              <span class="record-num">{String(i + 1).padStart(2, '0')}</span>
              <div class="min-w-0">
                <div class="flex items-baseline justify-between gap-2 flex-wrap">
                  <p class="text-xs text-ink">
                    {pos.agent || pos.role || pos.model}
                    {#if pos.model && pos.model !== (pos.agent || '').split('@')[1]}
                      <span class="text-ink-3">({pos.model})</span>
                    {/if}
                  </p>
                  {#if pos.evidence_alignment != null}
                    <span class="state {alignmentState(pos.evidence_alignment)}">
                      evidence {Math.round(pos.evidence_alignment * 100)}%
                    </span>
                  {/if}
                </div>
                <p class="text-sm text-ink-2 whitespace-pre-wrap leading-relaxed mt-1">{pos.response}</p>
              </div>
            </li>
          {/if}
        {/each}
      </ol>
    </section>
  {/if}

  <!-- Debate transcript, as a bound record -->
  {#if rounds && rounds.length > 0}
    <section class="panel" aria-label="Debate transcript">
      <div class="panel-head">
        <h4 class="text-sm font-medium text-ink">Debate transcript</h4>
        <span class="meta">{rounds.length} rounds</span>
      </div>

      <div class="px-5 py-4 space-y-6">
        {#each rounds as round, ri}
          <div>
            <div class="flex items-baseline justify-between gap-2 pb-2">
              <p class="text-xs font-medium text-ink">{roundLabel(round.name)}</p>
              <span class="figure-s text-ink-3">round {ri + 1}</span>
            </div>
            <ol class="record">
              {#each round.outputs as o, oi}
                {#if o.success}
                  <li>
                    <span class="record-num">{String(oi + 1).padStart(2, '0')}</span>
                    <div class="min-w-0">
                      <div class="flex items-baseline justify-between gap-2 flex-wrap">
                        <p class="text-xs text-ink-2">{o.agent}</p>
                        {#if o.engagement}
                          <span class="state {o.engagement.compliant ? 'state-ok' : 'state-alert'}">
                            {o.engagement.compliant ? 'engaged' : 'not engaged'}{o.engagement.re_prompted ? ' · re-prompted' : ''}
                          </span>
                        {/if}
                      </div>
                      <p class="text-sm text-ink-2 whitespace-pre-wrap leading-relaxed mt-1">{o.response}</p>
                    </div>
                  </li>
                {/if}
              {/each}
            </ol>
          </div>
        {/each}
      </div>
    </section>
  {/if}
</div>
