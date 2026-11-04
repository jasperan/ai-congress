<script>
  // ObservabilityDashboard — the congress "control room" (3.7.5):
  // leaderboard, circuit breakers, calibration, recent runs, event logger.
  import { onMount } from 'svelte'
  import Icon from '../ui/Icon.svelte'

  let summary = null
  let loading = true
  let error = null
  let autoRefresh = true
  let refreshTimer = null

  $: leaderboard = summary?.leaderboard || []
  $: breakers = summary?.circuit_breakers || {}
  $: breakerOpen = summary?.breaker_open_count || 0
  $: calibration = summary?.calibration || {}
  $: runs = summary?.recent_runs || []
  $: eventLogger = summary?.event_logger || {}
  $: calibrationCurves = summary?.calibration_curves || []
  $: domainWinRates = summary?.domain_win_rates || []
  $: moeRouting = summary?.moe_routing || {}
  $: moeEntries = typeof moeRouting === 'object' && moeRouting !== null ? Object.entries(moeRouting) : []

  $: maxWeight = Math.max(0.01, ...leaderboard.map(r => r.weight || 0))
  $: maxParticipation = Math.max(1, ...leaderboard.map(r => r.participations || 0))
  $: maxDomainFeedback = Math.max(1, ...domainWinRates.map(d => d.feedback_count || 0))

  // SVG calibration curve geometry — clip accuracy dots into the visible band
  function curvePoints(points, w = 180, h = 44) {
    if (!points || points.length === 0) return ''
    const maxX = points.length > 1 ? points.length - 1 : 1
    return points
      .map((p, i) => {
        const x = 4 + (i / maxX) * (w - 8)
        const y = h - 4 - (Math.min(1, Math.max(0, p.accuracy || 0)) * (h - 8))
        return `${x.toFixed(1)},${y.toFixed(1)}`
      })
      .join(' ')
  }

  // Per-model calibration digest for the simple list (bin rows → obs + accuracy)
  function calibrationSummary(model) {
    const bins = Object.entries((calibration || {})[model] || {})
    const obs = bins.reduce((acc, [, b]) => acc + Number(b?.total || 0), 0)
    const correct = bins.reduce((acc, [, b]) => acc + Number(b?.correct || 0), 0)
    return { obs, acc: obs > 0 ? correct / obs : 0 }
  }

  function breakerState(state) {
    return { CLOSED: 'state-ok', OPEN: 'state-alert', HALF_OPEN: 'state-warn' }[state] || ''
  }

  async function load() {
    try {
      const response = await fetch('/api/observability/summary')
      if (!response.ok) throw new Error('Failed to load observability summary')
      summary = await response.json()
      error = null
    } catch (e) {
      error = e.message
    } finally {
      loading = false
    }
  }

  onMount(() => {
    load()
    if (autoRefresh) {
      refreshTimer = setInterval(load, 15000)
    }
    return () => {
      if (refreshTimer) clearInterval(refreshTimer)
    }
  })
</script>

<div class="space-y-6">
  <div class="flex items-end justify-between flex-wrap gap-3">
    <div>
      <p class="eyebrow">Control room</p>
      <h2 class="text-2xl font-medium text-ink mt-1 tracking-tight">What the chamber has learned</h2>
    </div>
    <div class="flex items-center gap-4">
      <label class="flex items-center gap-2 label cursor-pointer">
        <input
          type="checkbox"
          bind:checked={autoRefresh}
          on:change={() => {
            if (autoRefresh) refreshTimer = setInterval(load, 15000)
            else if (refreshTimer) clearInterval(refreshTimer)
          }}
          class="toggle-switch"
        />
        <span>Auto-refresh</span>
      </label>
      <button on:click={load} class="btn-secondary" disabled={loading}>
        <Icon name="refresh" className={loading ? 'spinner' : ''} />
        {loading ? 'Refreshing' : 'Refresh'}
      </button>
    </div>
  </div>

  {#if error}
    <div class="border-l-2 border-line-strong pl-3 py-1">
      <p class="text-sm text-ink flex items-center gap-2">
        <Icon name="alert" />
        {error}
      </p>
    </div>
  {/if}

  {#if loading && !summary}
    <div class="flex items-center gap-2 text-ink-2 py-16">
      <Icon name="refresh" className="spinner" />
      <span class="text-sm">Reading the record.</span>
    </div>
  {:else if summary}
    <!-- KPI row: figures first, labels quiet -->
    <div class="grid grid-cols-2 lg:grid-cols-4 gap-4">
      <div class="panel p-5">
        <p class="meta">Models tracked</p>
        <p class="figure text-2xl text-ink mt-1">{leaderboard.length}</p>
      </div>
      <div class="panel p-5">
        <p class="meta">Open breakers</p>
        <p class="figure text-2xl mt-1 {breakerOpen > 0 ? 'text-brass' : 'text-ink'}">{breakerOpen}</p>
      </div>
      <div class="panel p-5">
        <p class="meta">Recent runs</p>
        <p class="figure text-2xl text-ink mt-1">{runs.length}</p>
      </div>
      <div class="panel p-5">
        <p class="meta">Fallback events</p>
        <p class="figure text-2xl text-ink mt-1">{eventLogger.fallback_hits || 0}</p>
        {#if eventLogger.fallback_hits > 0}
          <p class="meta mt-1">Oracle down → JSONL</p>
        {/if}
      </div>
    </div>

    <div class="grid lg:grid-cols-2 gap-6">
      <!-- Leaderboard: the one chart on this screen -->
      <section class="panel" aria-label="Model leaderboard">
        <div class="panel-head">
          <h3 class="text-sm font-medium text-ink">Leaderboard</h3>
          <span class="meta">weight · runs</span>
        </div>
        {#if leaderboard.length === 0}
          <p class="p-5 text-sm text-ink-2">No learning data yet — run a session and the weights will adapt.</p>
        {:else}
          <ol class="p-5 space-y-3">
            {#each leaderboard as row, i}
              <li class="tally-row">
                <div class="min-w-0">
                  <div class="flex items-baseline gap-2">
                    <span class="figure-s text-ink-3 w-4">{i + 1}</span>
                    <p class="text-sm text-ink truncate {i === 0 ? 'font-medium' : ''}">{row.model}</p>
                  </div>
                  <div class="tally-track mt-1.5 ml-6">
                    <div class="tally-fill" class:leading={i === 0} style="width: {Math.max(2, (row.weight / maxWeight) * 100)}%"></div>
                  </div>
                </div>
                <div class="text-right">
                  <p class="figure text-xs {i === 0 ? 'text-brass' : 'text-ink-2'}">{(row.weight * 100).toFixed(0)}</p>
                  <p class="meta">{row.participations} runs</p>
                </div>
              </li>
            {/each}
          </ol>
        {/if}
      </section>

      <!-- Breakers + calibration -->
      <section class="panel" aria-label="Circuit breakers and calibration">
        <div class="panel-head">
          <h3 class="text-sm font-medium text-ink">Circuit breakers</h3>
          <span class="meta">{Object.keys(breakers).length} monitored</span>
        </div>
        <div class="px-5 py-4 space-y-2">
          {#if Object.keys(breakers).length === 0}
            <p class="text-sm text-ink-2">All breakers closed — no model has been failing.</p>
          {:else}
            {#each Object.entries(breakers) as [model, info]}
              <div class="flex items-center justify-between gap-3">
                <p class="text-sm text-ink truncate">{model}</p>
                <div class="flex items-center gap-2">
                  {#if info.last_failure_age_s != null}
                    <span class="figure-s text-ink-3">{Math.round(info.last_failure_age_s)}s ago</span>
                  {/if}
                  <span class="state {breakerState(info.state)}">{info.state.toLowerCase()}</span>
                </div>
              </div>
            {/each}
          {/if}
        </div>

        <div class="panel-head border-t">
          <h3 class="text-sm font-medium text-ink">Calibration</h3>
          <span class="meta">observations</span>
        </div>
        <div class="px-5 py-4 space-y-2">
          {#if Object.keys(calibration).length === 0}
            <p class="text-sm text-ink-2">No calibration observations yet.</p>
          {:else}
            {#each Object.entries(calibration) as [model]}
              {@const s = calibrationSummary(model)}
              <div class="flex items-center justify-between gap-3">
                <p class="text-sm text-ink truncate">{model}</p>
                <div class="flex items-center gap-3">
                  {#if s.obs > 0}<span class="figure-s text-ink-2">{Math.round(s.acc * 100)}% acc</span>{/if}
                  <span class="meta">{s.obs} obs</span>
                </div>
              </div>
            {/each}
          {/if}
        </div>
      </section>
    </div>

    <div class="grid lg:grid-cols-2 gap-6">
      <!-- Calibration curves -->
      <section class="panel" aria-label="Calibration curves">
        <div class="panel-head">
          <h3 class="text-sm font-medium text-ink">Calibration curves</h3>
          <span class="meta">accuracy per confidence bin</span>
        </div>
        <div class="p-5 space-y-4">
          {#if calibrationCurves.length === 0}
            <p class="text-sm text-ink-2">No calibrated observations yet — a bin stays thin until confidence is measured.</p>
          {:else}
            {#each calibrationCurves as curve}
              <div>
                <div class="flex items-baseline justify-between gap-2">
                  <p class="text-sm text-ink truncate">{curve.model}</p>
                  <p class="meta">{curve.points.length} bins</p>
                </div>
                <svg viewBox="0 0 180 44" class="w-full h-11 mt-1" preserveAspectRatio="none" role="img" aria-label={`Calibration curve for ${curve.model}`}>
                  <line x1="4" y1="40" x2="176" y2="40" stroke="var(--line-strong)" stroke-width="1" />
                  <polyline points={curvePoints(curve.points)} fill="none" stroke="var(--brass)" stroke-width="1.5" />
                  {#each curve.points as p, i}
                    {@const last = i === curve.points.length - 1}
                    <circle
                      cx={String(4 + (i / Math.max(1, curve.points.length - 1)) * 172)}
                      cy={String(40 - Math.min(1, Math.max(0, p.accuracy || 0)) * 36)}
                      r={last ? '2.5' : '2'}
                      fill={last ? 'var(--ink)' : 'var(--brass)'}
                    >
                      <title>{(p.bin || '')}: {Math.round((p.accuracy || 0) * 100)}% (n={p.n})</title>
                    </circle>
                  {/each}
                </svg>
              </div>
            {/each}
          {/if}
        </div>
      </section>

      <!-- MoE routing -->
      <section class="panel" aria-label="MoE routing">
        <div class="panel-head">
          <h3 class="text-sm font-medium text-ink">MoE routing</h3>
          <span class="meta">{moeEntries.length} routes</span>
        </div>
        <div class="px-5 py-4 space-y-2">
          {#if moeEntries.length === 0}
            <p class="text-sm text-ink-2">No routing statistics yet.</p>
          {:else}
            {#each moeEntries as [route, count]}
              <div class="flex items-center justify-between gap-3">
                <p class="figure-s text-ink-2 truncate">{route}</p>
                <span class="figure-s text-ink-3">{count}</span>
              </div>
            {/each}
          {/if}
        </div>
      </section>
    </div>

    <!-- Domain win rates -->
    <section class="panel" aria-label="Domain win rates">
      <div class="panel-head">
        <h3 class="text-sm font-medium text-ink">Domain win rates</h3>
        <span class="meta">positive feedback share</span>
      </div>
      <div class="p-5 space-y-4">
        {#if domainWinRates.length === 0}
          <p class="text-sm text-ink-2">No domain-tagged feedback yet — send feedback with a domain to populate this.</p>
        {:else}
          {#each domainWinRates as d}
            <div>
              <div class="flex items-baseline justify-between gap-2">
                <p class="text-sm text-ink">{d.domain}</p>
                <p class="meta">{d.feedback_count} ratings · {Math.round(d.win_rate * 100)}% positive</p>
              </div>
              <div class="tally-track mt-1.5">
                <div class="tally-fill" style="width: {Math.max(0, d.win_rate * 100)}%"></div>
              </div>
              {#if (d.top_models || []).length > 0}
                <div class="flex flex-wrap gap-1.5 mt-2">
                  {#each d.top_models as m}
                    <span class="state">
                      {m.model} · {Math.round(m.win_rate * 100)}% ({m.positive}/{m.positive + m.negative})
                    </span>
                  {/each}
                </div>
              {/if}
            </div>
          {/each}
        {/if}
      </div>
    </section>

    <!-- Recent runs -->
    <section class="panel" aria-label="Recent runs">
      <div class="panel-head">
        <h3 class="text-sm font-medium text-ink">Recent runs</h3>
        <span class="meta">{runs.length}</span>
      </div>
      {#if runs.length === 0}
        <p class="p-5 text-sm text-ink-2">No enhanced-pipeline runs yet.</p>
      {:else}
        <div class="overflow-x-auto">
          <table class="w-full text-sm">
            <thead>
              <tr class="border-b border-line">
                <th class="text-left meta font-normal py-2 px-5">Run</th>
                <th class="text-left meta font-normal py-2 pr-4">Query</th>
                <th class="text-left meta font-normal py-2 pr-4">Status</th>
                <th class="text-left meta font-normal py-2 pr-4">Duration</th>
                <th class="text-left meta font-normal py-2 pr-5">Events</th>
              </tr>
            </thead>
            <tbody>
              {#each runs as run}
                <tr class="border-b border-line last:border-0">
                  <td class="figure-s text-ink-3 py-2 pl-5 pr-4">{run.run_id.slice(0, 8)}</td>
                  <td class="text-ink py-2 pr-4 max-w-xs truncate">{run.query || '(no query)'}</td>
                  <td class="py-2 pr-4"><span class="state">{run.status}</span></td>
                  <td class="figure-s text-ink-3 py-2 pr-4">{run.duration_seconds != null ? `${run.duration_seconds.toFixed(1)}s` : '—'}</td>
                  <td class="figure-s text-ink-3 py-2 pr-5">{run.event_count}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {/if}
    </section>
  {/if}
</div>
