<script>
  // The public site: the product's own session view, showing real recordings.
  import SessionView from './components/Floor/SessionView.svelte'
  import Mark from './components/ui/Mark.svelte'
  import { fromRecord } from './lib/session.js'
  import recordings from '../demo/sessions.json'

  const REPO = 'https://github.com/jasperan/ai-congress'
  const sessions = recordings.map((r) => ({ note: r.note, session: fromRecord(r) }))
  let chosen = 0
  $: current = sessions[chosen]
</script>

<header class="sheet flex items-center justify-between h-16">
  <span class="inline-flex items-center gap-3 text-lg"><Mark /><span class="display">AI Congress</span></span>
  <a class="btn-secondary" href={REPO}>GitHub</a>
</header>

<main class="sheet py-12">
  <section class="max-w-[760px]">
    <h1>One question, several models, every vote on the record</h1>
    <p class="text-ink-2 text-lg leading-relaxed mt-5">
      AI Congress asks the language models on your machine the same thing, counts what they decided, and keeps the dissent.
      Below are unedited sessions from five small open models running on a CPU.
    </p>
    <pre>uv tool install git+{REPO}
ai-congress ask "Your question"</pre>
  </section>

  <nav aria-label="Recorded sessions">
    {#each sessions as s, i}
      <button aria-pressed={chosen === i} on:click={() => (chosen = i)}>
        <span>{s.session.question}</span>
        <small>{s.note}</small>
      </button>
    {/each}
  </nav>

  {#key chosen}
    <h2 class="text-2xl leading-snug max-w-[34ch] mt-14 mb-7">{current.session.question}</h2>
    <SessionView session={current.session} />
  {/key}
</main>

<footer class="sheet py-8 meta">
  <a class="hover:text-ink" href="{REPO}#does-it-help">Does a council beat one model? The benchmark is in the README.</a>
</footer>

<style>
  h1 {
    font-size: clamp(32px, 5vw, 54px);
    line-height: 1.08;
    letter-spacing: -0.03em;
    text-wrap: balance;
  }

  pre {
    margin: 28px 0 0;
    padding: 16px 18px;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: var(--surface);
    font-family: 'Geist Mono Variable', ui-monospace, monospace;
    font-size: 13px;
    line-height: 1.8;
    overflow-x: auto;
  }

  nav {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 0 32px;
    margin-top: 64px;
  }

  nav button {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 14px 0 18px;
    border: 0;
    border-top: 2px solid var(--line);
    background: none;
    color: var(--ink-2);
    font: inherit;
    font-size: 15px;
    line-height: 1.4;
    text-align: left;
    cursor: pointer;
  }

  nav button:hover,
  nav button[aria-pressed='true'] {
    color: var(--ink);
  }

  nav button[aria-pressed='true'] {
    border-top-color: var(--brass);
  }

  small {
    font-size: 13px;
    color: var(--ink-3);
  }
</style>
