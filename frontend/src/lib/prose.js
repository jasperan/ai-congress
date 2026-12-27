// The Markdown models actually write, parsed to data rather than HTML, so model
// output can never inject markup into the page.

const INLINE = /(\*\*|__)(?=\S)(.+?)\1|(`)([^`]+)`|(\*)(?=\S)([^*\n]+?)\*/g

/** Split a line into text, strong, em and code spans. */
export function spans(line) {
  const out = []
  let end = 0
  for (const m of line.matchAll(INLINE)) {
    if (m.index > end) out.push({ kind: 'text', text: line.slice(end, m.index) })
    if (m[1]) out.push({ kind: 'strong', text: m[2] })
    else if (m[3]) out.push({ kind: 'code', text: m[4] })
    else out.push({ kind: 'em', text: m[6] })
    end = m.index + m[0].length
  }
  if (end < line.length) out.push({ kind: 'text', text: line.slice(end) })
  return out
}

/** Parse to blocks: paragraph, heading, list (ordered or not) and code. */
export function blocks(source) {
  const out = []
  let open = null
  const lines = (source || '').split('\n')
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]
    if (/^\s*```/.test(line)) {
      const code = []
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i])
      out.push({ kind: 'code', text: code.join('\n') })
      open = null
      continue
    }
    if (!line.trim() || /^\s*(?:-{3,}|\*{3,})\s*$/.test(line)) {
      // A blank line ends a paragraph; list items may be spaced apart.
      if (open?.kind !== 'list') open = null
      continue
    }
    const heading = /^\s*#{1,6}\s+(.*)$/.exec(line)
    if (heading) {
      out.push({ kind: 'heading', spans: spans(heading[1].replace(/\*\*/g, '')) })
      open = null
      continue
    }
    const item = /^\s*(?:([-*•])|(\d+)[.)])\s+(.*)$/.exec(line)
    if (item) {
      const ordered = Boolean(item[2])
      if (open?.kind !== 'list' || open.ordered !== ordered) {
        open = { kind: 'list', ordered, start: Number(item[2] || 1), items: [] }
        out.push(open)
      }
      open.items.push(spans(item[3]))
      continue
    }
    if (open?.kind === 'list' && /^\s{2,}\S/.test(line)) {
      open.items[open.items.length - 1].push(...spans(' ' + line.trim()))
      continue
    }
    if (open?.kind !== 'paragraph') {
      open = { kind: 'paragraph', spans: [] }
      out.push(open)
    }
    open.spans.push(...spans((open.spans.length ? ' ' : '') + line.trim()))
  }
  return out
}
