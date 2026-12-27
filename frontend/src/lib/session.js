// One council session as plain data. Frames from the socket and records loaded
// from disk both become this shape, so there is a single way to draw a session.

const RAW_MEMBER = /^member_\d+@(.+)$/

/** What to call a seat: the model, or the role with its model underneath. */
export function seatLabel(name) {
  const raw = RAW_MEMBER.exec(name)
  if (raw) return { title: raw[1], detail: '' }
  const at = name.indexOf('@')
  if (at < 0) return { title: name, detail: '' }
  const [head, tail] = [name.slice(0, at), name.slice(at + 1)]
  const sample = /^([\d.]+)#(\d+)$/.exec(tail)
  return sample
    ? { title: `${head} #${sample[2]}`, detail: `temperature ${sample[1]}` }
    : { title: head.replaceAll('_', ' '), detail: tail }
}

const newSeat = (name) => ({ name, ...seatLabel(name), state: 'waiting', text: '', votes: [], error: '' })

export function openSession(question, mode) {
  return { question, mode, status: 'running', stages: [], seats: [], result: null, error: '' }
}

function withSeat(session, name, change) {
  const seats = session.seats.some((s) => s.name === name)
    ? session.seats
    : [...session.seats, newSeat(name)]
  return { ...session, seats: seats.map((s) => (s.name === name ? { ...s, ...change(s) } : s)) }
}

/** Fold one server frame into the session. Unknown frames change nothing. */
export function applyFrame(session, frame) {
  switch (frame.type) {
    case 'round':
      return {
        ...session,
        stages: [...session.stages, { name: frame.name, title: frame.title }],
        seats: frame.name === 'count' ? session.seats : session.seats.map((s) => ({ ...s, state: 'waiting', text: '' })),
      }
    case 'status_init':
      return frame.personalities.reduce((s, p) => withSeat(s, p.name, () => ({})), session)
    case 'chunk':
      return withSeat(session, frame.name, (s) => ({ state: 'speaking', text: s.text + frame.content }))
    case 'status_update':
      return withSeat(session, frame.name, (s) => {
        if (frame.status === 'Complete') return { state: 'done', text: frame.response || s.text }
        if (frame.status === 'Failed') return { state: 'failed', error: frame.error || 'did not answer' }
        return { state: 'thinking', text: '' }
      })
    case 'ballot':
      return withSeat(session, frame.name, (s) => ({ votes: [...s.votes, frame.decision] }))
    case 'final_answer':
      return settle(session, { ...frame.data, ...frame, final_answer: frame.content, responses: frame.data?.final_positions })
    case 'error':
      return { ...session, status: 'failed', error: frame.message }
    default:
      return session
  }
}

function settle(session, result) {
  if (result.outcome === 'no_vote') {
    return { ...session, status: 'failed', error: result.final_answer.replace(/^Error:\s*/, '') }
  }
  const ballots = Object.fromEntries((result.ballots || []).map((b) => [b.voter, b]))
  const seats = (result.responses || []).map((r) => {
    const name = r.voter || r.agent || r.model
    const ballot = ballots[name]
    return {
      ...newSeat(name),
      state: r.success ? 'done' : 'failed',
      text: r.response || '',
      error: r.error || '',
      votes: ballot ? [ballot.opening, ballot.closing] : [r.decision ?? null],
      changed: Boolean(ballot?.changed),
    }
  })
  return { ...session, status: 'done', seats, result: { ...result, blocs: blocsOf(result) } }
}

/** A saved record drawn exactly like a session that just finished. */
export function fromRecord(record) {
  const { artifact } = record
  return settle(openSession(artifact.query, artifact.mode), artifact)
}

/** Voting blocs, largest first, with their share of the vote. */
export function blocsOf(result) {
  const blocs = Object.values(result.vote_breakdown || {}).sort((a, b) => b.weight - a.weight)
  const total = blocs.reduce((sum, b) => sum + b.weight, 0) || 1
  return blocs.map((b) => ({ decision: b.decision, voters: b.models, share: b.weight / total, text: b.original }))
}

/** Index of the bloc a seat voted with: 0 leads, -1 means not counted yet. */
export function blocIndex(session, seatName) {
  return session.result ? session.result.blocs.findIndex((b) => b.voters.includes(seatName)) : -1
}

/** Shade of a side: the leader is solid, every further dissent a step lighter. */
export function shadeOf(result, side) {
  const step = result.outcome === 'tie' ? side : side - 1
  return Math.max(0.35, 1 - 0.25 * Math.max(0, step))
}

export function headline(result) {
  if (result.outcome === 'tie') return { decision: 'No majority', detail: `Tied ${result.division}` }
  const detail = { unanimous: 'Unanimous', majority: 'Carried' }[result.outcome] || 'Leads without a majority'
  const weighted = new Set(result.weights || []).size > 1 ? ', weighted by accuracy' : ''
  return { decision: result.decision || 'No clear decision', detail: `${detail} ${result.division}${weighted}` }
}

const VOTE_LINE = /(?:^[^\w\n]*(?:(?:[Mm]y|[Ff]inal)\s+)?[Vv]ote[ \t*_]*[:：]|(?:^[^\w\n]*)?\bVOTE\b)[\s*_:：]*.*$/gm

/** The argument without the ballot line that is already shown as a vote. */
export const argumentOf = (text) => (text || '').replace(VOTE_LINE, '').trim()

/** The session as a document someone can paste into an issue. */
export function toMarkdown(session) {
  const { result } = session
  const { decision, detail } = headline(result)
  const lines = [`# ${session.question}`, '', `**${decision}** (${detail.toLowerCase()})`, '']
  for (const b of result.blocs) lines.push(`- ${b.decision || 'no clear vote'}: ${b.voters.join(', ')}`)
  lines.push('', argumentOf(result.final_answer))
  for (const s of session.seats.filter((s) => s.changed)) {
    lines.push('', `${s.title} changed its vote from ${s.votes[0]} to ${s.votes[1]}.`)
  }
  for (const b of result.blocs.slice(1)) {
    lines.push('', `## Dissent: ${b.decision || 'no clear vote'} (${b.voters.join(', ')})`, '', argumentOf(b.text))
  }
  return lines.join('\n') + '\n'
}
