import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  applyFrame, argumentOf, blocIndex, fromRecord, headline, openSession, seatLabel, toMarkdown,
} from '../src/lib/session.js'
import { blocks, spans } from '../src/lib/prose.js'

const bloc = (decision, models, original = `Because.\nVOTE: ${decision}`) => ({ decision, models, weight: models.length, original })

const FINAL = {
  type: 'final_answer', content: 'Because.\nVOTE: No', mode: 'deliberation',
  outcome: 'majority', division: '2-1', decision: 'No', confidence: 2 / 3,
  vote_breakdown: { yes: bloc('Yes', ['c']), no: bloc('No', ['a', 'b']) },
  data: {
    final_positions: ['a', 'b', 'c'].map((agent) => ({ agent, success: true, response: 'Because.', decision: 'x' })),
    ballots: [
      { voter: 'a', opening: 'Yes', closing: 'No', changed: true },
      { voter: 'b', opening: 'No', closing: 'No', changed: false },
      { voter: 'c', opening: 'Yes', closing: 'Yes', changed: false },
    ],
  },
}

test('a seat goes from waiting to a counted vote', () => {
  let s = openSession('Ship it?', 'multi_model')
  const states = []
  for (const frame of [
    { type: 'round', name: 'vote', title: 'Voting' },
    { type: 'status_init', personalities: [{ name: 'a' }, { name: 'b' }] },
    { type: 'status_update', name: 'a', status: 'Generating...' },
    { type: 'chunk', name: 'a', content: 'Not ' },
    { type: 'chunk', name: 'a', content: 'yet.' },
    { type: 'status_update', name: 'a', status: 'Complete', response: 'Not yet.' },
    { type: 'ballot', name: 'a', decision: 'No' },
    { type: 'frame-from-the-future', name: 'a' },
  ]) {
    s = applyFrame(s, frame)
    states.push(s.seats[0]?.state)
  }
  assert.deepEqual([...new Set(states)], [undefined, 'waiting', 'thinking', 'speaking', 'done'])
  assert.deepEqual([s.seats[0].text, s.seats[0].votes], ['Not yet.', ['No']])
  assert.equal(s.seats[1].state, 'waiting')
})

test('a new round clears the text and keeps the opening vote', () => {
  let s = openSession('q', 'deliberation')
  s = applyFrame(s, { type: 'chunk', name: 'a', content: 'opening' })
  s = applyFrame(s, { type: 'ballot', name: 'a', decision: 'Yes' })
  s = applyFrame(s, { type: 'round', name: 'round2', title: 'Cross-examination' })
  assert.deepEqual([s.seats[0].text, s.seats[0].votes], ['', ['Yes']])
})

test('the count orders blocs and marks who moved', () => {
  const s = applyFrame(openSession('Ship it?', 'deliberation'), FINAL)
  assert.deepEqual(headline(s.result), { decision: 'No', detail: 'Carried 2-1' })
  assert.deepEqual(['a', 'b', 'c'].map((n) => blocIndex(s, n)), [0, 0, 1])
  assert.deepEqual(s.seats.filter((x) => x.changed).map((x) => x.votes), [['Yes', 'No']])
  const md = toMarkdown(s)
  assert.match(md, /a changed its vote from Yes to No/)
  assert.match(md, /## Dissent: Yes \(c\)/)
  assert.doesNotMatch(md, /VOTE:/)
})

test('a saved record draws like the live session', () => {
  const { type, content, data, ...top } = FINAL
  const record = { artifact: { query: 'Ship it?', final_answer: content, ...top, ...data, responses: data.final_positions } }
  const live = applyFrame(openSession('Ship it?', 'deliberation'), FINAL)
  const saved = fromRecord(record)
  assert.deepEqual(saved.seats, live.seats)
  assert.deepEqual(saved.result.blocs, live.result.blocs)
})

test('failure keeps the reason', () => {
  const s = applyFrame(openSession('q', 'multi_model'), {
    type: 'final_answer', outcome: 'no_vote', content: 'Error: no model answered. a: refused', data: {},
  })
  assert.deepEqual([s.status, s.error], ['failed', 'no model answered. a: refused'])
})

test('seat labels hide protocol names', () => {
  assert.deepEqual(seatLabel('member_2@qwen2.5:3b'), { title: 'qwen2.5:3b', detail: '' })
  assert.deepEqual(seatLabel('bias_hunter@gemma3:4b'), { title: 'bias hunter', detail: 'gemma3:4b' })
  assert.deepEqual(seatLabel('gemma3:4b@0.7#2'), { title: 'gemma3:4b #2', detail: 'temperature 0.7' })
})

test('ballot line is not repeated in the argument', () => {
  assert.equal(argumentOf('It costs less.\n\n**VOTE: No**'), 'It costs less.')
})

test('prose parses what models write, as data', () => {
  const [p, h, list, code] = blocks('One **bold** `x`.\nSame paragraph.\n\n### Costs\n1. first\n\n2. second\n```\na < b\n```')
  assert.equal(p.kind, 'paragraph')
  assert.equal(p.spans.map((s) => s.text).join(''), 'One bold x. Same paragraph.')
  assert.equal(h.kind, 'heading')
  assert.deepEqual([list.ordered, list.items.length], [true, 2])
  assert.equal(code.text, 'a < b')
  assert.deepEqual(spans('<img onerror=x>'), [{ kind: 'text', text: '<img onerror=x>' }])
})
