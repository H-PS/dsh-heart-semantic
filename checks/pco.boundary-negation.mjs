// Isolated synthetic regression for PCO boundary state. No host, disk, or real data.
import assert from 'node:assert/strict'
import { splitEvidence } from '../source/apps/bridge/src/shared/r7-spans.mjs'
import { extractClaims } from '../source/apps/bridge/src/shared/r7-claims.mjs'
import { deriveSituation, emptySituation } from '../source/apps/bridge/src/shared/r7-situation.mjs'
import { projectBoundaries } from '../source/apps/bridge/src/shared/r7-workspace.mjs'
import { ref } from '../source/apps/bridge/src/shared/r7-primitives.mjs'

const timeZone = 'Asia/Shanghai'
const baseAt = Date.UTC(2026, 11, 16, 10, 30)
function turn(text, previous = emptySituation(), tick = 0) {
  const occurredAt = baseAt + tick * 60_000
  const ctx = {
    eventId: ref('pco-check', tick, text), scopeRef: ref('scope'), sessionRef: ref('session'),
    actorRef: ref('actor'), occurredAt, scene: 'private', sourceKind: 'human', trusted: true,
    stable: true, media: 'text', permissions: { workspace: true, recall: true, affect: false },
  }
  const subject = { raw: text, scopeRef: ctx.scopeRef, isOwner: true, media: 'text', mediaCount: 0 }
  const parsed = splitEvidence(text, { referenceNow: new Date(occurredAt).toISOString(), timeZone })
  const claims = extractClaims(parsed.rows, ctx)
  const situation = deriveSituation(ctx, subject, previous, parsed, claims)
  projectBoundaries(situation.state, ctx, subject, situation.eligible, situation.effects, timeZone)
  return situation
}
const kinds = d => d.effects.boundaries.map(b => b.kind + ':' + b.target)

const checks = [
  ['negated topic exclusion is not created', () => {
    assert.deepEqual(kinds(turn('我不是不想聊工作，只是现在有点累')), [])
  }],
  ['negated advice exclusion is not created', () => {
    assert.deepEqual(kinds(turn('并非要你先别给建议')), [])
  }],
  ['correction clears the prior topic exclusion', () => {
    const first = turn('今天不想聊工作')
    assert.ok(kinds(first).includes('topic-hold:work'))
    const second = turn('我不是不想聊工作，只是现在有点累', first.state, 1)
    assert.deepEqual(kinds(second), [])
    assert.ok(!second.state.boundaries.some(b => b.kind === 'topic-hold' && b.target === 'work'))
  }],
  ['correction clears the prior advice exclusion', () => {
    const first = turn('今天别给我建议')
    assert.ok(kinds(first).includes('no-advice:conversation'))
    const second = turn('我不是让你先别给建议', first.state, 1)
    assert.deepEqual(kinds(second), [])
    assert.ok(!second.state.boundaries.some(b => b.kind === 'no-advice'))
  }],
  ['later real directive still creates a boundary', () => {
    assert.deepEqual(kinds(turn('我不是这个意思，但别聊工作')), ['topic-hold:work'])
  }],
]

let failed = 0
for (const [name, fn] of checks) {
  try { fn(); console.log('PASS ' + name) }
  catch (error) { failed++; console.log('FAIL ' + name + ': ' + error.message) }
}
console.log(JSON.stringify({ passed: checks.length - failed, failed }))
process.exitCode = failed ? 1 : 0
