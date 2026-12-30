// Independent synthetic cross-group acceptance for identity + PCO changes.
// No host, real database, network, credentials, or real user data.
import assert from 'node:assert/strict'
import { splitEvidence } from '../source/apps/bridge/src/shared/r7-spans.mjs'
import { extractClaims } from '../source/apps/bridge/src/shared/r7-claims.mjs'
import { deriveSituation, emptySituation } from '../source/apps/bridge/src/shared/r7-situation.mjs'
import { projectBoundaries } from '../source/apps/bridge/src/shared/r7-workspace.mjs'
import { qqSubject } from '../source/apps/bridge/src/shared/r7-source.mjs'
import { normalizeChannelIdentity } from '../source/apps/bridge/src/shared/pco/channel-identity.mjs'
import { ref } from '../source/apps/bridge/src/shared/r7-primitives.mjs'

const timeZone = 'Asia/Shanghai'
const baseAt = Date.UTC(2026, 11, 16, 10, 30)

function turn(text, previous = emptySituation(), tick = 0) {
  const occurredAt = baseAt + tick * 60_000
  const ctx = {
    eventId: ref('bridge-cross', tick, text), scopeRef: ref('scope'), sessionRef: ref('session'),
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

const config = { ownerQq: '10001', botId: 'heart', botAccountId: '10002', pcoBotId: 'heart' }
const convKey = 'astrbot:FriendMessage:10001'
function normalized(provider) {
  const result = normalizeChannelIdentity({
    provider, accountId: '10002', tenantId: 'dsh', botId: 'heart',
    conversation: { id: convKey, type: 'private', parentId: null, threadId: null },
    actor: { id: '10001', type: 'human', isOwner: true },
    message: { id: 'm1', occurredAt: null, sequence: null },
  })
  assert.equal(result.ok, true)
  return result.identity
}
function subjectFor(snapshot) {
  return qqSubject({
    config,
    body: { messageId: 'm1', senderId: '10001', adapterAccountId: '10002', text: '合成边界测试',
      images: [], isGroup: false, groupId: '' },
    identityParse: { snapshot }, senderId: '10001', convKey, groupId: '',
    draft: false, messageId: 'm1', adapterTrusted: true, images: [],
  })
}
const noAuthority = {
  affect: false, learning: false, recall: false, workspace: false, episode: false, tools: false,
}

const checks = [
  ['PCO: quoted other negation does not revoke speaker topic boundary', () => {
    const first = turn('今天不想聊工作')
    assert.ok(kinds(first).includes('topic-hold:work'))
    const second = turn('他说“我不是不想聊工作”', first.state, 1)
    assert.ok(kinds(second).includes('topic-hold:work'))
    assert.ok(second.state.boundaries.some(b => b.kind === 'topic-hold' && b.target === 'work'))
  }],
  ['PCO: explicit advice refusal after quoted other still applies', () => {
    const d = turn('他说“我不是不想聊工作”，别给建议')
    assert.ok(kinds(d).includes('no-advice:conversation'))
  }],
  ['PCO: explicit advice refusal survives negated topic clause in one clause', () => {
    const d = turn('我不是不想聊工作只是今天别给建议')
    assert.deepEqual(kinds(d), ['no-advice:conversation'])
  }],
  ['PCO: explicit advice refusal is not deleted by adjacent negated topic clause', () => {
    const priorAdvice = turn('今天别给我建议')
    assert.ok(kinds(priorAdvice).includes('no-advice:conversation'))
    const nextAdvice = turn('我不是不想聊工作只是今天别给建议', priorAdvice.state, 1)
    assert.ok(kinds(nextAdvice).includes('no-advice:conversation'))
    assert.ok(nextAdvice.state.boundaries.some(b => b.kind === 'no-advice'))

    const priorTopic = turn('今天不想聊工作')
    const nextTopic = turn('我不是不想聊工作只是今天别给建议', priorTopic.state, 1)
    assert.ok(kinds(nextTopic).includes('no-advice:conversation'))
    assert.ok(!kinds(nextTopic).includes('topic-hold:work'))
  }],
  ['PCO: outer negation still clears matching old boundary', () => {
    const first = turn('今天别给我建议')
    assert.ok(kinds(first).includes('no-advice:conversation'))
    const cleared = turn('并非要你先别给建议', first.state, 1)
    assert.ok(!kinds(cleared).includes('no-advice:conversation'))
    assert.ok(!cleared.state.boundaries.some(b => b.kind === 'no-advice'))
  }],
  ['Identity: explicit QQ FULL snapshot keeps owner/workspace admission', () => {
    const subject = subjectFor(normalized('qq'))
    assert.equal(subject.trusted, true)
    assert.equal(subject.isOwner, true)
    assert.equal(subject.permissions.workspace, true)
    assert.equal(subject.permissions.recall, true)
  }],
  ['Identity: legacy QQ FULL snapshot without provider stays compatible', () => {
    const legacy = JSON.parse(JSON.stringify(normalized('qq')))
    delete legacy.provider
    const subject = subjectFor(legacy)
    assert.equal(subject.trusted, true)
    assert.equal(subject.isOwner, true)
    assert.equal(subject.permissions.workspace, true)
    assert.equal(subject.permissions.recall, true)
  }],
  ['Identity: provider fallback requires explicit matching QQ scope', () => {
    const qq = normalized('qq')
    const foreign = normalized('telegram')
    for (const suspect of [
      {...foreign,provider:undefined},
      {...foreign,provider:'qq'},
      {...qq,provider:undefined,scope:{...qq.scope,channel:undefined}},
      {...qq,scope:{...qq.scope,channel:'telegram'}},
    ]) {
      const subject = subjectFor(suspect)
      assert.equal(subject.trusted,false)
      assert.equal(subject.isOwner,false)
      assert.deepEqual(subject.permissions,noAuthority)
    }
  }],
  ['Identity: foreign provider cannot bind QQ owner authority', () => {
    const subject = subjectFor(normalized('telegram'))
    assert.equal(subject.trusted, false)
    assert.equal(subject.isOwner, false)
    assert.deepEqual(subject.permissions, noAuthority)
  }],
]

let failed = 0
for (const [name, fn] of checks) {
  try { fn(); console.log('PASS ' + name) }
  catch (error) { failed++; console.log('FAIL ' + name + ': ' + error.message) }
}
console.log(JSON.stringify({ passed: checks.length - failed, failed }))
process.exitCode = failed ? 1 : 0
