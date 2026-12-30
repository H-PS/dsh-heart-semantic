// Isolated synthetic regression for CMS quote-original protection.
// No real data, no network, no database: pure in-memory rows and root.
import assert from 'node:assert/strict'
import {semanticProtection} from '../source/apps/bridge/src/shared/r7-cms.mjs'

const hex=c=>c.repeat(64)
function row(seq,role,text,sourceRefs){
  return {seq,sessionId:'S',role,turnId:'t'+seq,messageId:`msg_t${seq}_${role}`,createdAt:seq,
    content:[{type:'text',text}],...(sourceRefs===undefined?{}:{sourceRefs})}
}
function rootFor(currentEventId,raw){
  const emitted=[]
  return {active:true,closed:false,raw,timeZone:'UTC',
    ctx:{eventId:currentEventId,parentEventId:null,
      permissions:{workspace:true,recall:false,episode:false,tools:false}},
    next:{boundaries:[],loans:[],version:1},
    understanding:{mode:'real',effects:{quote:true},parsed:{openQuote:false}},
    snapshot:{recent:[],topic:'t',version:1},
    emit:(stage,detail)=>emitted.push([stage,detail]),emitted}
}
function protectionOf(root){
  return root.emitted.find(([stage])=>stage==='protection')?.[1]??null
}
let passed=0,failed=0
function check(name,fn){
  try{fn();passed++;console.log('PASS',name)}
  catch(e){failed++;console.log('FAIL',name,'-',e.message)}
}

// Case 1: ordinary single-ref rows — "刚才" must protect the immediately preceding user row.
check('single-ref current + single-ref previous protects previous',()=>{
  const all=[row(1,'user','钥匙放在办公桌上',[hex('a')]),row(2,'assistant','好的。'),
    row(3,'user','我刚才说的是什么',[hex('b')])]
  const root=rootFor(hex('b'),'我刚才说的是什么')
  assert.deepEqual(semanticProtection(root,all),[1])
  assert.equal(protectionOf(root).protectedCount,1)
})

// Case 2: current user row carries an extra personal-case ref ([event,'r7:case:...']).
check('multi-ref current row still protects the immediate previous user row',()=>{
  const all=[row(1,'user','钥匙放在办公桌上',[hex('a')]),row(2,'assistant','好的。'),
    row(3,'user','我刚才说的是什么',[hex('b'),'r7:case:'+hex('b')])]
  const root=rootFor(hex('b'),'我刚才说的是什么')
  assert.deepEqual(semanticProtection(root,all),[1])
  assert.equal(protectionOf(root).protectedCount,1)
})

// Case 3: the immediately preceding user row carries a private personal-case ref.
// Neither that hidden row nor the older single-ref row may be protected.
check('private multi-ref previous row is not protected and older row is not substituted',()=>{
  const all=[row(1,'user','钥匙放在办公桌上',[hex('a')]),row(2,'assistant','好的。'),
    row(3,'user','雨伞放在门边',[hex('c'),'r7:case:'+hex('c')]),row(4,'assistant','知道了。'),
    row(5,'user','我刚才说的是什么',[hex('b')])]
  const root=rootFor(hex('b'),'我刚才说的是什么')
  const got=semanticProtection(root,all)
  assert.deepEqual(got,[])
  assert.ok(!got.includes(1),'older row must not be reported as the quoted original: '+JSON.stringify(got))
  assert.ok(!got.includes(3),'private previous row must not be protected: '+JSON.stringify(got))
  assert.equal(protectionOf(root).protectedCount,0)
  assert.equal(protectionOf(root).quote,'unverified')
})

// Case 3b: a public multi-source previous row is still the immediate quote target.
check('public multi-ref previous row is protected without substituting the older row',()=>{
  const all=[row(1,'user','钥匙放在办公桌上',[hex('a')]),row(2,'assistant','好的。'),
    row(3,'user','雨伞放在门边',[hex('c'),hex('d')]),row(4,'assistant','知道了。'),
    row(5,'user','我刚才说的是什么',[hex('b')])]
  const root=rootFor(hex('b'),'我刚才说的是什么')
  const got=semanticProtection(root,all)
  assert.deepEqual(got,[3])
  assert.equal(protectionOf(root).protectedCount,got.length)
})

// Case 4: first user turn quoting 刚才 — must not inject undefined as a protected ref.
check('no previous user turn adds no undefined ref',()=>{
  const all=[row(1,'user','我刚才说的是什么',[hex('b')])]
  const root=rootFor(hex('b'),'我刚才说的是什么')
  assert.deepEqual(semanticProtection(root,all),[])
})

// Case 5: a single-ref private row that matches the witness regex must stay out.
check('withheld single-ref witness row is not protected',()=>{
  const all=[row(1,'user','如果明天有空再讨论',['r7:case:'+hex('a')]),
    row(2,'assistant','好的。'),row(3,'user','普通问题',[hex('b')])]
  const root=rootFor(hex('b'),'普通问题')
  root.understanding.effects.quote=false
  assert.deepEqual(semanticProtection(root,all),[])
  assert.equal(protectionOf(root).protectedCount,0)
})

// Case 6: the current row is not the last element of the snapshot (for example
// after a trailing reply or appended summary). The quote target is still the
// last user row strictly before the current row, never the current row itself.
check('current row before trailing assistant still protects previous user row',()=>{
  const all=[row(1,'user','钥匙放在办公桌上',[hex('a')]),row(2,'assistant','好的。'),
    row(3,'user','我刚才说的是什么',[hex('b')]),row(4,'assistant','正在回想。')]
  const root=rootFor(hex('b'),'我刚才说的是什么')
  const got=semanticProtection(root,all)
  assert.deepEqual(got,[1])
  assert.equal(protectionOf(root).protectedCount,got.length)
})

check('current row before trailing summary still protects previous user row',()=>{
  const summary={seq:5,sessionId:'S',role:'assistant',turnId:null,messageId:'summary_S_4',
    createdAt:5,content:[{type:'text',text:'【历史摘要】\n旧摘要'}]}
  const all=[row(1,'user','钥匙放在办公桌上',[hex('a')]),row(2,'assistant','好的。'),
    row(3,'user','我刚才说的是什么',[hex('b')]),row(4,'assistant','正在回想。'),summary]
  const root=rootFor(hex('b'),'我刚才说的是什么')
  const got=semanticProtection(root,all)
  assert.deepEqual(got,[1])
  assert.equal(protectionOf(root).protectedCount,got.length)
})

check('explicit parent quote keeps original status when the parent is readable',()=>{
  const root=rootFor(hex('b'),'刚才我说的那句')
  root.ctx.parentEventId=hex('a')
  const all=[row(1,'user','上午去买书',[hex('a')]),row(2,'user','下午去公园',[hex('c')]),
    row(3,'user',root.raw,[hex('b')])]
  assert.deepEqual(semanticProtection(root,all),[1])
  assert.equal(protectionOf(root).quote,'check-original')
})
check('unrelated boundary cannot verify a missing parent',()=>{
  const root=rootFor(hex('b'),'刚才我说的那句')
  root.ctx.parentEventId=hex('a')
  root.next.boundaries=[{source:hex('c')}]
  assert.deepEqual(semanticProtection(root,[row(2,'user','下午去公园',[hex('c')])]),[2])
  assert.equal(protectionOf(root).quote,'unverified')
})
console.log(JSON.stringify({passed,failed}))
process.exit(failed?1:0)

