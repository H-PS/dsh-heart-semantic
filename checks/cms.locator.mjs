import {DatabaseSync} from 'node:sqlite'
import {createHeartSessionStore} from '../source/apps/bridge/src/heart/runtime/session-store.mjs'
import {inspectNativeCmsCandidateRows,readBudget,bindRuntimeNativeCmsLocators,publishNativeCmsCandidateWithLocators} from '../source/apps/bridge/src/shared/r7-cms.mjs'

const db=new DatabaseSync(':memory:')
const store=createHeartSessionStore({dbPath:':memory:',db})
const key='r7-api:'+'s'.repeat(64)
const conv=store.createConversation({channel:'console',botId:'bot',externalConversationKey:key})
const sid=conv.conversationId+'::main'
store.createSession({sessionId:sid,conversationId:conv.conversationId})
const scopeRef='s'.repeat(64)
let now=1000
const n=60
for(let i=1;i<=n;i++){
  const user=i%2===1
  const turnId='t'+i
  const row={messageId:`msg_${turnId}_${user?'user':'assistant'}`,turnId,role:user?'user':'assistant',
    content:[{type:'text',text:user?`用户原话${i}：`+'文'.repeat(80):`回复${i}：`+'回'.repeat(80)}],
    createdAt:now++,seq:i,...(user?{sourceRefs:[String(i).padStart(64,'0').slice(-64)]}:{})}
  // use 64-hex unique refs
  if(user)row.sourceRefs=[(i.toString(16).padStart(64,'0'))]
  store.appendMessage(sid,row)
}
const root={active:true,lane:'api',closed:false,storageKey:key,noRecord:false,boundary:null,
  budget:readBudget(),
  assertCurrent:()=>{},
  ctx:{source:'console',scene:'private',trusted:true,stable:true,sourceKind:'human',media:'text',
    scopeRef,occurredAt:now,permissions:{workspace:true}}}
const res=inspectNativeCmsCandidateRows(store,root,sid)
console.log('state',res.state,'rows',res.rows.length,'cutoff',res.cutoff)
{
  const msgs=store.getMessages(sid)
  console.log('msgs',msgs.length,'seqs',msgs.slice(0,3).map(m=>m.seq),'status',store.getSession(sid)?.status)
  const {estimate}=await import('../source/apps/bridge/src/shared/r7-cms.mjs')
  const {toRequestMessage}=await import('../source/apps/bridge/src/heart/runtime/request-wire.mjs')
  console.log('wire18',estimate(msgs.slice(0,18).map(toRequestMessage)))
}
const stop=bindRuntimeNativeCmsLocators(store,scopeRef,()=>true)
const out=publishNativeCmsCandidateWithLocators(store,root,sid)
console.log('publish',out)
const cp=store.latestCompactionCheckpoint(sid)
const summary=cp?.summary
console.log('checkpoint?',!!summary,'reason',res.reason)
const loc=store.readLatestNativeCmsLocators(sid,cp?.checkpointId,scopeRef)
console.log('locators state',loc.state,'rows',loc.rows?.length)
let bad=0
for(const r of loc.rows??[]){
  const row=store.getMessages(sid)[r.seq-1]
  const encoded=JSON.stringify([row.seq,row.role,row.content[0].text])
  const sliced=summary.slice(...r.range)
  if(sliced!==encoded){bad++;console.log('BAD RANGE',r.seq,r.range,sliced.slice(0,40),encoded.slice(0,40))}
  if(summary[r.range[0]-1]!=='\n'||(r.range[1]<summary.length&&summary[r.range[1]]!=='\n')){bad++;console.log('BAD BOUNDARY',r.seq,r.range)}
}
console.log('bad',bad)
stop()
store.close()
