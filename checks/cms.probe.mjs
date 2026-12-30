import {estimate,readBudget,phaseOf,projectHistory,publishAccepted} from '../source/apps/bridge/src/shared/r7-cms.mjs'
import {inspectHistoryCheckpoints,SUMMARY_MARKER} from '../source/apps/bridge/src/heart/runtime/compaction-evidence.mjs'
import {toRequestMessage} from '../source/apps/bridge/src/heart/runtime/request-wire.mjs'

const sid='S-probe'
const row=(seq,role,text,more={})=>({sessionId:sid,seq,turnId:'t'+seq,messageId:'msg_t'+seq+'_'+role,role,createdAt:seq,content:[{type:'text',text}],...more})
function makeStore(history){
  const published=[]
  return {
    published,
    getSession:()=>({sessionId:sid,status:'active'}),
    listCompactionCheckpoints:()=>published.map(x=>x.checkpoint),
    getMessages:()=>history,
    publishCompaction:(id,options)=>{
      const cp={checkpointId:'cp'+published.length,sessionId:sid,coveredUpToSeq:options.coveredUpToSeq,
        retainFromSeq:options.coveredUpToSeq+1,summary:options.summary,createdAt:options.createdAt}
      published.push({options,checkpoint:cp})
      const summaryRow={sessionId:sid,seq:history.length+1,turnId:null,
        messageId:`summary_${sid}_${options.coveredUpToSeq}`,role:'assistant',
        content:[{type:'text',text:`${SUMMARY_MARKER}\n${options.summary}`}],createdAt:9999}
      history.push(summaryRow)
      return {published:true,summarySeq:summaryRow.seq,checkpointId:cp.checkpointId}
    },
  }
}
function makeRoot(budget){
  const emitted=[]
  const ctx={media:'text',eventId:'a'.repeat(64),occurredAt:1000,parentEventId:null,
    permissions:{workspace:true,recall:false,episode:false,tools:false},
    source:'console',sourceKind:'human',scene:'private',trusted:true,stable:true}
  return {active:true,lane:'api',closed:false,budget,ctx,raw:'',timeZone:'UTC',
    next:{boundaries:[],version:1,loans:[],mode:'real',topic:'initial',recent:[]},
    understanding:{mode:'real',effects:{},parsed:{openQuote:false}},
    snapshot:{recent:[],topic:'initial',version:1},
    knowledgeQuestion:false,boundary:null,cmsAttempt:false,
    live:()=>true,assertCurrent:()=>{},emit:(stage,detail)=>emitted.push([stage,detail]),
    delivery:{accepted:()=>true},emitted}
}
const b=readBudget()
function buildRows(count,ratio){
  const rows=[]
  for(let i=1;i<=count;i++)rows.push(row(i,i%2?'user':'assistant',`合成历史${i}：`+'内容'.repeat(40)))
  const base=estimate([{role:'system',content:'系统'},...rows.map(toRequestMessage)])
  const target=Math.floor(b.available*ratio)
  const extra=Math.max(0,target-base)
  const per=Math.ceil(extra/count/3)
  if(per>0)for(const r of rows)r.content[0].text+='补'.repeat(per)
  return rows
}
// emergency
const rows=buildRows(40,.94)
const hist=rows.map(r=>({...r,content:r.content.map(b=>({...b}))}))
const store=makeStore(hist)
const root=makeRoot(b)
const sess={sessionId:sid,turnId:rows.at(-1).turnId}
const wire={rows:rows.slice(),incomplete:0,restored:0}
console.log('emergency ratio',phaseOf(root,estimate([{role:'system',content:'系统'},...rows.map(toRequestMessage)])).ratio)
const res=projectHistory(root,store,sess,hist,wire,'系统')
console.log('emergency result',res.receipt.reason,res.receipt.phase,res.published,res.receipt.cutoff)
console.log('published',store.published.length,'history len',hist.length)
if(store.published.length){
  const cp=store.published[0].checkpoint
  const proof=inspectHistoryCheckpoints(sid,[cp],hist)
  console.log('proof',proof.coveredUpToSeq,proof.witnesses.length,'summary first',cp.summary.split('\n')[0])
}
// deferred
const rows2=buildRows(40,.845)
const hist2=rows2.map(r=>({...r,content:r.content.map(b=>({...b}))}))
const store2=makeStore(hist2)
const root2=makeRoot(b)
const sess2={sessionId:sid,turnId:rows2.at(-1).turnId}
const wire2={rows:rows2.slice(),incomplete:0,restored:0}
console.log('deferred ratio',phaseOf(root2,estimate([{role:'system',content:'系统'},...rows2.map(toRequestMessage)])).ratio)
const res2=projectHistory(root2,store2,sess2,hist2,wire2,'系统')
console.log('deferred result',res2.receipt.reason,res2.published,'staged',!!root2.verifiedCandidate)
if(root2.verifiedCandidate){
  console.log('staged',root2.verifiedCandidate.cutoff,root2.verifiedCandidate.historyLength)
  hist2.push({sessionId:sid,seq:41,turnId:sess2.turnId,messageId:'msg_'+sess2.turnId+'_assistant',
    role:'assistant',createdAt:9998,content:[{type:'text',text:'回复内容'}]})
  const acc=publishAccepted(root2,undefined,'回复内容')
  console.log('accepted',acc,'published count',store2.published.length)
}
// null candidate
try{
  console.log('null candidate',publishAccepted(makeRoot(b),undefined,'x'))
}catch(e){console.log('null candidate throws',e.name,e.message)}
// boundary
const rows3=buildRows(40,.94)
const hist3=rows3.map(r=>({...r,content:r.content.map(b=>({...b}))}))
const store3=makeStore(hist3)
const root3=makeRoot(b)
const sess3={sessionId:sid,turnId:rows3.at(-1).turnId}
const wire3={rows:rows3.slice(),incomplete:0,restored:0}
const res3=projectHistory(root3,store3,sess3,hist3,wire3,'系统',[25])
console.log('boundary25',res3.receipt.reason,res3.receipt.cutoff,'published',store3.published.length)
