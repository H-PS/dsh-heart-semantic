'use strict';
const el = id => document.getElementById(id);
const labels = {PARTIAL:'局部实测', SIM_ONLY:'隔离模拟', NOT_RUN:'未运行', PASS:'通过', BLOCKED:'阻断', FAIL:'失败'};
const phases = {publish:'发布', review:'审阅', rollback:'回滚', candidate:'候选', retire:'退役'};
const actions = {query:'查询连接', write:'写入', revoke:'撤销', threshold:'调整阈值'};
const modes = {local:'本地工作区', snapshot:'宿主快照', unavailable:'快照不可用', expired:'快照已过期'};
const clock = utc => new Date(utc * 1000).toISOString().replace('T', ' ').slice(0,19) + ' UTC';
let state, active = 'modules', generation = 0, timer;
let draftRevision = 0, queryRevision = 0;

function element(tag, text, cls) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}
function empty(parent, title, detail) {
  const box = element('div', undefined, 'empty');
  box.append(element('b', title), element('span', detail));
  parent.append(box);
}
function activate(id) {
  active = id;
  for (const button of document.querySelectorAll('nav button')) {
    const isCurrent = button.dataset.tab === id;
    button.setAttribute('aria-current', isCurrent ? 'page' : 'false');
    el(button.dataset.tab).hidden = !state || !isCurrent;
  }
}
function error(message) {
  el('alert').textContent = message;
  el('alert').hidden = !message;
}
function renderRows() {
  const query = el('search').value.toLowerCase().trim();
  const status = el('filter').value;
  const rows = el('rows');
  rows.replaceChildren();
  for (const m of state.matrix.modules) {
    if ((status && m.status !== status) || !(m.id + ' ' + m.module.toLowerCase()).includes(query)) continue;
    const card = element('details');
    card.dataset.id = m.id;
    const summary = element('summary', undefined, 'module');
    summary.append(element('small', m.id), element('span', m.module),
      element('span', labels[m.status], 'badge ' + m.status), element('code', m.review_commit));
    const details = element('dl');
    for (const [name, value] of [['核验提交',m.review_commit], ['实测依据',m.evidence], ['仍需核验',m.gap], ['用例与回滚',m.rollback]]) {
      details.append(element('dt',name), element('dd',value));
    }
    card.append(summary, details);
    rows.append(card);
  }
  if (!rows.childElementCount) empty(rows, '没有匹配的模块', '请调整查找条件。');
}
function renderMatrix() {
  const m = state.matrix;
  el('digest').textContent = 'SHA-256 · ' + m.markdown_sha256.slice(0,12);
  const old = el('filter').value;
  el('filter').replaceChildren(new Option('全部状态', ''));
  el('meter').replaceChildren();
  el('counts').replaceChildren();
  for (const [status, name] of Object.entries(labels)) {
    const n = m.counts[status];
    if (!n) continue;
    for (let i = 0; i < n; i++) el('meter').append(element('i',undefined,status));
    const label = element('span');
    label.append(element('i',undefined,'dot ' + status), name, element('b',n));
    el('counts').append(label);
    el('filter').add(new Option(name, status));
  }
  if (m.counts[old]) el('filter').value = old;
  renderRows();
}
function svg(tag, attrs, text) {
  const item = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k,v] of Object.entries(attrs)) item.setAttribute(k,v);
  if (text !== undefined) item.textContent = text;
  return item;
}
function drawGraph() {
  const {nodes, edges} = state.graph;
  el('nodes').replaceChildren();
  el('map').replaceChildren();
  el('links').textContent = '';
  el('graph-count').textContent = nodes.length + ' 个节点 · ' + edges.length + ' 条边';
  el('graph-source').textContent = (state.mode === 'local' ? '本进程的隔离记录。' : '授权快照中的记忆材料。') +
    '按词项向量投影，边表示余弦相似度，不能据此确认事实。';
  if (!nodes.length) {
    empty(el('map'), '没有可显示的记忆', state.editable ? '在下方写入一条脱敏短句开始查看。' : '当前没有获准的向量记录。');
    return;
  }
  const chart = svg('svg',{viewBox:'0 0 720 320',role:'img','aria-label':'记忆向量投影，节点明细见下方列表'});
  const place = (v, axis, size) => {
    const values = nodes.map(n => n[axis]);
    const min = Math.min(...values), max = Math.max(...values);
    return max === min ? size/2 : 30 + (size - 60) * (v - min) / (max - min);
  };
  const coords = new Map(nodes.map(n => [n.id, [place(n.x,'x',720), place(n.y,'y',320)]]));
  const groups = new Map();
  for (const [id, pos] of coords) {
    const key = pos.join(',');
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(id);
  }
  for (const edge of edges) {
    const [x1,y1] = coords.get(edge.a), [x2,y2] = coords.get(edge.b);
    chart.append(svg('line',{x1,y1,x2,y2,opacity:0.25+0.75*edge.weight}));
  }
  for (const n of nodes) {
    const [x,y] = coords.get(n.id);
    const group = groups.get([x,y].join(','));
    if (group[0] === n.id) {
      const dot = svg('circle',{cx:x,cy:y,r:16});
      dot.append(svg('title',{},'节点 ' + group.join('、')));
      chart.append(dot,svg('text',{x,y:y+4},group.length > 1 ? '×' + group.length : n.id));
    }
    const entry = element('div',undefined,'entry');
    const [turn,lo,hi] = n.span;
    const query = element('button','查询连接');
    query.onclick = () => queryNode(n.id);
    entry.append(element('span','#' + n.id + ' · v' + n.version),
      element('small','轮次 ' + turn + ' · UTF-16 [' + lo + ', ' + hi + ')'),query);
    if (state.editable) {
      const revoke = element('button','撤销','danger');
      revoke.onclick = () => change('revoke', n.id);
      entry.append(revoke);
    }
    el('nodes').append(entry);
  }
  el('map').append(chart);
}
function timeline(id, events, title, mapper) {
  const panel = el(id);
  panel.replaceChildren();
  if (!events.length) return empty(panel,title,'当前未提供有效的授权记录。');
  for (const event of [...events].reverse()) {
    const row = element('div',undefined,'entry');
    row.append(...mapper(event),element('small',clock(event.at)));
    panel.append(row);
  }
}
function render() {
  el('status').textContent = modes[state.mode] + ' · ' + (state.editable ? '隔离编辑' : '只读');
  renderMatrix();
  drawGraph();
  el('write').hidden = !state.editable;
  el('settings').hidden = state.threshold === null;
  el('threshold').value = state.threshold ?? '';
  for (const item of el('settings').elements) item.disabled = !state.editable;
  el('parameter-note').textContent = state.editable ? '仅改变本进程中的连接与查询结果。' : '当前只读，未授权修改。';
  timeline('history',state.personality,'暂无人格演变记录',e =>
    [element('span',phases[e.kind] + ' · v' + e.version),element('span','证据序号 ' + e.evidence)]);
  timeline('pairs',state.life,'暂无心情与生活记录',e => {
    const meter = element('meter');
    meter.min = -1;
    meter.max = 1;
    meter.value = e.valence;
    return [element('span','生活 v' + e.version),meter,element('span','心情 ' + e.valence.toFixed(3)),
      element('small','生活 / 心情 ' + e.life_units + ' / ' + e.mood_units + ' UTF-16')];
  });
  timeline('journal',state.audit,'暂无本地操作',e =>
    [element('span','#' + e.seq + ' ' + actions[e.action]),element('span',e.result === 'stale' ? '版本冲突' :
      e.result === 'read' ? '已读取' : '已应用'),element('small','r' + e.revision + (e.node ? ' · 节点 ' + e.node : ''))]);
  activate(active);
}
async function api(path, row) {
  const response = await fetch('/api/' + path, row === undefined ? {} : {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(row)});
  if (!response.ok) throw new Error(response.status === 409 ? '数据版本已变化，已重新读取。' :
    '操作未完成，请检查本地服务、输入或权限。');
  return response.json();
}
function clearView() {
  ++queryRevision;
  state = null;
  for (const id of ['map','nodes','graph-count','links','history','pairs','journal','rows']) el(id).replaceChildren();
  activate(active);
}
async function refresh() {
  const request = ++generation;
  try {
    const next = await api('state');
    if (request !== generation) return;
    if (next.expires_utc && document.hidden) return;
    if (next.expires_utc && next.expires_utc * 1000 <= Date.now()) throw new Error('授权快照已过期。');
    clearTimeout(timer);
    state = next;
    error('');
    render();
    if (next.expires_utc) {
      timer = setTimeout(() => { clearView(); refresh(); }, Math.min(10000, next.expires_utc * 1000 - Date.now()));
    }
    return next;
  } catch (e) {
    if (request !== generation) return;
    clearTimeout(timer);
    clearView();
    el('status').textContent = '本地数据不可用';
    error(e.message);
  }
}
async function queryNode(node) {
  const selection = ++queryRevision;
  const previous = state;
  const current = () => selection === queryRevision && state?.projection === previous.projection;
  try {
    const result = await api('query',{node,projection:previous.projection});
    if (!current()) return;
    const fresh = await refresh();
    if (!fresh || state !== fresh || selection !== queryRevision || fresh.projection !== previous.projection) return;
    const rows = result.edges.filter(e => state.graph.edges.some(x =>
      x.a === e.a && x.b === e.b && x.weight === e.weight));
    el('links').textContent = '节点 ' + node + ' · ' + (rows.map(e =>
      '#' + (node === e.a ? e.b : e.a) + ' (' + e.weight.toFixed(3) + ')').join('，') || '无可见连接');
  } catch(e) {
    if (!current()) return;
    const fresh = await refresh();
    if (fresh && state === fresh && selection === queryRevision) error(e.message);
  }
}
async function change(action, value) {
  if (!state?.editable || !window.confirm('确认' + actions[action] + '？仅作用于本地隔离工作区。')) return;
  const submitted = draftRevision;
  try {
    await api('change',{revision:state.revision,action,value,confirm:true});
    if (action === 'write' && submitted === draftRevision && el('text').value === value) {
      el('text').value = '';
    }
    await refresh();
  } catch(e) { await refresh(); error(e.message); }
}
for (const button of document.querySelectorAll('nav button')) button.onclick = () => activate(button.dataset.tab);
el('refresh').onclick = refresh;
el('text').oninput = () => { draftRevision++; };
el('search').oninput = el('filter').onchange = () => { if (state) renderRows(); };
el('settings').onsubmit = e => { e.preventDefault(); change('threshold',Number(el('threshold').value)); };
el('write').onsubmit = e => { e.preventDefault(); change('write',el('text').value); };
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    ++generation;
    clearTimeout(timer);
    if (state?.expires_utc) clearView();
  } else refresh();
});
refresh();
