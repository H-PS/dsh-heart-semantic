// Optional QA only. No browser dependency is loaded by the local server.
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const [url, mode] = process.argv.slice(2);
// Delay the delivery of actual API responses, without changing their data.
// Run inside the browser to wait on the click handlers, including refresh.
async function checkSelection(scenario) {
  const buttons = [...document.querySelectorAll('#nodes .entry button')];
  const original = window.fetch;
  const slow = ['first', 'lost'].includes(scenario) ? 0 : 1;
  const overlap = scenario === 'refresh';
  const hide = scenario === 'hide';
  let signal, releaseState, releaseQuery, requests = 0;
  const started = new Promise(resolve => { signal = resolve; });
  const pauseState = new Promise(resolve => { releaseState = resolve; });
  const pauseQuery = new Promise(resolve => { releaseQuery = resolve; });
  window.fetch = async (path, options) => {
    const index = path === '/api/query' ? requests++ : -1;
    const response = await original(path, options);
    if (path === '/api/state' && overlap) {
      signal();
      await pauseState;
    } else if (index === slow || (hide && index === 0)) {
      await pauseQuery;
      if (scenario === 'lost') throw new Error('obsolete response lost');
    }
    return response;
  };
  try {
    const first = buttons[0].onclick();
    if (hide) {
      Object.defineProperty(document,'hidden',{configurable:true,value:true});
      document.dispatchEvent(new Event('visibilitychange'));
      delete document.hidden;
      await refresh();
      releaseQuery();
      await first;
    } else {
      if (overlap) await Promise.race([started, first]);
      const pending = [first, buttons[1].onclick()];
      releaseState();
      await pending[1 - slow];
      releaseQuery();
      await pending[slow];
    }
    return [requests, document.getElementById('links').textContent, document.getElementById('alert').hidden];
  } finally {
    releaseState();
    releaseQuery();
    window.fetch = original;
  }
}

async function run() {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_BIN, headless: true });
  try {
    const page = await browser.newPage({ viewport:{width:1240,height:900} });
    page.setDefaultTimeout(5500);
    const failures = [];
    page.on('pageerror', e => failures.push(e.name));
    await page.route('**/*', route => {
      if (new URL(route.request().url()).origin === url) return route.continue();
      failures.push('external request');
      return route.abort();
    });
    const go = name => page.click('[data-tab="' + name + '"]');
    const state = async () => (await page.request.get(url + '/api/state')).json();
    await page.goto(url);
    await page.waitForSelector('#rows details');
    const initial = await state();
    assert.equal(await page.locator('#digest').textContent(),'SHA-256 · ' + initial.matrix.markdown_sha256.slice(0,12));
    const cards = await page.locator('#rows details').evaluateAll(items =>
      items.map(item => [item.dataset.id, item.querySelector('summary span').textContent,
        item.querySelector('.badge').classList[1], ...Array.from(item.querySelectorAll('dd'), d => d.textContent)]));
    assert.deepEqual(cards,initial.matrix.modules.map(m =>
      [m.id,m.module,m.status,m.review_commit,m.evidence,m.gap,m.rollback]));
    assert.equal(await page.locator('#meter i').count(),cards.length);
    const options = await page.locator('#filter option').evaluateAll(nodes => nodes.map(o => o.value));
    assert.deepEqual(options.sort(), ['', ...Object.keys(initial.matrix.counts)].sort());
    for (const [status, count] of Object.entries(initial.matrix.counts)) {
      await page.selectOption('#filter',status);
      const ids = await page.locator('#rows details').evaluateAll(items => items.map(i => i.dataset.id));
      assert.equal(ids.length,count);
      assert.deepEqual(ids, cards.filter(c => c[2] === status).map(c => c[0]));
    }
    await page.selectOption('#filter','');
    await page.fill('#search','19');
    assert.equal(await page.locator('#rows details').count(),1);
    await page.click('summary');
    await page.waitForSelector('dd');
    await page.fill('#search','');
    let views = 0;
    for (const tab of ['modules','graph','personality','life','audit']) {
      await go(tab);
      assert.ok(await page.locator('#' + tab + ' h1').isVisible());
      if (tab !== 'modules' && (mode !== 'contract' || tab === 'audit')) {
        assert.ok(await page.locator('#' + tab + ' .empty').isVisible());
      }
      views++;
    }
    const labels = {candidate:'候选',review:'审阅',publish:'发布',retire:'退役',rollback:'回滚'};
    const history = await page.locator('#history .entry').evaluateAll(items =>
      items.map(i => Array.from(i.children, c => c.textContent)));
    assert.deepEqual(history, [...initial.personality].reverse().map(e => [
      labels[e.kind] + ' · v' + e.version, '证据序号 ' + e.evidence,
      new Date(e.at * 1000).toISOString().replace('T',' ').slice(0,19) + ' UTC'
    ]));
    const pairs = await page.locator('#pairs .entry').evaluateAll(items =>
      items.map(item => Array.from(item.children, child => child.tagName === 'METER' ? child.value : child.textContent)));
    assert.deepEqual(pairs,[...initial.life].reverse().map(event => [
      '生活 v' + event.version, event.valence, '心情 ' + event.valence.toFixed(3),
      '生活 / 心情 ' + event.life_units + ' / ' + event.mood_units + ' UTF-16',
      new Date(event.at * 1000).toISOString().replace('T',' ').slice(0,19) + ' UTC'
    ]));
    const nodes = await page.locator('#nodes .entry').evaluateAll(items =>
      items.map(item => [item.children[0].textContent,item.children[1].textContent]));
    assert.deepEqual(nodes,initial.graph.nodes.map(node => [
      '#' + node.id + ' · v' + node.version,
      '轮次 ' + node.span[0] + ' · UTF-16 [' + node.span[1] + ', ' + node.span[2] + ')'
    ]));
    assert.equal(await page.locator('#map line').count(),initial.graph.edges.length);
    await go('graph');
    assert.equal(await page.locator('#write').isVisible(),mode === 'isolated');
    let hiddenChecks = 0, queryChecks = 0;
    if (mode === 'contract') {
      const hidden = await page.evaluate(async () => {
        const hide = () => {
          Object.defineProperty(document,'hidden',{configurable:true,value:true});
          document.dispatchEvent(new Event('visibilitychange'));
        };
        const remaining = () => ['nodes','map','graph-count','links','history','pairs','journal'].filter(
          id => document.getElementById(id).hasChildNodes());
        hide();
        const first = remaining();
        delete document.hidden;
        const pending = refresh();
        hide();
        await pending;
        const late = remaining();
        delete document.hidden;
        document.dispatchEvent(new Event('visibilitychange'));
        return [first,late];
      });
      assert.deepEqual(hidden,[[],[]]);
      hiddenChecks = hidden.length;
      await page.waitForSelector('#nodes .entry');
      assert.equal(await page.locator('#nodes .entry').count(),nodes.length);
      assert.equal(await page.locator('#history .entry').count(),history.length);
      assert.equal(await page.locator('#pairs .entry').count(),pairs.length);
      const [first, second] = initial.graph.nodes;
      const link = initial.graph.edges.find(e => [e.a, e.b].includes(first.id) && [e.a, e.b].includes(second.id));
      assert.ok(link);
      const expected = '节点 ' + second.id + ' · #' + first.id + ' (' + link.weight.toFixed(3) + ')';
      for (const scenario of ['second', 'first', 'lost', 'refresh', 'hide']) {
        const result = await page.evaluate(checkSelection, scenario);
        try {
          assert.deepEqual(result, scenario === 'hide' ? [1, '', true] : [2, expected, true]);
        } catch {
          throw new Error('query selection failed for ' + scenario);
        }
        queryChecks++;
      }
      const audit = (await state()).audit;
      assert.equal(audit.length, 9);
      assert.ok(audit.every(e => e.action === 'query' && e.result === 'read'));
    }
    let draftChecks = 0;
    if (mode === 'isolated') {
      page.once('dialog', d => d.dismiss());
      await page.fill('#text','第一条取消的测试');
      await page.click('#write button');
      assert.equal((await state()).revision,0);
      assert.equal(await page.inputValue('#text'),'第一条取消的测试');
      draftChecks++;
      page.on('dialog', d => d.accept());
      // Hold the first write while the operator edits, then retypes the same text.
      const first = '傍晚的咖啡';
      await page.fill('#text',first);
      let release;
      const pending = new Promise(resolve => { release = resolve; });
      await page.route(url + '/api/change', async route => {
        await pending;
        await route.continue();
      }, { times: 1 });
      const sent = page.waitForRequest(url + '/api/change');
      const saved = page.waitForResponse(url + '/api/change');
      await page.click('#write button');
      await sent;
      await page.fill('#text','新草稿');
      await page.fill('#text',first);
      release();
      assert.equal((await saved).status(),200);
      await page.waitForSelector('#nodes .entry');
      assert.equal(await page.inputValue('#text'), first, 'delayed save erased a subsequent edit');
      draftChecks++;
      await page.fill('#text','傍晚的晚霞');
      const write = page.waitForResponse(url + '/api/change');
      await page.click('#write button');
      assert.equal((await write).status(),200);
      await page.waitForFunction(() => document.getElementById('text').value === '');
      draftChecks++;
      // A vertical SVG line has zero bounding-box width even when visibly stroked.
      await page.waitForSelector('#map svg');
      await page.waitForSelector('#map line', {state:'attached'});
      assert.ok(await page.locator('#map line').evaluate(edge => edge.getTotalLength() > 0 &&
        getComputedStyle(edge).stroke !== 'none' && parseFloat(getComputedStyle(edge).strokeWidth) > 0));
      await page.locator('#nodes .entry button').first().click();
      await page.waitForFunction(() => document.getElementById('links').textContent.includes('#2'));
      const draft = '尚未提交的短句';
      await page.fill('#text',draft);
      await go('audit');
      await page.fill('#threshold','100');
      await page.click('#settings button');
      await page.waitForFunction(() => document.querySelectorAll('#journal .entry').length === 4);
      await go('graph');
      assert.equal(await page.inputValue('#text'),draft,'threshold change erased the draft');
      draftChecks++;
      assert.equal(await page.locator('#map line').count(),0);
      await page.locator('#nodes .danger').first().click();
      await page.waitForFunction(() => document.querySelectorAll('#nodes .entry').length === 1);
      assert.equal(await page.inputValue('#text'),draft,'revocation erased the draft');
      draftChecks++;
      const end = await state();
      assert.deepEqual(end.audit.map(a => a.action),['write','write','query','threshold','revoke']);
    }
    await page.setViewportSize({width:375,height:812});
    for (const tab of ['modules','graph','personality','life','audit']) {
      await go(tab);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),tab);
    }
    assert.deepEqual(failures,[]);
    console.log(JSON.stringify({modules:cards.length,views,browser:browser.version(),external:0,
      widths:[1240,375],endRevision:(await state()).revision,historyRows:history.length,
      hiddenChecks,draftChecks,queryChecks,lifeRows:pairs.length,graphRows:nodes.length,filters:Object.keys(initial.matrix.counts),
      matrixSha256:initial.matrix.markdown_sha256}));
  } finally {
    await browser.close();
  }
}
run().catch(e => { console.error(e.name, e.stack.split('\n').slice(-4).join('\n')); process.exitCode=1; });
