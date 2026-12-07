/** Real local RAG browser acceptance; one own server and temporary SQLite. */
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(path.join(root, 'frontend/package.json'));
const { chromium, expect } = require('@playwright/test');
const output = path.join(root, '.cache', `rag-browser-${new Date().toISOString().replace(/[:.]/g, '-')}`);
await fs.mkdir(output, { recursive: true });
const port = Number(process.env.BASPANA_RAG_E2E_PORT || 8768);
const base = `http://127.0.0.1:${port}`;
const report = { status: 'FAIL', tests: [], errors: [], screenshots: [], actual_answers: [], isolation: 'own loopback server, temporary SQLite; no personal history or private user questions used' };
let server, browser, page, actualAnalogs, serverLog = '';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function run(name, fn) {
  const start = performance.now();
  try { await fn(); report.tests.push({ name, status: 'PASS', milliseconds: Math.round(performance.now() - start) }); console.log(`PASS ${name}`); }
  catch (error) { report.tests.push({ name, status: 'FAIL', message: String(error.stack || error) }); throw error; }
}
async function ask(question) {
  await page.locator('#rag-question').fill(question);
  const response = page.waitForResponse(r => r.url() === `${base}/api/rag/ask` && r.request().method() === 'POST', { timeout: 180000 });
  await page.locator('.rag-ask').click();
  const received = await response;
  assert.equal(received.status(), 200, await received.text());
  const result = await received.json();
  await expect(page.getByTestId('rag-answer')).toBeVisible();
  assert.ok((await page.locator('.rag-answer-text').innerText()).includes(result.answer));
  report.actual_answers.push({ question, answer_mode: result.answer_mode, answer: result.answer, source_ids: result.sources.map(x => x.id), generator: result.generator });
  return result;
}
async function screenshot(name) {
  await page.evaluate(() => window.scrollTo(0, 0));
  const target = path.join(output, name);
  await page.screenshot({ path: target, fullPage: true, animations: 'disabled' });
  report.screenshots.push(target);
}
try {
  try { await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(700) }); throw new Error('Port occupied; user server is never reused'); }
  catch (error) { if (String(error.message).includes('Port occupied')) throw error; }
  server = spawn(process.env.PYTHON || 'python', ['-X', 'utf8', 'run.py', '--port', String(port), '--no-browser'], { cwd: root, windowsHide: true, env: { ...process.env, BASPANA_PORT: String(port), BASPANA_DATABASE: path.join(output, 'isolated.sqlite'), OMP_NUM_THREADS: '2', MKL_NUM_THREADS: '2', OPENBLAS_NUM_THREADS: '2' }, stdio: ['ignore', 'pipe', 'pipe'] });
  server.stdout.on('data', chunk => { serverLog += chunk.toString(); }); server.stderr.on('data', chunk => { serverLog += chunk.toString(); });
  for (let i = 0; i < 180; i++) {
    if (server.exitCode !== null) throw new Error(`Own server failed: ${serverLog}`);
    try { const response = await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(1000) }); if (response.ok) break; } catch {}
    if (i === 179) throw new Error('Own server readiness timeout');
    await sleep(500);
  }
  const metaResponse = await fetch(`${base}/api/rag/meta`); assert.equal(metaResponse.status, 200);
  const meta = await metaResponse.json(); assert.equal(meta.ready, true); assert.equal(meta.generator.ready, true);
  report.generator = meta.generator; report.corpus = meta.corpus;
  const records = JSON.parse(await fs.readFile(path.join(root, 'data/photo_bishkek/records.json'), 'utf8'));
  const trainingIds = new Set(records.filter(x => x.split === 'train').map(x => x.id));
  const browserChannel = process.env.BASPANA_BROWSER_CHANNEL || 'msedge';
  browser = await chromium.launch({ headless: true, ...(browserChannel === 'chromium' ? {} : { channel: browserChannel }) });
  page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(20000);
  page.on('pageerror', error => report.errors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') report.errors.push(message.text()); });
  await page.goto(`${base}/#assistant`);
  await run('Kazakh assistant has explicit separate city and currency, no Astana header', async () => {
    await expect(page.getByRole('heading', { name: 'Baspana көмекші', exact: true })).toBeVisible();
    await expect(page.getByLabel('Нарық', { exact: true })).toHaveValue('bishkek');
    await expect(page.locator('.rag-market')).toContainText('USD');
    await expect(page.locator('.topbar .dataset-chip')).toHaveCount(0);
    await expect(page.locator('.rag-suggestions > button')).toHaveCount(meta.sample_questions.kk.length);
    await expect(page.locator('.rag-ask')).toBeDisabled();
  });
  await run('Russian translation and real generated answer with source citations', async () => {
    await page.getByRole('button', { name: 'РУС', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Помощник Baspana', exact: true })).toBeVisible();
    const result = await ask('Как CNN использует фотографию квартиры?');
    assert.equal(result.answer_mode, 'generated'); assert.ok(result.sources.length > 0); assert.ok(result.generator.model);
    assert.equal(result.generator.style, 'extractive');
    assert.ok(result.validation.citations_and_numbers_checked);
    await expect(page.locator('.rag-extractive-note')).toContainText('Ответ составлен из выдержек источников');
    await expect(page.locator('.rag-citation').first()).toBeVisible();
    await expect(page.locator('.rag-source')).toHaveCount(result.sources.length);
    await screenshot('rag-answer-ru-1280.png');
  });
  await run('Citation opens the actual retrieved evidence, not arbitrary model HTML', async () => {
    const citation = page.locator('.rag-citation').first();
    const id = (await citation.innerText()).slice(1, -1);
    await citation.click();
    const card = page.locator('.rag-source').filter({ has: page.locator(`summary small`, { hasText: id }) });
    await expect(card).toHaveAttribute('open', '');
    await expect(card.locator('.rag-source-content')).toBeVisible();
    assert.ok((await card.locator('.rag-source-reference').innerText()).length > 3);
    await expect(page.locator('.rag-answer script, .rag-answer iframe')).toHaveCount(0);
  });
  await run('Editing a question clears the previous answer', async () => {
    await page.locator('#rag-question').fill('Что объясняет DALE?');
    await expect(page.getByTestId('rag-answer')).toHaveCount(0);
  });
  await run('Late actual generation cannot overwrite edited question', async () => {
    await page.locator('#rag-question').fill('Как CNN использует фотографию квартиры?');
    let heldResolve, heldReject, releaseResolve;
    const held = new Promise((resolve, reject) => { heldResolve = resolve; heldReject = reject; });
    const release = new Promise(resolve => { releaseResolve = resolve; });
    await page.route('**/api/rag/ask', async route => {
      try {
        const response = await route.fetch({ timeout: 180000 });
        heldResolve({ status: response.status(), body: await response.text() }); await release;
        try { await route.fulfill({ response }); } catch { /* Expected client abort after editing. */ }
      } catch (error) { heldReject(error); await route.abort().catch(() => {}); }
    });
    try {
      await page.locator('.rag-ask').click(); const received = await held; assert.equal(received.status, 200, received.body);
      await page.locator('#rag-question').fill('Какая ошибка у модели?');
    } finally { releaseResolve(); await page.unrouteAll({ behavior: 'wait' }); }
    await expect(page.getByTestId('rag-answer')).toHaveCount(0); await expect(page.locator('.rag-ask')).toBeEnabled();
  });
  await run('Unrelated question reports insufficient evidence without invented sources', async () => {
    const result = await ask('Кто выиграл чемпионат мира по футболу в 2030 году?');
    assert.equal(result.answer_mode, 'insufficient_evidence'); assert.deepEqual(result.sources, []);
    await expect(page.locator('.rag-answer-status')).toContainText('недостаточно данных');
  });
  await run('Market and language changes clear stale answers', async () => {
    await page.getByLabel('Рынок', { exact: true }).selectOption('astana');
    await expect(page.getByTestId('rag-answer')).toHaveCount(0);
    await page.getByLabel('Рынок', { exact: true }).selectOption('bishkek');
    await page.getByRole('button', { name: 'ҚАЗ', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Baspana көмекші', exact: true })).toBeVisible();
  });
  await run('Actual analogs use training-only Bishkek records, prices and photographs', async () => {
    await page.getByRole('tab', { name: 'Ұқсас пәтерлер', exact: true }).click();
    const response = page.waitForResponse(r => r.url() === `${base}/api/rag/analogs` && r.request().method() === 'POST', { timeout: 180000 });
    await page.locator('.rag-find').click();
    const received = await response; assert.equal(received.status(), 200, await received.text());
    const result = await received.json(); assert.equal(result.market, 'bishkek'); assert.equal(result.currency, 'USD');
    actualAnalogs = result;
    report.analogs = { answer_mode: result.answer_mode, ids: result.items.map(x => x.id), prices: result.items.map(x => x.price), summary: result.summary, generator: result.generator, validation: result.validation };
    assert.equal(result.answer_mode, 'generated'); assert.equal(result.generator.style, 'extractive');
    for (const item of result.items) assert.ok(result.summary.includes(`[${item.id}]`), `Comparison omitted source ${item.id}`);
    assert.equal(result.items.length, 3); await expect(page.locator('.rag-analog-card')).toHaveCount(3);
    for (const item of result.items) {
      const id = item.record_id;
      assert.ok(trainingIds.has(id), `Not a known training property: ${item.id}`); assert.equal(item.split, 'train');
      const row = records.find(x => x.id === id); assert.equal(item.price, row.price_usd);
      assert.equal(item.currency, 'USD');
      const image = await fetch(`${base}${item.image_url}`); assert.equal(image.status, 200); assert.match(image.headers.get('content-type'), /image\/jpeg/);
    }
    await screenshot('rag-analogs-kk-1280.png');
  });
  await run('Mobile390 analog cards and sources have no horizontal overflow', async () => {
    await page.setViewportSize({ width: 390, height: 844 });
    await expect.poll(() => page.locator('.sidebar').evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(0);
    const bounds = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, width: innerWidth })); assert.ok(bounds.scroll <= bounds.width + 1, JSON.stringify(bounds));
    await screenshot('rag-analogs-kk-390.png');
    await page.locator('.rag-fields input').first().fill('66');
    await expect(page.getByTestId('rag-analogs')).toHaveCount(0);
  });
  await run('Generation unavailable is explicit while actual retrieved analog cards remain visible', async () => {
    // Fault injection reuses the measured records for the identical input;
    // no generated text is invented and no additional LLM call is claimed.
    await page.locator('.rag-fields input').first().fill('65');
    await page.route('**/api/rag/analogs', route => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ...actualAnalogs, answer: null, summary: null, answer_mode: 'evidence_only', generation_error: 'RAG_MODEL_UNAVAILABLE' }) }));
    try {
      await page.locator('.rag-find').click();
      await expect(page.locator('.rag-analog-card')).toHaveCount(3);
      await expect(page.locator('.rag-analog-fallback')).toContainText('мәтіндік салыстыру алынбады');
    } finally { await page.unrouteAll({ behavior: 'wait' }); }
  });
  await run('Kazakh generation and mobile question/source layout', async () => {
    await page.getByRole('tab', { name: 'Сұрақтар', exact: true }).click();
    const result = await ask('CNN суретті қалай пайдаланады?');
    assert.equal(result.answer_mode, 'generated'); assert.ok(result.sources.length); assert.ok(result.validation.citations_and_numbers_checked);
    assert.equal(result.generator.style, 'extractive');
    assert.match(result.answer, /[әғқңөұүһі]/i, 'Kazakh response should contain Kazakh language text');
    const bounds = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, width: innerWidth })); assert.ok(bounds.scroll <= bounds.width + 1, JSON.stringify(bounds));
    await screenshot('rag-answer-kk-390.png');
  });
  assert.deepEqual(report.errors, []);
  report.status = 'PASS';
} finally {
  await browser?.close();
  if (server && server.exitCode === null) { server.kill(); await Promise.race([new Promise(resolve => server.once('exit', resolve)), sleep(5000)]); }
  await fs.writeFile(path.join(output, 'report.json'), JSON.stringify(report, null, 2));
  console.log(`Report: ${path.join(output, 'report.json')}`);
}
