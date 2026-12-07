/** Real-photo browser acceptance. Own server, temporary database and public dataset fixtures. */
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(path.join(root, 'frontend/package.json'));
const { chromium, expect } = require('@playwright/test');
const output = path.join(root, '.cache', `photo-browser-${new Date().toISOString().replace(/[:.]/g, '-')}`);
await fs.mkdir(output, { recursive: true });
const port = Number(process.env.BASPANA_PHOTO_E2E_PORT || 8767);
const base = `http://127.0.0.1:${port}`;
const report = { status: 'FAIL', tests: [], errors: [], screenshots: [], isolation: 'own loopback server and temporary SQLite; no user uploads or personal valuations used' };
let server, browser, page, serverLog = '';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function run(name, fn) {
  const start = performance.now();
  try { await fn(); report.tests.push({ name, status: 'PASS', milliseconds: Math.round(performance.now() - start) }); console.log(`PASS ${name}`); }
  catch (error) { report.tests.push({ name, status: 'FAIL', message: String(error.stack || error) }); throw error; }
}
async function predict() {
  const response = page.waitForResponse(r => r.url() === `${base}/api/photo/predict` && r.request().method() === 'POST');
  await page.locator('.photo-submit').click();
  const received = await response;
  assert.equal(received.status(), 200, await received.text());
  const result = await received.json();
  await expect(page.getByTestId('photo-price')).toBeVisible();
  return result;
}
try {
  try { await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(700) }); throw new Error('Port occupied; user server is never reused'); }
  catch (error) { if (String(error.message).includes('Port occupied')) throw error; }
  server = spawn(process.env.PYTHON || 'python', ['-X', 'utf8', 'run.py', '--port', String(port), '--no-browser'], { cwd: root, windowsHide: true, env: { ...process.env, BASPANA_PORT: String(port), BASPANA_DATABASE: path.join(output, 'isolated.sqlite') }, stdio: ['ignore', 'pipe', 'pipe'] });
  server.stdout.on('data', chunk => { serverLog += chunk.toString(); }); server.stderr.on('data', chunk => { serverLog += chunk.toString(); });
  for (let i = 0; i < 180; i++) {
    if (server.exitCode !== null) throw new Error(`Own server failed: ${serverLog}`);
    try { const response = await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(1000) }); if (response.ok) break; } catch {}
    if (i === 179) throw new Error('Own server readiness timeout');
    await sleep(500);
  }
  const metaResponse = await fetch(`${base}/api/photo/meta`); assert.equal(metaResponse.status, 200);
  const meta = await metaResponse.json(); assert.equal(meta.ready, true); assert.ok(meta.examples.length >= 2);
  report.model_id = meta.model_id;
  const files = [];
  for (const item of meta.examples.slice(0, 2)) {
    const response = await fetch(`${base}/api/photo/examples/${encodeURIComponent(item.id)}/image`); assert.equal(response.status, 200);
    const file = path.join(output, `example-${files.length}.jpg`); await fs.writeFile(file, Buffer.from(await response.arrayBuffer())); files.push(file);
  }
  const browserChannel = process.env.BASPANA_BROWSER_CHANNEL || 'msedge';
  browser = await chromium.launch({ headless: true, ...(browserChannel === 'chromium' ? {} : { channel: browserChannel }) });
  page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.on('pageerror', error => report.errors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') report.errors.push(message.text()); });
  await page.goto(`${base}/#photo`);
  await run('Kazakh photo workspace uses Bishkek and USD, no Astana header', async () => {
    await expect(page.getByRole('heading', { name: 'Фото арқылы бағалау', exact: true })).toBeVisible();
    await expect(page.locator('.photo-market')).toContainText('Бішкек');
    await expect(page.locator('.photo-market')).toContainText('USD');
    await expect(page.locator('.topbar .dataset-chip')).toHaveCount(0);
    await expect(page.locator('.photo-form')).toBeVisible();
  });
  await run('Russian translation and explicit market limitation', async () => {
    await page.getByRole('button', { name: 'РУС', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Оценка по фотографии', exact: true })).toBeVisible();
    await expect(page.locator('.photo-boundary')).toContainText('не переносится на Астану');
    await expect(page.locator('.photo-boundary')).toContainText('не проверяет');
    await page.getByRole('button', { name: 'ҚАЗ', exact: true }).click();
  });
  await run('Displayed research metrics match the measured backend results', async () => {
    assert.ok(meta.metrics.length >= 2);
    await expect(page.locator('.photo-metrics tbody tr')).toHaveCount(meta.metrics.length);
    for (let i = 0; i < meta.metrics.length; i++) {
      const metric = meta.metrics[i]; const row = page.locator('.photo-metrics tbody tr').nth(i);
      await expect(row).toContainText(metric.label);
      await expect(row).toContainText(new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 0 }).format(metric.mae_usd));
    }
    await expect(page.locator('.photo-method')).toContainText(meta.cnn.name);
  });
  await run('Public example fills actual file and apartment fields', async () => {
    await page.locator('.photo-example').first().click();
    await expect(page.locator('.photo-preview')).toBeVisible();
    const fields = page.locator('.photo-fields input, .photo-fields select');
    for (let i = 0; i < meta.features.length; i++) await expect(fields.nth(i)).toHaveValue(String(meta.examples[0].features[meta.features[i].name]));
  });
  let first, second;
  await run('Uploaded photograph participates in real CNN price inference', async () => {
    first = await predict(); assert.equal(first.model_id, meta.model_id); assert.ok(first.price_usd > 0); assert.ok(first.tabular_price_usd > 0);
    report.first_prediction = first;
    await page.evaluate(() => window.scrollTo(0, 0));
    const target = path.join(output, 'photo-result-kk-1280.png'); await page.screenshot({ path: target, fullPage: true, animations: 'disabled' }); report.screenshots.push(target);
  });
  await run('Changing only photo changes multimodal price, tabular baseline stays identical', async () => {
    await page.locator('.photo-file-input').setInputFiles(files[1]);
    await expect(page.getByTestId('photo-price')).toHaveCount(0);
    second = await predict(); assert.notEqual(second.photo_sha256, first.photo_sha256); assert.ok(Math.abs(second.price_usd - first.price_usd) > .01); assert.equal(second.tabular_price_usd, first.tabular_price_usd);
    report.fixed_fields_photo_swap = { first_usd: first.price_usd, second_usd: second.price_usd, unchanged_tabular_usd: first.tabular_price_usd, same_features: true };
  });
  await run('Editing a field invalidates displayed result', async () => {
    const field = page.locator('.photo-fields input').first(); const value = Number(await field.inputValue());
    await field.fill(String(value + 1)); await expect(page.getByTestId('photo-price')).toHaveCount(0);
  });
  await run('Late real inference response cannot overwrite edited input', async () => {
    const pendingFeatures = {};
    for (let i = 0; i < meta.features.length; i++) pendingFeatures[meta.features[i].name] = Number(await page.locator('.photo-fields input, .photo-fields select').nth(i).inputValue());
    const pendingImage = await fs.readFile(files[1]);
    let heldResolve, heldReject, releaseResolve;
    const held = new Promise((resolve, reject) => { heldResolve = resolve; heldReject = reject; });
    const release = new Promise(resolve => { releaseResolve = resolve; });
    await page.route('**/api/photo/predict', async route => {
      try {
        // Chromium routing omits uploaded file bytes from postDataBuffer. Rebuild
        // this known public fixture multipart request, then delay its REAL result.
        const response = await page.request.post(`${base}/api/photo/predict`, {
          headers: { Origin: base, 'X-CSRF-Token': route.request().headers()['x-csrf-token'] },
          multipart: { photo: { name: 'delayed-example.jpg', mimeType: 'image/jpeg', buffer: pendingImage }, features: JSON.stringify(pendingFeatures) },
        });
        heldResolve({ status: response.status(), body: await response.text() }); await release;
        try { await route.fulfill({ response }); } catch { /* Client abort after edit is expected. */ }
      } catch (error) { heldReject(error); await route.abort().catch(() => {}); }
    });
    try {
      await page.locator('.photo-submit').click(); const received = await held; assert.equal(received.status, 200, received.body);
      const field = page.locator('.photo-fields input').first(); await field.fill(String(Number(await field.inputValue()) + 1));
    } finally { releaseResolve(); await page.unrouteAll({ behavior: 'wait' }); }
    await expect(page.getByTestId('photo-price')).toHaveCount(0); await expect(page.locator('.photo-submit')).toBeEnabled();
  });
  await run('Unsupported upload type is refused with explicit feedback', async () => {
    await page.locator('.photo-file-input').setInputFiles({ name: 'not-a-photo.txt', mimeType: 'text/plain', buffer: Buffer.from('not a photo') });
    await expect(page.locator('.photo-form [role=alert]')).toContainText('JPEG, PNG'); await expect(page.locator('.photo-preview')).toHaveCount(0);
  });
  await run('Files exceeding 8 MiB are refused before upload', async () => {
    await page.locator('.photo-file-input').setInputFiles({ name: 'large.jpg', mimeType: 'image/jpeg', buffer: Buffer.alloc(8 * 1024 * 1024 + 1) });
    await expect(page.locator('.photo-form [role=alert]')).toContainText('8 МБ');
  });
  await run('Mobile390 layout retains upload, results and readable metrics', async () => {
    await page.locator('.photo-example').first().click(); await expect(page.locator('.photo-preview')).toBeVisible();
    await predict(); await page.setViewportSize({ width: 390, height: 844 });
    await expect.poll(() => page.locator('.sidebar').evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(0);
    const bounds = await page.evaluate(() => ({ scroll: document.documentElement.scrollWidth, width: innerWidth })); assert.ok(bounds.scroll <= bounds.width + 1, JSON.stringify(bounds));
    await expect(page.getByTestId('photo-price')).toBeVisible();
    await page.evaluate(() => window.scrollTo(0, 0));
    const target = path.join(output, 'photo-result-kk-390.png'); await page.screenshot({ path: target, fullPage: true, animations: 'disabled' }); report.screenshots.push(target);
  });
  await run('Clearing photo clears prediction and restores upload control', async () => {
    await page.getByRole('button', { name: 'Фотоны алып тастау', exact: true }).click();
    await expect(page.locator('.photo-preview')).toHaveCount(0); await expect(page.getByTestId('photo-price')).toHaveCount(0);
  });
  assert.deepEqual(report.errors, []);
  report.status = 'PASS';
} finally {
  await browser?.close();
  if (server && server.exitCode === null) { server.kill(); await Promise.race([new Promise(resolve => server.once('exit', resolve)), sleep(5000)]); }
  await fs.writeFile(path.join(output, 'report.json'), JSON.stringify(report, null, 2));
  console.log(`Report: ${path.join(output, 'report.json')}`);
}
