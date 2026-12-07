/** Real-browser acceptance against an isolated local API and SQLite database.
 * Run from any directory: node webapp/tests/browser.mjs
 * No model, catalog or prediction responses are mocked. Two tests deliberately
 * drop a real server response to verify safe retries after uncertain outcomes.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(path.join(root, 'frontend', 'package.json'));
const { chromium, expect } = require('@playwright/test');
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const output = path.join(root, '.cache', `browser-${stamp}`);
await fs.mkdir(output, { recursive: true });
const port = Number(process.env.BASPANA_E2E_PORT || 8766);
const base = `http://127.0.0.1:${port}`;
const database = path.join(output, 'e2e.sqlite');
const report = { started_at: new Date().toISOString(), base_url: base, database, data: 'REAL public Astana asking-price dataset; no synthetic replacement', tests: [], page_errors: [], unexpected_console_errors: [], expected_console_errors: [], screenshots: [] };
let current = '', browser, server;
let serverLog = '';
const allowedConsoleTests = new Set(['prediction lost-response retry is idempotent', 'save lost-response retry and immutable history', 'invalid floors are refused safely', 'catalog request failure is recoverable', 'missing comparison records are disclosed without invented replacements']);
const format = value => new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 0 }).format(value);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const shot = async (page, name) => {
  const language = await page.locator('html').getAttribute('lang');
  if (language !== 'kk') { await page.getByRole('button', { name: 'ҚАЗ', exact: true }).click(); await expect(page.locator('html')).toHaveAttribute('lang', 'kk'); }
  const target = path.join(output, `${name.replace('-ru-', '-kk-')}.png`);
  await page.screenshot({ path: target, fullPage: true, animations: 'disabled' }); report.screenshots.push(target);
  if (language !== 'kk') { await page.getByRole('button', { name: 'РУС', exact: true }).click(); await expect(page.locator('html')).toHaveAttribute('lang', 'ru'); }
};
async function run(name, fn) {
  current = name; const started = performance.now();
  try { await fn(); report.tests.push({ name, status: 'PASS', duration_ms: Math.round(performance.now() - started) }); console.log(`PASS ${name}`); }
  catch (error) { report.tests.push({ name, status: 'FAIL', duration_ms: Math.round(performance.now() - started), error: String(error.stack || error) }); throw error; }
}
async function navigate(page, label) { await page.locator('.nav-list').getByRole('button', { name: new RegExp(`^${label}(?: \\d)?$`) }).click(); }
async function noOverflow(page) {
  if (page.viewportSize().width < 760 && !(await page.locator('.sidebar').getAttribute('class')).includes('is-open')) {
    await expect.poll(() => page.locator('.sidebar').evaluate(element => element.getBoundingClientRect().right)).toBeLessThanOrEqual(0);
  }
  const bounds = await page.evaluate(() => ({ width: innerWidth, scroll: document.documentElement.scrollWidth })); assert.ok(bounds.scroll <= bounds.width + 1, JSON.stringify(bounds));
}

try {
  try { await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(800) }); throw new Error(`Port ${port} is already in use; refusing to touch an existing server`); }
  catch (error) { if (String(error.message).includes('already in use')) throw error; }
  server = spawn(process.env.PYTHON || 'python', ['-X', 'utf8', 'run.py', '--port', String(port), '--no-browser'], { cwd: root, windowsHide: true, env: { ...process.env, BASPANA_DATABASE: database, BASPANA_PORT: String(port) }, stdio: ['ignore', 'pipe', 'pipe'] });
  server.stdout.on('data', chunk => { serverLog += chunk.toString(); });
  server.stderr.on('data', chunk => { serverLog += chunk.toString(); });
  for (let attempt = 0; attempt < 90; attempt++) {
    if (server.exitCode !== null) throw new Error(`Isolated server exited: ${serverLog}`);
    try { const response = await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(1000) }); if (response.ok) break; }
    catch { /* wait for model loading */ }
    if (attempt === 89) throw new Error('Isolated server did not become ready');
    await sleep(500);
  }
  const meta = await (await fetch(`${base}/api/meta`)).json();
  const research = await (await fetch(`${base}/api/research`)).json();
  const documentedExample = JSON.parse(await fs.readFile(path.join(root, '..', 'deep_learning_20261125', 'example_prediction.json'), 'utf8'));
  report.dataset_count = meta.dataset.count;
  report.model_version = meta.model.version;
  report.primary_metric_key = research.model.metric_key || 'mlp';
  const browserChannel = process.env.PLAYWRIGHT_CHANNEL || 'chrome';
  browser = await chromium.launch({ headless: true, ...(browserChannel === 'chromium' ? {} : { channel: browserChannel }) });
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, locale: 'kk-KZ', acceptDownloads: true });
  const page = await context.newPage();
  page.on('pageerror', error => report.page_errors.push({ test: current, message: error.message }));
  page.on('console', message => {
    if (message.type() !== 'error') return;
    const entry = { test: current, message: message.text() };
    if (allowedConsoleTests.has(current) && /Failed to load resource|net::ERR_FAILED/.test(message.text())) report.expected_console_errors.push(entry);
    else report.unexpected_console_errors.push(entry);
  });

  await run('Kazakh default, real metadata and empty history', async () => {
    await page.goto(base);
    await expect(page.getByRole('heading', { name: 'Пәтер құнын бағалау', exact: true })).toBeVisible();
    await expect(page.locator('html')).toHaveAttribute('lang', 'kk');
    await expect(page.locator('.dataset-chip')).toContainText(format(meta.dataset.count));
    await expect(page.locator('#input-area_m2')).toHaveValue(String(meta.features.find(item => item.name === 'area_m2').default));
    await navigate(page, 'Тарих');
    await expect(page.getByRole('heading', { name: 'Алғашқы бағалауды сақтаңыз' })).toBeVisible();
    await navigate(page, 'Бағалау');
    await noOverflow(page);
    await shot(page, 'estimate-empty-kk-1280');
  });
  await run('Russian toggle preserves form and persists on reload', async () => {
    await page.locator('#input-area_m2').fill('64.5');
    await page.getByRole('button', { name: 'РУС', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Оценка стоимости квартиры', exact: true })).toBeVisible();
    await expect(page.locator('#input-area_m2')).toHaveValue('64.5');
    await page.reload();
    await expect(page.locator('html')).toHaveAttribute('lang', 'ru');
    await expect(page.getByLabel('Общая площадь', { exact: true })).toBeVisible();
    await expect(page.locator('#input-area_m2')).toHaveValue('64.5');
  });
  let predicted;
  await run('estimate uses the real neural model and calibrated interval', async () => {
    const responsePromise = page.waitForResponse(response => response.url().endsWith('/api/predict') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Оценить', exact: true }).click();
    const response = await responsePromise;
    assert.equal(response.status(), 200); predicted = await response.json();
    assert.equal(predicted.model_version, documentedExample.model_version);
    assert.deepEqual(predicted.features, documentedExample.features);
    assert.ok(Math.abs(predicted.prediction.price_kzt - documentedExample.prediction.price_kzt) < 1e-6);
    report.example_prediction = { features: predicted.features, prediction: predicted.prediction, model_version: predicted.model_version };
    assert.ok(Number.isFinite(predicted.prediction.price_kzt));
    assert.ok(predicted.prediction.interval80_low_kzt < predicted.prediction.interval80_high_kzt);
    await expect(page.locator('.result-value')).toContainText(format(predicted.prediction.price_kzt));
    await expect(page.locator('.result-details')).toContainText(format(predicted.prediction.interval80_low_kzt));
    assert.equal(await page.locator('.comparable-row').count(), 3);
    await shot(page, 'estimate-result-ru-1280');
  });
  await run('prediction lost-response retry is idempotent', async () => {
    let lostResult, firstKey, secondKey;
    await page.route('**/api/predict', async route => { firstKey = route.request().headers()['idempotency-key']; const response = await route.fetch(); lostResult = await response.json(); await route.abort('failed'); }, { times: 1 });
    await page.getByRole('button', { name: 'Оценить', exact: true }).click();
    await expect(page.getByRole('alert')).toContainText('Не удалось связаться');
    await page.route('**/api/predict', async route => { secondKey = route.request().headers()['idempotency-key']; await route.continue(); }, { times: 1 });
    const responsePromise = page.waitForResponse(response => response.url().endsWith('/api/predict') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Оценить', exact: true }).click();
    const response = await responsePromise; predicted = await response.json();
    assert.equal(response.status(), 200); assert.ok(firstKey); assert.equal(firstKey, secondKey); assert.equal(predicted.id, lostResult.id);
    await expect(page.locator('.result-value')).toContainText(format(predicted.prediction.price_kzt));
  });
  let saved;
  const title = `Browser acceptance ${stamp}`;
  await run('save lost-response retry and immutable history', async () => {
    await page.getByRole('button', { name: 'Сохранить', exact: true }).click();
    await page.getByLabel('Название оценки', { exact: true }).fill(title);
    let lostSave;
    await page.route('**/api/valuations', async route => { if (route.request().method() !== 'POST') return route.continue(); const response = await route.fetch(); lostSave = await response.json(); await route.abort('failed'); }, { times: 1 });
    await page.getByRole('button', { name: 'Сохранить в историю', exact: true }).click();
    await expect(page.getByRole('alert')).toContainText('Не удалось связаться');
    const responsePromise = page.waitForResponse(response => response.url().endsWith('/api/valuations') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Сохранить в историю', exact: true }).click();
    const response = await responsePromise; saved = await response.json();
    assert.equal(response.status(), 200); assert.equal(saved.id, lostSave.id); assert.equal(saved.id, predicted.id);
    await expect(page.getByRole('button', { name: 'Сохранено', exact: true })).toBeDisabled();
    await navigate(page, 'История');
    await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
    await page.reload();
    await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
    assert.equal(await page.locator('.history-row').count(), 1);
    const downloadPromise = page.waitForEvent('download');
    await page.getByRole('link', { name: `Скачать JSON: ${title}`, exact: true }).click();
    const download = await downloadPromise; const target = path.join(output, 'exported-valuation.json'); await download.saveAs(target);
    const exported = JSON.parse(await fs.readFile(target, 'utf8'));
    assert.equal(exported.id, saved.id); assert.equal(exported.title, title); assert.equal(exported.prediction.price_kzt, saved.prediction.price_kzt);
    await page.getByRole('button', { name: 'Открыть', exact: true }).click();
    await expect(page.locator('.result-value')).toContainText(format(saved.prediction.price_kzt));
    await expect(page.getByRole('button', { name: 'Сохранено', exact: true })).toBeDisabled();
  });
  await run('catalog pagination, actual filters and detail-to-form', async () => {
    await navigate(page, 'Объекты');
    await expect(page.locator('.catalog-table tbody tr')).toHaveCount(12);
    const firstName = await page.locator('.catalog-table tbody tr').first().innerText();
    const nextResponse = page.waitForResponse(response => response.url().includes('/api/properties?') && new URL(response.url()).searchParams.get('page') === '2');
    await page.getByRole('button', { name: 'Следующая страница', exact: true }).click();
    const secondPage = await (await nextResponse).json();
    assert.equal(secondPage.page, 2); assert.ok(secondPage.items.length);
    await expect(page.locator('.pagination-controls:visible')).toContainText('2 /');
    assert.notEqual(await page.locator('.catalog-table tbody tr').first().innerText(), firstName);
    const district = secondPage.items[0].features.district;
    await page.locator('#filter-district').selectOption(district);
    const filterResponse = page.waitForResponse(response => response.url().includes('/api/properties?') && new URL(response.url()).searchParams.get('rooms') === '2');
    await page.locator('#filter-rooms').fill('2');
    const filtered = await (await filterResponse).json();
    assert.ok(filtered.total > 0); assert.ok(filtered.items.every(item => item.features.district === district && item.features.rooms === 2));
    await expect(page.locator('.catalog-table tbody tr')).toHaveCount(filtered.items.length);
    await page.getByRole('button', { name: 'Подробнее', exact: true }).first().click();
    await expect(page.getByRole('dialog')).toBeVisible();
    await expect(page.getByRole('dialog')).toContainText(format(filtered.items[0].price_kzt));
    await page.getByRole('button', { name: 'Оценить эту квартиру', exact: true }).click();
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(page.locator('#input-area_m2')).toHaveValue(String(filtered.items[0].features.area_m2));
    await expect(page.locator('#input-district')).toHaveValue(filtered.items[0].features.district);
    await expect(page.locator('.result-value')).toHaveCount(0);
  });
  await run('outside-training input has no invented interval', async () => {
    await page.locator('#input-area_m2').fill('450');
    const responsePromise = page.waitForResponse(response => response.url().endsWith('/api/predict') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Оценить', exact: true }).click();
    const response = await responsePromise; const body = await response.json();
    assert.equal(response.status(), 200); assert.equal(body.prediction.interval80_low_kzt, null); assert.equal(body.prediction.interval80_high_kzt, null); assert.equal(body.prediction.nominal_coverage, null);
    await expect(page.locator('.result-details')).toContainText('Не рассчитан');
    await expect(page.locator('.notice-warning')).toContainText('за пределами обучающих данных');
    assert.ok(!/NaN|undefined|null/.test(await page.locator('.result-panel').innerText()));
    await shot(page, 'outside-training-no-interval');
  });
  await run('invalid floors are refused safely', async () => {
    const previous = await page.locator('.result-value').innerText();
    let requests = 0;
    const count = request => { if (request.url().endsWith('/api/predict') && request.method() === 'POST') requests++; };
    page.on('request', count);
    await page.locator('#input-current_floor').fill('20');
    await page.locator('#input-total_floors').fill('2');
    await page.getByRole('button', { name: 'Оценить', exact: true }).click();
    await expect(page.locator('#input-current_floor')).toHaveAttribute('aria-invalid', 'true');
    await expect(page.locator('#input-current_floor')).toBeFocused();
    await expect(page.locator('#error-current_floor')).toBeVisible();
    await expect(page.locator('.result-value')).toHaveText(previous);
    assert.equal(requests, 0, 'Invalid form must not call the API');
    page.off('request', count);
    await page.locator('#input-current_floor').fill('6'); await page.locator('#input-total_floors').fill('10');
  });
  await run('research shows actual metrics, DALE and support counts', async () => {
    await navigate(page, 'Исследование');
    await expect(page.getByRole('heading', { name: 'Модель и исследование', exact: true })).toBeVisible();
    const comparison = page.getByRole('region', { name: 'Таблица сравнения моделей', exact: true });
    await expect(comparison.locator('tbody tr')).toHaveCount(research.metrics.length);
    for (const metric of research.metrics) {
      const row = comparison.locator('tbody tr').filter({ has: page.getByRole('cell', { name: metric.model, exact: true }) });
      await expect(row).toContainText(format(metric.mae_kzt)); await expect(row).toContainText(format(metric.rmse_kzt));
    }
    const currentMetric = research.metrics.find(row => row.model === report.primary_metric_key);
    assert.ok(currentMetric, 'Active metric must exist in measured results');
    await expect(comparison.locator('tr.current-model')).toHaveCount(1);
    await expect(comparison.locator('tr.current-model td').first()).toHaveText(currentMetric.model);
    await expect(page.locator('.metrics-summary .metric-cell').first()).toContainText(format(currentMetric.mae_kzt));
    const daleSelect = page.getByRole('combobox', { name: 'Выберите признак', exact: true });
    assert.equal(await daleSelect.locator('option').count(), research.dale.length);
    const series = research.dale.find(item => item.effects && item.effects.length > 1) || research.dale[0];
    await daleSelect.selectOption(series.feature);
    await expect(page.locator('.chart-count-row:visible .count-cell')).toHaveCount(series.counts.length);
    if (series.effects) await expect(page.getByRole('img', { name: 'Глобальный эффект признака на оценку модели' })).toBeVisible();
    await noOverflow(page); await shot(page, 'research-ru-1280');
  });
  await run('deep learning shows real architecture, five-seed results and inspectable curves in KK and RU', async () => {
    const deep = research.deep_learning;
    assert.ok(deep, 'Activated deep-learning results are required; an absent experiment is not a passing check');
    assert.equal(research.model.name, 'FT-Transformer-inspired');
    assert.equal(deep.selected_family, 'transformer3_cls');
    assert.equal(deep.architecture.blocks, 3);
    assert.equal(deep.architecture.d_token, 32);
    assert.equal(deep.architecture.heads, 4);
    assert.equal(deep.seed_summary.length, 6);
    assert.ok(deep.seed_summary.every(row => row.runs === 5));
    assert.ok(deep.training_history.length > 0);
    const cv = research.cross_validation;
    assert.ok(cv, 'Completed supplemental grouped CV must be present in this release');
    assert.equal(cv.used_for_deployment_selection, false);
    assert.equal(cv.outer_folds, 3);
    assert.deepEqual(cv.neural_seeds, [42, 43, 44]);
    assert.equal(cv.summary.length, 4);
    assert.equal(cv.summary.reduce((sum, row) => sum + row.runs, 0), 30);
    const errors = research.error_analysis;
    assert.ok(errors, 'Actual descriptive subgroup errors must be present');
    assert.equal(errors.used_for_selection, false);
    assert.equal(errors.groups.train_price_quartile.length, 4);
    assert.equal(errors.groups.train_price_quartile.reduce((sum, row) => sum + row.n, 0), research.split.test);
    report.deep_learning = { selected_family: deep.selected_family, selected_seed: deep.selected_seed, families: deep.seed_summary.length, actual_runs: deep.seed_summary.reduce((sum, row) => sum + row.runs, 0), selected_epochs: deep.training_history.length };
    report.cross_validation = { protocol_hash: cv.protocol_hash, pool_rows: cv.pool_rows, outer_folds: cv.outer_folds, actual_runs: cv.summary.reduce((sum, row) => sum + row.runs, 0) };
    for (const lang of ['ru', 'kk']) {
      await page.getByRole('button', { name: lang === 'kk' ? 'ҚАЗ' : 'РУС', exact: true }).click();
      await expect(page.locator('html')).toHaveAttribute('lang', lang);
      const section = page.getByRole('region', { name: lang === 'kk' ? 'Терең оқыту тәжірибесі' : 'Эксперимент глубокого обучения', exact: true });
      await expect(section.getByRole('heading', { name: lang === 'kk' ? 'Нейрондық желінің ішінде' : 'Внутри нейронной сети', exact: true })).toBeVisible();
      await expect(section.locator('.deep-seed')).toContainText(String(deep.selected_seed));
      await expect(section.locator('.deep-architecture li')).toHaveCount(4);
      await expect(section.locator('.deep-architecture')).toContainText(`${deep.architecture.blocks} × Transformer`);
      await expect(section.locator('.deep-architecture')).toContainText('CLS → LayerNorm → Linear → expm1');
      const chart = section.getByRole('img', { name: lang === 'kk' ? 'Эпохалар бойынша оқыту және валидация шығыны' : 'Ошибка обучения и валидации по эпохам', exact: true });
      await expect(chart).toBeVisible();
      await expect(chart.locator('polyline')).toHaveCount(2);
      for (const line of await chart.locator('polyline').all()) {
        const points = (await line.getAttribute('points')).trim().split(/\s+/).map(pair => pair.split(',').map(Number));
        assert.equal(points.length, deep.training_history.length);
        assert.ok(points.every(pair => pair.length === 2 && pair.every(Number.isFinite)));
      }
      const historyDetails = section.locator('details');
      if (await historyDetails.getAttribute('open') === null) await historyDetails.locator('summary').click();
      await expect(section.locator('.deep-history tbody tr')).toHaveCount(deep.training_history.length);
      const localFormat = (value, digits) => page.evaluate(({ value, digits }) => value.toLocaleString('ru-RU', { maximumFractionDigits: digits }), { value, digits });
      for (const index of [0, deep.training_history.length - 1]) {
        const actual = deep.training_history[index];
        const cells = section.locator('.deep-history tbody tr').nth(index).locator('td');
        await expect(cells.nth(0)).toHaveText(String(actual.epoch));
        await expect(cells.nth(1)).toHaveText(await localFormat(actual.train_mse_standardized_log, 6));
        await expect(cells.nth(2)).toHaveText(await localFormat(actual.validation_mse_standardized_log, 6));
      }
      await historyDetails.locator('summary').click();
      await expect(section.locator('.deep-seed-table tbody tr')).toHaveCount(6);
      for (const actual of deep.seed_summary) {
        const row = section.locator('.deep-seed-table tbody tr').filter({ has: page.getByRole('cell', { name: actual.label, exact: true }) });
        await expect(row.locator('td').nth(1)).toHaveText('5');
        await expect(row.locator('td').nth(2)).toHaveText(`${await localFormat(actual.mae_mean_kzt / 1e6, 2)} ± ${await localFormat(actual.mae_sd_kzt / 1e6, 2)}`);
        await expect(row.locator('td').nth(3)).toHaveText(`${await localFormat(actual.rmse_mean_kzt / 1e6, 2)} ± ${await localFormat(actual.rmse_sd_kzt / 1e6, 2)}`);
      }
      await expect(section.getByRole('heading', { name: lang === 'kk' ? 'Басқа бөліністерде қалай жұмыс істейді?' : 'Как меняется качество на других разбиениях?', exact: true })).toBeVisible();
      const cvRegion = section.getByRole('region', { name: lang === 'kk' ? 'Cross-validation нәтижелері' : 'Результаты cross-validation', exact: true });
      await expect(cvRegion.locator('tbody tr')).toHaveCount(cv.summary.length);
      for (const actual of cv.summary) {
        const row = cvRegion.locator('tbody tr').filter({ has: page.getByRole('cell', { name: actual.label, exact: true }) });
        await expect(row.locator('td').nth(1)).toHaveText(String(actual.runs));
        await expect(row.locator('td').nth(2)).toHaveText(`${await localFormat(actual.mae_mean_kzt / 1e6, 2)} ± ${await localFormat(actual.mae_sd_kzt / 1e6, 2)}`);
        await expect(row.locator('td').nth(3)).toHaveText(`${await localFormat(actual.rmse_mean_kzt / 1e6, 2)} ± ${await localFormat(actual.rmse_sd_kzt / 1e6, 2)}`);
        await expect(row.locator('td').nth(4)).toHaveText(`${await localFormat(actual.r2_mean, 3)} ± ${await localFormat(actual.r2_sd, 3)}`);
      }
      const cvPanel = section.locator('.deep-panel').filter({ has: page.locator('.deep-cv-table') });
      await expect(cvPanel).toContainText(await localFormat(cv.pool_rows, 0));
      await expect(cvPanel).toContainText(lang === 'kk' ? 'қолданбадағы модельді ауыстыруға пайдаланылмады' : 'не использовались для смены модели приложения');
      await expect(section.getByRole('heading', { name: lang === 'kk' ? 'Жалпы көрсеткіштің артында не бар?' : 'Что скрывает средний результат?', exact: true })).toBeVisible();
      const errorsRegion = section.getByRole('region', { name: lang === 'kk' ? 'Баға топтары бойынша өлшемдер' : 'Метрики ценовых групп', exact: true });
      await expect(errorsRegion.locator('tbody tr')).toHaveCount(4);
      for (const [index, actual] of errors.groups.train_price_quartile.entries()) {
        const cells = errorsRegion.locator('tbody tr').nth(index).locator('td');
        await expect(cells.nth(1)).toHaveText(String(actual.n));
        await expect(cells.nth(2)).toHaveText(await localFormat(actual.mae_kzt / 1e6, 2));
        await expect(cells.nth(3)).toHaveText(`${await localFormat(actual.coverage * 100, 2)}%`);
      }
      const errorsPanel = section.locator('.deep-panel').filter({ has: page.locator('.deep-error-table') });
      await expect(errorsPanel).toContainText(lang === 'kk' ? 'нақты бағасы алдын ала белгісіз' : 'фактическая цена заранее неизвестна');
      const protocol = section.getByRole('button', { name: lang === 'kk' ? 'Тәжірибе шарты' : 'Условия эксперимента', exact: true });
      if (await protocol.getAttribute('aria-expanded') !== 'true') await protocol.click();
      await expect(protocol).toHaveAttribute('aria-expanded', 'true');
      await expect(section.locator('.deep-protocol')).toContainText(deep.protocol.seeds.join(', '));
      await expect(section.locator('.deep-protocol')).toContainText(lang === 'kk' ? 'жаңа соқыр тест деп саналмайды' : 'не считается новым слепым тестом');
      await expect(section.locator('.deep-protocol')).toContainText(deep.diagnostics.gradient_max_scaled_error.toExponential(2));
      assert.ok(!/NaN|undefined|null/.test(await section.innerText()));
      await noOverflow(page);
    }
    await shot(page, 'deep-research-kk-1280');
    await page.getByRole('button', { name: 'РУС', exact: true }).click();
  });
  await run('catalog filters expose an honest empty state', async () => {
    await navigate(page, 'Объекты');
    const responsePromise = page.waitForResponse(response => response.url().includes('/api/properties?') && new URL(response.url()).searchParams.get('min_area') === '499');
    await page.locator('#min-area').fill('499');
    const body = await (await responsePromise).json(); assert.equal(body.total, 0);
    await expect(page.getByRole('heading', { name: 'Объекты не найдены' })).toBeVisible();
    await page.getByRole('button', { name: 'Сбросить фильтры' }).click();
    await expect(page.locator('.catalog-table tbody tr')).toHaveCount(12);
  });
  await run('catalog request failure is recoverable', async () => {
    await navigate(page, 'Оценка');
    await page.route('**/api/properties?**', route => route.abort('failed'), { times: 1 });
    await navigate(page, 'Объекты');
    await page.locator('#filter-sort').selectOption('price_desc');
    await expect(page.getByRole('heading', { name: 'Не удалось загрузить данные' })).toBeVisible();
    await page.getByRole('button', { name: 'Повторить', exact: true }).click();
    await expect(page.locator('.catalog-table tbody tr')).toHaveCount(12);
  });
  await run('late save response cannot mark another prediction as saved', async () => {
    await navigate(page, 'Оценка');
    await page.locator('#input-area_m2').fill('67');
    const responseA = page.waitForResponse(response => response.url().endsWith('/api/predict') && response.request().method() === 'POST');
    await page.getByRole('button', { name: 'Оценить', exact: true }).click();
    const resultA = await (await responseA).json();
    await page.getByRole('button', { name: 'Сохранить', exact: true }).click();
    await page.getByLabel('Название оценки', { exact: true }).fill('Delayed save A');
    let release, captured;
    const gate = new Promise(resolve => { release = resolve; });
    const fetched = new Promise(resolve => { captured = resolve; });
    await page.route('**/api/valuations', async route => {
      if (route.request().method() !== 'POST') return route.continue();
      const response = await route.fetch(); captured();
      await gate; await route.fulfill({ response });
    }, { times: 1 });
    await page.getByRole('button', { name: 'Сохранить в историю', exact: true }).click();
    try {
      await fetched;
      await navigate(page, 'Объекты');
      await page.getByRole('button', { name: 'Подробнее', exact: true }).first().click();
      await page.getByRole('button', { name: 'Оценить эту квартиру', exact: true }).click();
      const responseB = page.waitForResponse(response => response.url().endsWith('/api/predict') && response.request().method() === 'POST');
      await page.getByRole('button', { name: 'Оценить', exact: true }).click();
      const resultB = await (await responseB).json();
      assert.notEqual(resultA.id, resultB.id);
      const receipt = page.waitForResponse(response => response.url().endsWith('/api/valuations') && response.request().method() === 'POST');
      release(); await receipt;
      await expect(page.locator('.result-value')).toContainText(format(resultB.prediction.price_kzt));
      await expect(page.getByRole('button', { name: 'Сохранить', exact: true })).toBeEnabled();
      assert.equal(await page.locator(`.result-panel a[href*="${resultA.id}"]`).count(), 0);
      const savedA = await (await context.request.get(`${base}/api/valuations/${resultA.id}`)).json();
      assert.equal(savedA.title, 'Delayed save A');
    } finally { release(); }
  });
  const fixtures = [];
  await run('history search, sorting and pagination use real saved data', async () => {
    const token = (await (await context.request.get(`${base}/api/session`)).json()).csrf_token;
    const headers = { Origin: base, 'X-CSRF-Token': token };
    const defaults = Object.fromEntries(meta.features.map(field => [field.name, field.default]));
    for (let index = 0; index < 22; index++) {
      const predictionResponse = await context.request.post(`${base}/api/predict`, { headers, data: { features: { ...defaults, area_m2: index === 21 ? 450 : 50 + index } } });
      assert.equal(predictionResponse.status(), 200);
      const prediction = await predictionResponse.json();
      const savedResponse = await context.request.post(`${base}/api/valuations`, { headers, data: { prediction_id: prediction.id, title: `Таңдау ${String(index + 1).padStart(2, '0')}` } });
      assert.equal(savedResponse.status(), 200); fixtures.push(await savedResponse.json());
    }
    await navigate(page, 'История');
    const filteredHistory = page.waitForResponse(response => response.url().includes('/api/valuations?') && new URL(response.url()).searchParams.get('q') === 'ТАҢДАУ');
    await page.getByLabel('Поиск по названию', { exact: true }).fill('ТАҢДАУ');
    assert.equal((await (await filteredHistory).json()).total, 22);
    await expect(page.locator('.history-row')).toHaveCount(20);
    await page.getByRole('button', { name: 'Следующая страница', exact: true }).click();
    await expect(page.locator('.history-row')).toHaveCount(2);
    await page.locator('#history-sort').selectOption('price_desc');
    await expect(page.locator('.history-row')).toHaveCount(20);
    const ordered = [...fixtures].sort((a, b) => b.prediction.price_kzt - a.prediction.price_kzt || a.id.localeCompare(b.id));
    await expect(page.locator('.history-row').first()).toContainText(ordered[0].title);
    await page.getByLabel('Поиск по названию', { exact: true }).fill('Таңдау 22');
    await expect(page.locator('.history-row')).toHaveCount(1);
    const reportLink = page.locator(`.history-row a[href$="/${fixtures[21].id}/report?lang=ru"]`);
    await expect(reportLink).toHaveAttribute('target', '_blank');
    const popupPromise = page.waitForEvent('popup'); await reportLink.click();
    const printable = await popupPromise; await printable.waitForLoadState();
    await expect(printable.locator('h1')).toContainText('Таңдау 22');
    await expect(printable.locator('header')).toContainText('Отчёт');
    await expect(printable.locator('body')).toContainText('Таңдау 22');
    await expect(printable.locator('body')).toContainText(fixtures[21].model_version);
    await expect(printable.locator('body')).toContainText('Ctrl+P');
    assert.ok(!/NaN|undefined/.test(await printable.locator('body').innerText()));
    await printable.emulateMedia({ media: 'print' });
    await printable.pdf({ path: path.join(output, 'valuation-report.pdf'), format: 'A4', printBackground: true });
    await printable.close(); await noOverflow(page);
  });
  await run('three saved comparisons restore, preserve missing intervals and reopen', async () => {
    const selected = [fixtures[0], fixtures[1], fixtures[21]];
    for (const item of selected) {
      await page.getByLabel('Поиск по названию', { exact: true }).fill(item.title);
      await expect(page.locator('.history-row')).toHaveCount(1);
      await page.getByRole('button', { name: `Добавить к сравнению: ${item.title}`, exact: true }).click();
    }
    await page.getByLabel('Поиск по названию', { exact: true }).fill(fixtures[2].title);
    await expect(page.getByRole('button', { name: `Добавить к сравнению: ${fixtures[2].title}`, exact: true })).toBeDisabled();
    await navigate(page, 'Сравнение');
    let region = page.getByRole('region', { name: 'Таблица сравнения оценок', exact: true });
    await expect(region.locator('thead h2')).toHaveCount(3);
    for (const item of selected) await expect(region).toContainText(format(item.prediction.price_kzt));
    await expect(region).toContainText('Не рассчитан');
    assert.deepEqual(await page.evaluate(() => JSON.parse(localStorage.getItem('baspana-compare-v1'))), selected.map(item => item.id));
    await page.reload();
    region = page.getByRole('region', { name: 'Таблица сравнения оценок', exact: true });
    await expect(region.locator('thead h2')).toHaveCount(3);
    await noOverflow(page); await shot(page, 'comparison-ru-1280');
    await page.setViewportSize({ width: 390, height: 844 });
    await noOverflow(page); await shot(page, 'comparison-ru-390');
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.getByRole('button', { name: `Убрать из сравнения: ${selected[0].title}`, exact: true }).click();
    await expect(region.locator('thead h2')).toHaveCount(2);
    await region.getByRole('button', { name: 'Открыть в форме', exact: true }).first().click();
    await expect(page.locator('#input-area_m2')).toHaveValue(String(selected[1].features.area_m2));
    await expect(page.locator('.result-value')).toContainText(format(selected[1].prediction.price_kzt));
    await expect(page.getByRole('button', { name: 'Сохранено', exact: true })).toBeDisabled();
    await navigate(page, 'Сравнение');
    await page.getByRole('button', { name: 'Очистить', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Выберите оценки для сравнения', exact: true })).toBeVisible();
    assert.equal((await (await context.request.get(`${base}/api/valuations/${selected[0].id}`)).json()).id, selected[0].id);
  });
  await run('missing comparison records are disclosed without invented replacements', async () => {
    await page.evaluate(id => localStorage.setItem('baspana-compare-v1', JSON.stringify([id, 'missing-saved-record'])), fixtures[0].id);
    await page.reload();
    await expect(page.getByRole('status')).toContainText('не найдена');
    const region = page.getByRole('region', { name: 'Таблица сравнения оценок', exact: true });
    await expect(region.locator('thead h2')).toHaveCount(1);
    await expect(region).toContainText(fixtures[0].title);
    assert.deepEqual(await page.evaluate(() => JSON.parse(localStorage.getItem('baspana-compare-v1'))), [fixtures[0].id]);
    await page.getByRole('button', { name: 'Очистить', exact: true }).click();
  });
  await run('responsive 390px, keyboard drawer and language switch', async () => {
    await navigate(page, 'Объекты');
    await page.setViewportSize({ width: 390, height: 844 });
    await noOverflow(page); await shot(page, 'catalog-ru-390');
    await page.locator('.property-name').first().click();
    await expect(page.getByRole('dialog')).toBeVisible(); await noOverflow(page);
    await page.keyboard.press('Escape'); await expect(page.getByRole('dialog')).toHaveCount(0);
    await page.getByRole('button', { name: 'Открыть меню' }).click();
    await expect(page.locator('.sidebar')).toHaveClass(/is-open/);
    await navigate(page, 'Оценка');
    await expect(page.locator('.sidebar')).not.toHaveClass(/is-open/);
    await page.getByRole('button', { name: 'ҚАЗ', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Пәтер құнын бағалау' })).toBeVisible();
    await noOverflow(page); await shot(page, 'estimate-kk-390');
    await page.getByRole('button', { name: 'Мәзірді ашу' }).click();
    await navigate(page, 'Зерттеу');
    const deep = page.getByRole('region', { name: 'Терең оқыту тәжірибесі', exact: true });
    await expect(deep.getByRole('heading', { name: 'Нейрондық желінің ішінде', exact: true })).toBeVisible();
    await expect(deep.locator('.deep-seed-table tbody tr')).toHaveCount(research.deep_learning.seed_summary.length);
    await expect(deep.locator('.deep-cv-table tbody tr')).toHaveCount(research.cross_validation.summary.length);
    await expect(deep.locator('.deep-error-table tbody tr')).toHaveCount(4);
    await expect(deep.getByRole('img', { name: 'Эпохалар бойынша оқыту және валидация шығыны', exact: true })).toBeVisible();
    if (await deep.locator('details').getAttribute('open') === null) await deep.locator('details summary').click();
    await expect(deep.locator('.deep-history tbody tr')).toHaveCount(research.deep_learning.training_history.length);
    await noOverflow(page); await shot(page, 'research-kk-390');
    await page.getByRole('button', { name: 'РУС', exact: true }).click();
    await expect(page.getByRole('region', { name: 'Эксперимент глубокого обучения', exact: true }).getByRole('heading', { name: 'Ход обучения', exact: true })).toBeVisible();
    await noOverflow(page);
    await page.getByRole('button', { name: 'ҚАЗ', exact: true }).click();
  });
  await run('no unexpected browser console or runtime errors', async () => {
    assert.deepEqual(report.page_errors, []); assert.deepEqual(report.unexpected_console_errors, []);
  });
  report.status = 'PASS';
} catch (error) {
  report.status = 'FAIL'; report.failure = String(error.stack || error); console.error(report.failure); process.exitCode = 1;
} finally {
  if (browser) await browser.close();
  if (server && server.exitCode === null) {
    server.kill('SIGTERM');
    await Promise.race([new Promise(resolve => server.once('exit', resolve)), sleep(6000)]);
    if (server.exitCode === null) server.kill('SIGKILL');
  }
  report.completed_at = new Date().toISOString();
  report.summary = { passed: report.tests.filter(item => item.status === 'PASS').length, failed: report.tests.filter(item => item.status === 'FAIL').length };
  await fs.writeFile(path.join(output, 'report.json'), JSON.stringify(report, null, 2));
  await fs.writeFile(path.join(output, 'server.log'), serverLog);
  console.log(JSON.stringify({ status: report.status, ...report.summary, report: path.join(output, 'report.json') }));
}
