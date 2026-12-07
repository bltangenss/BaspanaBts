import { useCallback, useEffect, useState } from "react";
import { ArrowDownToLine, Bookmark, Calculator, Check, ChevronLeft, ChevronRight, FileText, Columns3, Info, LoaderCircle, RotateCcw, Search, SearchX, ShieldCheck, X } from "lucide-react";
import { api, ApiError, localizedError, type HistoryResponse, type Language, type Meta, type Valuation } from "./api";

type T = (kk: string, ru: string) => string;
const numeric = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const number = (value: unknown, decimals = 0) => numeric(value) ? new Intl.NumberFormat("ru-RU", { maximumFractionDigits: decimals }).format(value) : "—";
const money = (value: unknown) => numeric(value) ? `${number(value)} ₸` : "—";
const COMPARE_KEY = "baspana-compare-v1";
function readIds(): string[] {
  try {
    const raw = localStorage.getItem(COMPARE_KEY);
    if (!raw || raw.length > 500) return [];
    const value = JSON.parse(raw);
    return Array.isArray(value) ? [...new Set(value.filter((item): item is string => typeof item === "string" && /^[a-zA-Z0-9_-]{1,64}$/.test(item)))].slice(0, 3) : [];
  } catch { return []; }
}

export function useComparison() {
  const [ids, setIds] = useState<string[]>(readIds);
  const [items, setItems] = useState<Valuation[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [missing, setMissing] = useState(0);
  const [revision, setRevision] = useState(0);
  const reload = useCallback(() => setRevision((value) => value + 1), []);
  useEffect(() => {
    try { localStorage.setItem(COMPARE_KEY, JSON.stringify(ids)); } catch { /* Selection remains in memory. */ }
    const controller = new AbortController();
    if (!ids.length) { setItems([]); setLoading(false); setError(null); return; }
    setLoading(true); setError(null);
    Promise.allSettled(ids.map((id) => api<Valuation>(`/valuations/${encodeURIComponent(id)}`, { signal: controller.signal }))).then((results) => {
      if (controller.signal.aborted) return;
      const found: Valuation[] = [], absent: string[] = [];
      let failure: unknown = null;
      results.forEach((result, index) => {
        if (result.status === "fulfilled") found.push(result.value);
        else if (result.reason instanceof ApiError && result.reason.status === 404) absent.push(ids[index]);
        else failure = result.reason;
      });
      setItems(found); setError(failure); setLoading(false);
      if (absent.length) { setMissing((value) => value + absent.length); setIds((current) => current.filter((id) => !absent.includes(id))); }
    });
    return () => controller.abort();
  }, [ids, revision]);
  return { ids, items, loading, error, missing, reload, dismissMissing: () => setMissing(0),
    add: (value: Valuation) => setIds((current) => current.includes(value.id) || current.length >= 3 ? current : [...current, value.id]),
    remove: (id: string) => setIds((current) => current.filter((item) => item !== id)),
    clear: () => { setIds([]); setMissing(0); },
  };
}
export type ComparisonState = ReturnType<typeof useComparison>;

export function CompareButton({ item, comparison, t }: { item: Valuation; comparison: ComparisonState; t: T }) {
  const selected = comparison.ids.includes(item.id), full = comparison.ids.length >= 3 && !selected;
  return <button className={`button button-secondary button-small ${selected ? "comparison-selected" : ""}`} disabled={selected || full} onClick={() => comparison.add(item)} aria-label={`${selected ? t("Салыстыруға қосылды", "Добавлено к сравнению") : t("Салыстыруға қосу", "Добавить к сравнению")}: ${item.title}`} title={full ? t("Ең көбі үш бағалау. Салыстырудан біреуін алып тастаңыз.", "Можно сравнить три оценки. Уберите одну из сравнения.") : undefined}>
    {selected ? <Check /> : <Columns3 />}{selected ? t("Қосылды", "Добавлено") : t("Салыстыруға қосу", "Добавить к сравнению")}
  </button>;
}

export function ReportLink({ item, lang, t }: { item: Valuation; lang: Language; t: T }) {
  return <a className="button button-secondary button-small" href={`/api/valuations/${encodeURIComponent(item.id)}/report?lang=${lang}`} target="_blank" rel="noopener noreferrer" aria-label={`${t("Есеп", "Отчёт")}: ${item.title} (${t("жаңа қойынды", "новая вкладка")})`}><FileText />{t("Есеп", "Отчёт")}</a>;
}
function displayFeature(meta: Meta, name: string, value: unknown, lang: Language) {
  if (value === null || value === undefined || value === "") return "—";
  if (name === "year_of_construction") return String(value);
  const field = meta.features.find((item) => item.name === name), option = field?.options?.find((item) => String(item.value) === String(value));
  return option ? (lang === "kk" ? option.label_kk : option.label_ru) : numeric(value) ? number(value, 1) : String(value);
}
function ErrorState({ error, lang, t, retry }: { error: unknown; lang: Language; t: T; retry: () => void }) {
  return <div className="empty-state" role="alert"><SearchX /><h3>{t("Деректер жүктелмеді", "Не удалось загрузить данные")}</h3><p>{localizedError(error, lang)}</p><button className="button button-secondary" onClick={retry}><RotateCcw />{t("Қайталау", "Повторить")}</button></div>;
}

export function ComparisonWorkspace({ meta, lang, t, comparison, open, history }: { meta: Meta; lang: Language; t: T; comparison: ComparisonState; open: (item: Valuation) => void; history: () => void }) {
  const rows: { key: string; label: string; value: (item: Valuation) => string; strong?: boolean }[] = [
    { key: "price", label: t("Модель бағасы", "Оценка модели"), value: (item) => money(item.prediction.price_kzt), strong: true },
    { key: "per-area", label: t("Бір м² бағасы", "Оценка за м²"), value: (item) => numeric(item.features.area_m2) && item.features.area_m2 > 0 ? `${money(item.prediction.price_kzt / item.features.area_m2)} / м²` : "—" },
    { key: "interval", label: t("80% болжам аралығы", "80% прогнозный интервал"), value: (item) => numeric(item.prediction.interval80_low_kzt) && numeric(item.prediction.interval80_high_kzt) ? `${money(item.prediction.interval80_low_kzt)} — ${money(item.prediction.interval80_high_kzt)}` : t("Есептелмеген", "Не рассчитан") },
    ...meta.features.map((field) => ({ key: field.name, label: lang === "kk" ? field.label_kk : field.label_ru, value: (item: Valuation) => `${displayFeature(meta, field.name, item.features[field.name], lang)}${field.unit ? ` ${field.unit}` : ""}` })),
    { key: "version", label: t("Модель нұсқасы", "Версия модели"), value: (item) => item.model_version },
  ];
  return <>
    <div className="page-heading"><div><div className="eyebrow">{t("Сипаттамалар қатар көрсетіледі", "Характеристики рядом")}</div><h1>{t("Бағалауларды салыстыру", "Сравнение оценок")}</h1><p>{t("Үшке дейін сақталған бағалауды қатар қараңыз. Баға айырмасы тиімділікке кепіл емес.", "Сопоставьте до трёх сохранённых оценок. Разница в цене не означает выгоду сделки.")}</p></div><button className="button button-secondary" onClick={history}><Bookmark />{t("Тарихтан таңдау", "Выбрать из истории")}</button></div>
    {comparison.missing > 0 && <div className="notice notice-warning page-alert" role="status"><Info /><div>{t("Кейбір сақталған жазбалар табылмады және салыстырудан алынды.", "Часть сохранённых записей не найдена и убрана из сравнения.")}</div><button className="icon-button" onClick={comparison.dismissMissing} aria-label={t("Хабарды жабу", "Закрыть сообщение")}><X /></button></div>}
    <section className="panel comparison-panel">
      <div className="workspace-toolbar"><span className="text-muted">{comparison.ids.length} / 3 {t("таңдалды", "выбрано")}</span><div className="toolbar-actions"><button className="button button-ghost button-small" onClick={comparison.reload} disabled={comparison.loading || !comparison.ids.length}><RotateCcw />{t("Жаңарту", "Обновить")}</button><button className="button button-ghost button-small" onClick={comparison.clear} disabled={!comparison.ids.length}>{t("Тазалау", "Очистить")}</button></div></div>
      {comparison.loading ? <div className="loading-state" role="status"><LoaderCircle className="spinner" />{t("Жүктелуде…", "Загружаем…")}</div> : comparison.error ? <ErrorState error={comparison.error} lang={lang} t={t} retry={comparison.reload} /> : !comparison.items.length ? <div className="empty-state"><Columns3 /><h3>{t("Салыстыратын бағалауларды таңдаңыз", "Выберите оценки для сравнения")}</h3><p>{t("Сақталған нәтиже немесе тарихтағы «Салыстыруға қосу» батырмасын пайдаланыңыз.", "Нажмите «Добавить к сравнению» у сохранённого результата или в истории.")}</p><button className="button button-primary" onClick={history}>{t("Тарихты ашу", "Открыть историю")}</button></div> : <>
        <div className="table-scroll comparison-scroll" tabIndex={0} role="region" aria-label={t("Бағалауларды салыстыру кестесі", "Таблица сравнения оценок")}><table className="comparison-table"><thead><tr><th scope="col">{t("Көрсеткіш", "Показатель")}</th>{comparison.items.map((item, index) => <th scope="col" key={item.id}><div className="comparison-column-heading"><span className="comparison-number">{String(index + 1).padStart(2, "0")}</span><button className="icon-button" onClick={() => comparison.remove(item.id)} aria-label={`${t("Салыстырудан алу", "Убрать из сравнения")}: ${item.title}`}><X /></button></div><h2>{item.title}</h2><div className="comparison-column-actions"><button className="button button-secondary button-small" onClick={() => open(item)}><Calculator />{t("Формада ашу", "Открыть в форме")}</button><ReportLink item={item} lang={lang} t={t} /></div></th>)}</tr></thead><tbody>{rows.map((row) => <tr key={row.key} className={row.strong ? "comparison-price-row" : ""}><th scope="row">{row.label}</th>{comparison.items.map((item) => <td key={item.id}>{row.value(item)}</td>)}</tr>)}</tbody></table></div>
        <p className="comparison-scroll-hint">{t("Барлық бағалауды көру үшін кестені көлденең жылжытыңыз.", "Прокрутите таблицу по горизонтали, чтобы увидеть все оценки.")}</p>
      </>}
    </section>
    <div className="help-strip"><Info />{t("Бұл — сақталған модель нәтижелері. 80% аралық жеке пәтер бағасына кепіл бермейді. Сипаттамалар айырмасы себептік әсерді дәлелдемейді.", "Здесь показаны сохранённые результаты модели. Интервал 80% не гарантирует цену отдельной квартиры. Различия характеристик не доказывают причинный эффект.")}</div>
  </>;
}

export function HistoryWorkspace({ meta, lang, t, active, revision, comparison, open, estimate }: { meta: Meta; lang: Language; t: T; active: boolean; revision: number; comparison: ComparisonState; open: (item: Valuation) => void; estimate: () => void }) {
  const [query, setQuery] = useState(""), [debounced, setDebounced] = useState("");
  const [sort, setSort] = useState("newest"), [page, setPage] = useState(1), [refresh, setRefresh] = useState(0);
  const [data, setData] = useState<HistoryResponse | null>(null), [loading, setLoading] = useState(true), [error, setError] = useState<unknown>(null);
  useEffect(() => { const timer = window.setTimeout(() => { setDebounced(query.trim()); setPage(1); }, 300); return () => window.clearTimeout(timer); }, [query]);
  useEffect(() => {
    if (!active) return;
    const controller = new AbortController(); setLoading(true); setError(null);
    const params = new URLSearchParams({ page: String(page), page_size: "20", q: debounced, sort });
    api<HistoryResponse>(`/valuations?${params}`, { signal: controller.signal }).then((value) => { if (!controller.signal.aborted) setData(value); }).catch((reason) => { if (!controller.signal.aborted) setError(reason); }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [active, page, debounced, sort, revision, refresh]);
  const reset = () => { setQuery(""); setDebounced(""); setSort("newest"); setPage(1); };
  const date = (value: string) => new Intl.DateTimeFormat(lang === "kk" ? "kk-KZ" : "ru-RU", { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
  return <>
    <div className="page-heading"><div><div className="eyebrow">{t("Шешімдеріңіз бір жерде", "Ваши решения в одном месте")}</div><h1>{t("Бағалау тарихы", "История оценок")}</h1><p>{t("Сақталған бағалауды табыңыз, салыстырыңыз немесе басып шығаруға арналған есепті ашыңыз.", "Найдите сохранённую оценку, сравните варианты или откройте отчёт для печати.")}</p></div><button className="button button-primary" onClick={estimate}><Calculator />{t("Жаңа бағалау", "Новая оценка")}</button></div>
    <section className="panel history-panel">
      <div className="history-toolbar"><div className="field history-search"><label htmlFor="history-search">{t("Атауы бойынша іздеу", "Поиск по названию")}</label><div className="search-box"><Search /><input id="history-search" type="search" maxLength={120} value={query} onChange={(event) => setQuery(event.target.value)} placeholder={t("Бағалау атауы", "Название оценки")} /></div></div><div className="field history-sort"><label htmlFor="history-sort">{t("Сұрыптау", "Сортировка")}</label><select id="history-sort" value={sort} onChange={(event) => { setSort(event.target.value); setPage(1); }}><option value="newest">{t("Алдымен жаңалары", "Сначала новые")}</option><option value="oldest">{t("Алдымен ескілері", "Сначала старые")}</option><option value="price_asc">{t("Бағасы өсу ретімен", "По возрастанию оценки")}</option><option value="price_desc">{t("Бағасы кему ретімен", "По убыванию оценки")}</option></select></div><button className="button button-ghost button-small" onClick={reset} disabled={!query && sort === "newest" && page === 1}>{t("Тазалау", "Сбросить")}</button></div>
      {loading ? <div className="loading-state" role="status"><LoaderCircle className="spinner" />{t("Жүктелуде…", "Загружаем…")}</div> : error ? <ErrorState error={error} lang={lang} t={t} retry={() => setRefresh((value) => value + 1)} /> : !data?.items.length ? <div className="empty-state"><Bookmark /><h3>{debounced ? t("Ештеңе табылмады", "Ничего не найдено") : t("Алғашқы бағалауды сақтаңыз", "Сохраните первую оценку")}</h3><p>{debounced ? t("Басқа атауды енгізіңіз немесе іздеуді тазалаңыз.", "Введите другое название или очистите поиск.") : t("Есептеуден кейін «Сақтау» батырмасын басыңыз. Бағалау осы жерде пайда болады.", "После расчёта нажмите «Сохранить». Оценка появится здесь.")}</p><button className="button button-primary" onClick={debounced ? reset : estimate}>{debounced ? t("Іздеуді тазалау", "Очистить поиск") : t("Пәтерді бағалау", "Оценить квартиру")}</button></div> : <><div className="history-list">{data.items.map((item) => <article className="history-row" key={item.id}><div className="history-item-heading"><h3>{item.title}</h3><p>{date(item.saved_at)} · {displayFeature(meta, "district", item.features.district, lang)} · {number(item.features.area_m2, 1)} м²</p></div><div className="history-price">{money(item.prediction.price_kzt)}</div><div className="history-actions"><button className="button button-ghost button-small" onClick={() => open(item)}>{t("Ашу", "Открыть")}</button><CompareButton item={item} comparison={comparison} t={t} /><ReportLink item={item} lang={lang} t={t} /><a className="icon-button" href={`/api/valuations/${encodeURIComponent(item.id)}/export`} download aria-label={`${t("JSON жүктеу", "Скачать JSON")}: ${item.title}`} title={t("JSON жүктеу", "Скачать JSON")}><ArrowDownToLine /></a></div></article>)}</div><div className="pagination"><span aria-live="polite">{number((data.page - 1) * data.page_size + 1)}–{number(Math.min(data.page * data.page_size, data.total))} / {number(data.total)}</span><div className="pagination-controls"><button onClick={() => setPage((value) => value - 1)} disabled={page <= 1} aria-label={t("Алдыңғы бет", "Предыдущая страница")}><ChevronLeft /></button><span>{page} / {Math.max(1, Math.ceil(data.total / data.page_size))}</span><button onClick={() => setPage((value) => value + 1)} disabled={page * data.page_size >= data.total} aria-label={t("Келесі бет", "Следующая страница")}><ChevronRight /></button></div></div></>}
    </section><div className="help-strip"><ShieldCheck />{t("Сақталған нәтиже өзгермейді. Жаңа сипаттамалармен қайта есептеу жаңа бағалау жасайды.", "Сохранённый результат не меняется. Пересчёт с новыми характеристиками создаёт новую оценку.")}</div>
  </>;
}
