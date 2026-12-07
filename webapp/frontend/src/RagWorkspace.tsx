import { usdMoney } from "./currency";
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { BookOpen, Building2, Check, ChevronDown, FileText, Info, LoaderCircle, MessageSquareText, RefreshCw, Search, Send, Square } from "lucide-react";
import { api, ApiError, localizedError, type Language } from "./api";
import "./rag.css";

type Market = "astana" | "bishkek";
type Mode = "generated" | "insufficient_evidence" | "evidence_only";
interface Source { id: string; title: string; text: string; source_type: string; source_ref: string; score?: number }
interface Generator { ready?: boolean; loaded?: boolean; model: string; elapsed_ms?: number; style?: string }
interface RagMeta {
  ready: boolean;
  generator: Generator;
  corpus: { documents: number };
  markets: { id: Market; label_kk: string; label_ru: string; currency: string }[];
  sample_questions: { kk: string[]; ru: string[] };
}
interface Answer { answer: string; answer_mode: Mode; sources: Source[]; generator: Generator; request_id: string }
interface Analog {
  id: string; city: string; currency: string; price: number;
  features: { area_m2: number; rooms: number; floor: number; total_floors: number };
  image_url?: string; distance?: number; split: string; source_ref: string;
}
interface Analogs { items: Analog[]; market: Market; currency: string; summary?: string | null; answer_mode?: Mode; sources: Source[]; generator?: Generator; generation_error?: string }
type T = (kk: string, ru: string) => string;
const format = (value: unknown, digits = 0) => typeof value === "number" && Number.isFinite(value)
  ? new Intl.NumberFormat("ru-RU", { maximumFractionDigits: digits }).format(value) : "—";
const fields = ["area_m2", "rooms", "floor", "total_floors"] as const;
const initialFields = { area_m2: "65", rooms: "2", floor: "4", total_floors: "9" };

function sourceLabel(source: Source, t: T) {
  return source.source_type === "listing" || source.source_type === "train_listing" || source.source_type === "property"
    ? t("Датасет жазбасы", "Запись датасета") : t("Зерттеу материалы", "Материал исследования");
}

function Evidence({ sources, lang, activeSource, openSource }: { sources: Source[]; lang: Language; activeSource: string | null; openSource: (id: string | null) => void }) {
  const t: T = (kk, ru) => lang === "kk" ? kk : ru;
  if (!sources.length) return null;
  return <section className="rag-evidence" aria-label={t("Жауап дереккөздері", "Источники ответа")}>
    <div className="rag-section-title"><BookOpen size={18} /><h3>{t("Табылған дереккөздер", "Найденные источники")}</h3><span>{sources.length}</span></div>
    <p className="rag-help">{t("Үзіндіні ашып, жауаптың негізін тексеріңіз.", "Откройте фрагмент и проверьте основание ответа.")}</p>
    <div className="rag-source-list">{sources.map((source, index) => <details className="rag-source" key={source.id} open={activeSource === source.id} data-source-id={source.id}>
      <summary onClick={event => { event.preventDefault(); openSource(activeSource === source.id ? null : source.id); }}>
        <span className="rag-source-number">{index + 1}</span><span><strong>{source.title}</strong><small>{sourceLabel(source, t)} · {source.id}</small></span><ChevronDown size={17} />
      </summary>
      <div className="rag-source-content"><p>{source.text}</p><div className="rag-source-reference"><FileText size={14} /><span>{source.source_ref}</span></div></div>
    </details>)}</div>
  </section>;
}

function AnswerText({ text, sources, onSource }: { text: string; sources: Source[]; onSource: (id: string) => void }) {
  const known = new Set(sources.map(source => source.id));
  const pieces: ReactNode[] = [];
  const pattern = /\[([A-Za-z0-9_.:-]+)\]/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    const index = match.index ?? 0;
    pieces.push(text.slice(cursor, index));
    pieces.push(known.has(match[1]) ? <button className="rag-citation" type="button" key={`${index}-${match[1]}`} onClick={() => onSource(match[1])}>[{match[1]}]</button> : match[0]);
    cursor = index + match[0].length;
  }
  pieces.push(text.slice(cursor));
  return <div className="rag-answer-text">{pieces}</div>;
}

export function RagWorkspace({ lang, active = true }: { lang: Language; active?: boolean }) {
  const t: T = (kk, ru) => lang === "kk" ? kk : ru;
  const [meta, setMeta] = useState<RagMeta | null>(null);
  const [metaError, setMetaError] = useState<unknown>(null);
  const [loading, setLoading] = useState(true);
  const [generation, setGeneration] = useState(0);
  const [market, setMarket] = useState<Market>("bishkek");
  const [tab, setTab] = useState<"questions" | "analogs">("questions");
  const [question, setQuestion] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [analogs, setAnalogs] = useState<Analogs | null>(null);
  const [draft, setDraft] = useState(initialFields);
  const [working, setWorking] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<unknown>(null);
  const [localError, setLocalError] = useState<"question" | "features" | null>(null);
  const [activeSource, setActiveSource] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);
  const revision = useRef(0);
  const workspace = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true); setMetaError(null);
    api<RagMeta>("/rag/meta", { signal: controller.signal }).then(value => {
      if (!controller.signal.aborted) setMeta(value);
    }).catch(reason => { if (!controller.signal.aborted) setMetaError(reason); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [generation]);
  useEffect(() => () => { request.current?.abort(); }, []);
  useEffect(() => {
    revision.current += 1; request.current?.abort();
    setWorking(false); setAnswer(null); setAnalogs(null); setError(null); setLocalError(null); setActiveSource(null); setSubmitted("");
  }, [lang, market, tab]);
  useEffect(() => {
    if (!active) { revision.current += 1; request.current?.abort(); setWorking(false); }
  }, [active]);
  useEffect(() => {
    if (!working) { setElapsed(0); return; }
    const started = Date.now();
    const timer = window.setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [working]);

  const invalidate = () => {
    revision.current += 1; request.current?.abort();
    setWorking(false); setAnswer(null); setAnalogs(null); setError(null); setLocalError(null); setActiveSource(null); setSubmitted("");
  };
  const openSource = (id: string | null) => {
    setActiveSource(id);
    if (id) window.requestAnimationFrame(() => {
      const source = Array.from(workspace.current?.querySelectorAll<HTMLDetailsElement>(".rag-source") ?? []).find(item => item.dataset.sourceId === id);
      source?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  };
  const begin = () => {
    invalidate();
    const controller = new AbortController(); request.current = controller;
    setWorking(true);
    return { controller, expected: revision.current };
  };
  const ask = async (event: FormEvent) => {
    event.preventDefault();
    const value = question.trim();
    if (value.length < 3 || value.length > 1000) { setLocalError("question"); return; }
    const { controller, expected } = begin(); setSubmitted(value);
    try {
      const response = await api<Answer>("/rag/ask", { method: "POST", body: { question: value, language: lang, market }, signal: controller.signal });
      if (!controller.signal.aborted && revision.current === expected) setAnswer(response);
    } catch (reason) { if (!controller.signal.aborted && revision.current === expected) setError(reason); }
    finally { if (!controller.signal.aborted && revision.current === expected) setWorking(false); }
  };
  const findAnalogs = async (event: FormEvent) => {
    event.preventDefault();
    const features = Object.fromEntries(fields.map(name => [name, Number(draft[name])])) as Analog["features"];
    if (fields.some(name => !draft[name].trim() || !Number.isFinite(features[name]) || features[name] <= 0)
      || features.area_m2 < 15 || features.area_m2 > 500 || features.rooms > 6 || features.floor > 40 || features.floor > features.total_floors
      || features.total_floors > 50 || fields.slice(1).some(name => !Number.isInteger(features[name]))) { setLocalError("features"); return; }
    const { controller, expected } = begin();
    try {
      const response = await api<Analogs>("/rag/analogs", { method: "POST", body: { market, features, limit: 3, language: lang }, signal: controller.signal });
      if (!controller.signal.aborted && revision.current === expected) setAnalogs(response);
    } catch (reason) { if (!controller.signal.aborted && revision.current === expected) setError(reason); }
    finally { if (!controller.signal.aborted && revision.current === expected) setWorking(false); }
  };
  const currentMarket = meta?.markets.find(item => item.id === market);
  const errorMessage = error instanceof ApiError && error.status === 429
    ? t("Көмекші басқа сұрауды өңдеп жатыр. Сәлден кейін қайталаңыз.", "Помощник обрабатывает другой запрос. Повторите немного позже.")
    : error instanceof ApiError && error.status === 503
      ? t("Жергілікті тілдік модель қолжетімсіз. Күйін жаңартып, қайта көріңіз.", "Локальная языковая модель недоступна. Обновите состояние и повторите попытку.")
      : error instanceof ApiError && error.status === 504
        ? t("Жауапты дайындау уақыты аяқталды. Сұрақты қысқартып, қайта көріңіз.", "Время подготовки ответа истекло. Сократите вопрос и повторите попытку.")
        : localizedError(error, lang);
  const fieldLabels: Record<typeof fields[number], string> = {
    area_m2: t("Ауданы, м²", "Площадь, м²"), rooms: t("Бөлме саны", "Количество комнат"),
    floor: t("Қабат", "Этаж"), total_floors: t("Үйдегі қабат саны", "Этажность дома"),
  };

  return <div className="rag-workspace" ref={workspace}>
    <header className="rag-heading"><div><span className="eyebrow">BASPANA · RAG</span><h1>{t("Baspana көмекші", "Помощник Baspana")}</h1><p>{t("Пәтерлер мен зерттеу туралы сұраңыз. Жауаптың дереккөздерін осы жерден тексеріңіз.", "Задавайте вопросы о квартирах и исследовании. Проверяйте источники прямо в ответе.")}</p></div><span className="rag-local"><BookOpen size={16} />{t("Жергілікті база", "Локальная база")}</span></header>
    {loading && !meta ? <div className="panel rag-state" role="status"><LoaderCircle className="spinner" />{t("Білім базасын жүктеудеміз…", "Загружаем базу знаний…")}</div>
      : metaError || !meta ? <div className="panel rag-state"><BookOpen /><h2>{t("Білім базасы қолжетімсіз", "База знаний недоступна")}</h2><p>{localizedError(metaError, lang)}</p><button className="button button-secondary" onClick={() => setGeneration(value => value + 1)}><RefreshCw />{t("Қайталау", "Повторить")}</button></div>
        : <>
          <div className="rag-toolbar"><div className="rag-tabs" role="tablist" aria-label={t("Көмекші режимі", "Режим помощника")}>
            <button type="button" role="tab" aria-selected={tab === "questions"} onClick={() => setTab("questions")}><MessageSquareText size={17} />{t("Сұрақтар", "Вопросы")}</button>
            <button type="button" role="tab" aria-selected={tab === "analogs"} onClick={() => setTab("analogs")}><Building2 size={17} />{t("Ұқсас пәтерлер", "Аналоги")}</button>
          </div><label className="rag-market"><span>{t("Нарық", "Рынок")}</span><select aria-label={t("Нарық", "Рынок")} value={market} onChange={event => setMarket(event.target.value as Market)}>{meta.markets.map(item => <option key={item.id} value={item.id}>{lang === "kk" ? item.label_kk : item.label_ru} · USD</option>)}</select></label></div>
          <div className="rag-context"><Info size={17} /><p>{t("Жауаптар сақталған зерттеу мен хабарландыруларға сүйенеді. Қазіргі нарық бағалары автоматты түрде жаңартылмайды.", "Ответы опираются на сохранённое исследование и объявления. Текущие рыночные цены автоматически не обновляются.")}</p></div>
          {tab === "questions" ? <div className="rag-question-layout">
            <section className="panel rag-chat"><form className="rag-question-form" onSubmit={ask}>
              <label htmlFor="rag-question">{t("Не білгіңіз келеді?", "Что хотите узнать?")}</label>
              <textarea id="rag-question" value={question} maxLength={1000} rows={4} placeholder={t("Мысалы: CNN фотосуретті қалай қолданады?", "Например: как CNN использует фотографию?")} onChange={event => { invalidate(); setQuestion(event.target.value); }} />
              <div className="rag-compose-footer"><small>{question.length}/1000</small>{working ? <button type="button" className="button button-secondary" onClick={invalidate}><Square size={15} />{t("Күтуді тоқтату", "Отменить ожидание")}</button> : <button className="button button-primary rag-ask" type="submit" disabled={!meta.generator.ready || question.trim().length < 3}><Send size={16} />{t("Сұрау", "Спросить")}</button>}</div>
            </form>
              {!meta.generator.ready && <div className="rag-unavailable" role="status"><Info size={17} /><div><strong>{t("Тілдік модель әзірге қолжетімсіз", "Языковая модель пока недоступна")}</strong><p>{t("Қолжетімді болғанда сұраққа жауап құрастырады. Ұқсас нысандарды іздеу бөлек жұмыс істейді.", "После подготовки она сможет составлять ответы. Поиск похожих объектов работает отдельно.")}</p><button type="button" onClick={() => setGeneration(value => value + 1)}><RefreshCw size={14} />{t("Күйін жаңарту", "Обновить состояние")}</button></div></div>}
              {working && <div className="rag-working" role="status"><LoaderCircle className="spinner" /><div><strong>{t("Дереккөздер бойынша жауап дайындалуда…", "Готовим ответ по найденным источникам…")}</strong><p>{t("Есептеу осы компьютерде орындалады. Алғашқы іске қосу шамамен бір минут алуы мүмкін.", "Вычисления выполняются на этом компьютере. Первый запуск может занять около минуты.")} {elapsed > 0 && `${elapsed} ${t("с", "с")}`}</p></div></div>}
              {(error || localError) && <div className="rag-error" role="alert">{localError ? t("Сұрақ 3–1000 таңбадан тұруы керек.", "Вопрос должен содержать от 3 до 1000 символов.") : errorMessage}</div>}
              {answer && <div className="rag-answer" data-testid="rag-answer"><div className="rag-user-question"><MessageSquareText size={17} /><p>{submitted}</p></div><div className="rag-answer-heading"><span><BookOpen size={18} />{t("Көмекші жауабы", "Ответ помощника")}</span><small>{currentMarket ? `${lang === "kk" ? currentMarket.label_kk : currentMarket.label_ru} · ${currentMarket.currency}` : ""}</small></div>
                {answer.answer_mode === "generated" && answer.generator.style === "extractive" && <p className="rag-extractive-note"><FileText size={15} />{t("Дереккөз үзінділерінен құрастырылған жауап", "Ответ составлен из выдержек источников")}</p>}
                {answer.answer_mode !== "generated" && <p className="rag-answer-status" role="status">{answer.answer_mode === "insufficient_evidence" ? t("Бұл сұраққа негіз болатын дерек жеткіліксіз.", "Для ответа на этот вопрос недостаточно данных.") : t("Табылған дереккөздер көрсетілді; модель жауабы расталмады.", "Показаны найденные источники; ответ модели не подтверждён.")}</p>}
                <AnswerText text={answer.answer} sources={answer.sources} onSource={openSource} />
                {answer.answer_mode === "generated" && <div className="rag-generation-note"><Check size={14} /><span>{answer.generator.model}{typeof answer.generator.elapsed_ms === "number" ? ` · ${format(answer.generator.elapsed_ms / 1000, 1)} ${t("с", "с")}` : ""}</span></div>}
                <Evidence sources={answer.sources} lang={lang} activeSource={activeSource} openSource={openSource} />
              </div>}
            </section>
            <aside className="rag-sidebar"><section className="panel rag-suggestions"><div className="rag-section-title"><MessageSquareText size={19} /><h2>{t("Осыдан бастаңыз", "Начните с вопроса")}</h2></div>{(meta.sample_questions[lang] ?? []).map(item => <button key={item} type="button" onClick={() => { invalidate(); setQuestion(item); }}><span>{item}</span></button>)}</section><section className="rag-how"><h3>{t("Жауап қалай дайындалады?", "Как готовится ответ?")}</h3><p>{t("Көмекші сұраққа қатысты үзінділерді табады. Тілдік модель сол үзінділерден тиісті сөйлемдерді таңдайды. Сөйлемдердің мәтіні өзгертілмейді; дереккөздерін ашып тексере аласыз.", "Помощник находит фрагменты по вашему вопросу. Языковая модель выбирает подходящие предложения из найденных фрагментов. Их текст сохраняется без пересказа; источники можно открыть и проверить.")}</p><div><BookOpen size={15} /><span>{format(meta.corpus.documents)} {t("материал", "материалов")}</span></div><small>{t("Пәтер бағасын бұрынғы бағалау модельдері есептейді.", "Цену квартиры рассчитывают существующие модели оценки.")}</small></section></aside>
          </div> : <section className="panel rag-analogs"><div className="rag-analogs-heading"><h2>{t("Сипаттамалары жақын нысандар", "Объекты с близкими характеристиками")}</h2><p>{t("Іздеу тек оқыту бөлігіндегі жазбалармен орындалады. Көрсетілген сома — хабарландыру бағасы.", "Поиск использует только записи обучающей части. Показанная сумма — цена объявления.")}</p></div><form className="rag-analog-form" onSubmit={findAnalogs}><div className="rag-fields">{fields.map(name => <label key={name}><span>{fieldLabels[name]}</span><input type="number" value={draft[name]} min={name === "area_m2" ? 15 : 1} max={name === "area_m2" ? 500 : name === "rooms" ? 6 : name === "floor" ? 40 : 50} step={name === "area_m2" ? ".1" : "1"} required onChange={event => { invalidate(); setDraft(value => ({ ...value, [name]: event.target.value })); }} /></label>)}</div><button type="submit" className="button button-primary rag-find" disabled={working}>{working ? <LoaderCircle className="spinner" /> : <Search size={17} />}{working ? t("Іздеп жатырмыз…", "Ищем…") : t("Ұқсас пәтерлерді табу", "Найти аналоги")}</button></form>
            {working && <div className="rag-working" role="status"><LoaderCircle className="spinner" /><div><strong>{t("Ұқсас нысандар мен салыстыру дайындалуда…", "Подбираем аналоги и готовим сравнение…")}</strong><p>{t("Алғашқы іске қосу шамамен бір минут алуы мүмкін.", "Первый запуск может занять около минуты.")} {elapsed > 0 && `${elapsed} с`}</p><button type="button" className="button button-secondary" onClick={invalidate}><Square size={15} />{t("Күтуді тоқтату", "Отменить ожидание")}</button></div></div>}
            {(error || localError) && <div className="rag-error" role="alert">{localError ? t("Сипаттамаларды тексеріңіз: қабат үйдегі қабат санынан аспауы керек.", "Проверьте характеристики: этаж не должен превышать этажность дома.") : errorMessage}</div>}
            {analogs && <div className="rag-analog-results" data-testid="rag-analogs">{analogs.items.length ? <><div className="rag-analog-grid">{analogs.items.map(item => <article className="rag-analog-card" key={item.id}>
              {item.image_url?.startsWith("/api/rag/analogs/") ? <img src={item.image_url} alt={t("Датасеттегі пәтер фотосы", "Фотография квартиры из датасета")} loading="lazy" /> : <div className="rag-no-image"><Building2 size={28} /><span>{t("Фото жоқ", "Нет фотографии")}</span></div>}
              <div className="rag-analog-info"><div className="rag-analog-market">{currentMarket ? (lang === "kk" ? currentMarket.label_kk : currentMarket.label_ru) : item.city} · USD</div><strong>{usdMoney(item.price, item.currency)}</strong><p>{format(item.features.area_m2, 1)} м² · {format(item.features.rooms)} {t("бөлме", "комн.")} · {format(item.features.floor)}/{format(item.features.total_floors)} {t("қабат", "эт." )}</p><details><summary>{t("Жазба деректері", "Сведения о записи")}<ChevronDown size={14} /></summary><div><span>ID: {item.id}</span><span>{t("Бөлініс", "Выборка")}: {item.split}</span><span>{item.source_ref}</span></div></details></div>
            </article>)}</div>{!analogs.summary && analogs.answer_mode === "evidence_only" && <p className="rag-answer-status rag-analog-fallback" role="status">{t("Ұқсас нысандар табылды. Тілдік модельден мәтіндік салыстыру алынбады; карточкаларда нақты деректер көрсетілген.", "Аналоги найдены. Текстовое сравнение от языковой модели не получено; карточки содержат реальные записи.")}</p>}{analogs.summary && <div className="rag-analog-summary"><h3>{t("Салыстыру", "Сравнение")}</h3>{analogs.answer_mode === "generated" && analogs.generator?.style === "extractive" && <p className="rag-extractive-note"><FileText size={15} />{t("Дереккөз үзінділерінен құрастырылған жауап", "Ответ составлен из выдержек источников")}</p>}<AnswerText text={analogs.summary} sources={analogs.sources} onSource={openSource} />{analogs.answer_mode === "evidence_only" && <p className="rag-answer-status">{t("Модель жауабы расталмады; жазбаларды тексеріңіз.", "Ответ модели не подтверждён; проверьте записи.")}</p>}</div>}<Evidence sources={analogs.sources ?? []} lang={lang} activeSource={activeSource} openSource={openSource} /></> : <div className="rag-empty"><Search /><p>{t("Осы нарықта салыстыруға жарамды жазбалар табылмады.", "В этом рынке не найдено подходящих записей для сравнения.")}</p></div>}</div>}
          </section>}
        </>}
  </div>;
}
