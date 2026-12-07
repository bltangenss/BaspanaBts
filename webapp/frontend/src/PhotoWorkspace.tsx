import { useEffect, useRef, useState, type DragEvent, type FormEvent } from "react";
import { ArrowRight, Camera, Check, ExternalLink, ImagePlus, Info, LoaderCircle, RefreshCw, Upload, X } from "lucide-react";
import { ApiError, api, localizedError, type FeatureDefinition, type Features, type Language } from "./api";
import "./photo.css";

interface PhotoMeta {
  ready: boolean;
  model_id: string;
  model_name: string;
  dataset: { city: string; currency: string; source_url: string; license: string; rows: number; period: string };
  features: FeatureDefinition[];
  metrics: { model: string; label: string; mae_usd: number; rmse_usd: number; r2: number }[];
  examples: { id: string; label_kk: string; label_ru: string; features: Features }[];
  cnn: { name: string; frozen: boolean };
  notes_kk?: string[];
  notes_ru?: string[];
}
interface PhotoResult {
  model_id: string;
  price_usd: number;
  tabular_price_usd: number;
  photo_sha256?: string;
  warnings_kk?: string[];
  warnings_ru?: string[];
}
type T = (kk: string, ru: string) => string;
const MAX_BYTES = 8 * 1024 * 1024;
const supported = new Set(["image/jpeg", "image/png", "image/webp"]);
const format = (value: unknown, digits = 0) => typeof value === "number" && Number.isFinite(value)
  ? new Intl.NumberFormat("ru-RU", { maximumFractionDigits: digits }).format(value) : "—";

export function PhotoWorkspace({ lang }: { lang: Language }) {
  const t: T = (kk, ru) => lang === "kk" ? kk : ru;
  const [meta, setMeta] = useState<PhotoMeta | null>(null);
  const [generation, setGeneration] = useState(0);
  const [loading, setLoading] = useState(true);
  const [metaError, setMetaError] = useState<unknown>(null);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [working, setWorking] = useState(false);
  const [exampleLoading, setExampleLoading] = useState<string | null>(null);
  const [result, setResult] = useState<PhotoResult | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [localError, setLocalError] = useState<"type" | "size" | "photo" | "fields" | "decode" | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const request = useRef<AbortController | null>(null);
  const exampleRequest = useRef<AbortController | null>(null);
  const revision = useRef(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true); setMetaError(null);
    api<PhotoMeta>("/photo/meta", { signal: controller.signal }).then(data => {
      if (controller.signal.aborted) return;
      setMeta(data);
      setDraft(Object.fromEntries(data.features.map(field => [field.name, field.default == null ? "" : String(field.default)])));
    }).catch(reason => { if (!controller.signal.aborted) setMetaError(reason); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [generation]);
  useEffect(() => {
    if (!file) { setPreview(null); return; }
    const url = URL.createObjectURL(file); setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  useEffect(() => () => { request.current?.abort(); exampleRequest.current?.abort(); }, []);

  const invalidate = () => {
    revision.current += 1;
    request.current?.abort(); exampleRequest.current?.abort();
    setWorking(false); setExampleLoading(null); setResult(null); setError(null); setLocalError(null);
  };
  const acceptFile = (next: File | undefined) => {
    invalidate();
    if (!next) return;
    if (!supported.has(next.type)) { setFile(null); setLocalError("type"); return; }
    if (!next.size || next.size > MAX_BYTES) { setFile(null); setLocalError("size"); return; }
    setFile(next);
  };
  const onDrop = (event: DragEvent) => {
    event.preventDefault(); setDragging(false); acceptFile(event.dataTransfer.files[0]);
  };
  const example = async (item: PhotoMeta["examples"][number]) => {
    invalidate();
    const expected = revision.current;
    const controller = new AbortController(); exampleRequest.current = controller;
    setExampleLoading(item.id);
    try {
      const response = await fetch(`/api/photo/examples/${encodeURIComponent(item.id)}/image`, { signal: controller.signal, credentials: "same-origin" });
      if (!response.ok) throw new ApiError(response.status, null);
      const blob = await response.blob();
      if (controller.signal.aborted || revision.current !== expected) return;
      const exampleFile = new File([blob], `example-${item.id}.jpg`, { type: blob.type });
      if (!supported.has(exampleFile.type) || exampleFile.size > MAX_BYTES || !exampleFile.size) throw new ApiError(422, null);
      setFile(exampleFile);
      setDraft(Object.fromEntries(Object.entries(item.features).map(([key, value]) => [key, String(value)])));
    } catch (reason) { if (!controller.signal.aborted && revision.current === expected) setError(reason); }
    finally { if (!controller.signal.aborted && revision.current === expected) setExampleLoading(null); }
  };
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!meta) return;
    setError(null); setLocalError(null);
    if (!file) { setLocalError("photo"); return; }
    const features: Features = {};
    for (const field of meta.features) {
      const raw = draft[field.name] ?? "";
      if (!raw.trim()) { setLocalError("fields"); return; }
      if (field.type === "number") {
        const value = Number(raw);
        if (!Number.isFinite(value) || (field.min != null && value < field.min) || (field.max != null && value > field.max)) { setLocalError("fields"); return; }
        features[field.name] = value;
      } else { features[field.name] = raw; }
    }
    request.current?.abort();
    const controller = new AbortController(); request.current = controller;
    const expected = revision.current;
    setWorking(true); setResult(null);
    try {
      const sessionResponse = await fetch("/api/session", { credentials: "same-origin", signal: controller.signal });
      if (!sessionResponse.ok) throw new ApiError(sessionResponse.status, null);
      const sessionBody = await sessionResponse.json() as { csrf_token: string };
      if (!sessionBody.csrf_token) throw new ApiError(403, null);
      const body = new FormData(); body.set("photo", file); body.set("features", JSON.stringify(features));
      const response = await fetch("/api/photo/predict", { method: "POST", credentials: "same-origin", signal: controller.signal,
        headers: { "X-CSRF-Token": sessionBody.csrf_token, Accept: "application/json" }, body });
      const json = await response.json().catch(() => null);
      if (!response.ok) throw new ApiError(response.status, json?.detail ?? json);
      if (!controller.signal.aborted && expected === revision.current) setResult(json as PhotoResult);
    } catch (reason) { if (!controller.signal.aborted && expected === revision.current) setError(reason); }
    finally { if (!controller.signal.aborted && expected === revision.current) setWorking(false); }
  };
  const localMessage = localError && {
    type: t("JPEG, PNG немесе WebP фотосын таңдаңыз.", "Выберите фотографию JPEG, PNG или WebP."),
    size: t("Файл бос болмауы және 8 МБ-тан аспауы керек.", "Файл должен быть непустым и не превышать 8 МБ."),
    photo: t("Алдымен пәтердің фотосын қосыңыз.", "Сначала добавьте фотографию квартиры."),
    fields: t("Пәтердің барлық сипаттамасын дұрыс толтырыңыз.", "Правильно заполните все характеристики квартиры."),
    decode: t("Бұл сурет файлын оқу мүмкін болмады. Басқа фотоны таңдаңыз.", "Не удалось прочитать файл изображения. Выберите другую фотографию."),
  }[localError];
  const photoError = error instanceof ApiError && error.status === 413
    ? t("Фото көлемі 8 МБ-тан аспауы керек.", "Размер фотографии не должен превышать 8 МБ.")
    : error instanceof ApiError && error.status === 429
      ? t("Фото моделі қазір басқа сұрауды өңдеуде. Сәлден кейін қайталаңыз.", "Фотомодель сейчас обрабатывает другой запрос. Повторите немного позже.")
      : error instanceof ApiError && error.status === 422 && typeof error.detail === "string" && error.detail.includes("PHOTO")
        ? t("Фото мен сипаттамаларды тексеріңіз. Суреттің әр жағы кемінде 64 px, көлемі 16 МП-тан аспауы керек; анимация қабылданбайды.", "Проверьте фото и характеристики. Каждая сторона изображения — от 64 px, размер — до 16 МП; анимация не принимается.")
        : localizedError(error, lang);

  return <div className="photo-workspace">
    <header className="photo-heading">
      <div><span className="eyebrow">CNN + {t("СИПАТТАМАЛАР", "ХАРАКТЕРИСТИКИ")}</span>
        <h1>{t("Фото арқылы бағалау", "Оценка по фотографии")}</h1>
        <p>{t("Нысан фотосы мен пәтер сипаттамаларын бірге пайдаланатын модель.", "Модель, которая использует фотографию объекта вместе с характеристиками квартиры.")}</p>
      </div>
      <span className="photo-market"><span />{t("Бішкек", "Бишкек")} · USD</span>
    </header>
    <div className="photo-boundary"><Info size={18} /><p>{t("Бұл тәжірибе Бішкектің хабарландыруларымен оқытылған. Нәтиже — АҚШ долларындағы ұсыныс бағасы; Астана бағасына немесе теңгеге ауыстырылмайды. Модель суретте дәл осы пәтер көрсетілгенін тексермейді.", "Этот эксперимент обучен на объявлениях Бишкека. Результат — цена предложения в долларах США; он не переносится на Астану и не пересчитывается в тенге. Модель не проверяет, что на фото именно оцениваемая квартира.")}</p></div>
    {loading ? <div className="panel photo-state" role="status"><LoaderCircle className="spinner" />{t("Фото моделін жүктеудеміз…", "Загружаем фотомодель…")}</div>
      : metaError || !meta?.ready ? <div className="panel photo-state"><Camera /><h2>{t("Фото моделі қолжетімсіз", "Фотомодель недоступна")}</h2><p>{metaError ? localizedError(metaError, lang) : t("Оқытылған модель әлі дайын емес.", "Обученная модель пока не готова.")}</p><button className="button button-secondary" onClick={() => setGeneration(value => value + 1)}><RefreshCw />{t("Қайталау", "Повторить")}</button></div>
      : <>
        <div className="photo-grid">
          <form className="panel photo-form" onSubmit={submit}>
            <div className="panel-header"><div><h2>{t("Пәтерді көрсетіңіз", "Покажите квартиру")}</h2><p className="panel-subtitle">{t("Бір фото және негізгі сипаттамалар", "Одна фотография и основные характеристики")}</p></div><Camera /></div>
            <div className="panel-body">
              <input ref={input} className="photo-file-input" type="file" accept="image/jpeg,image/png,image/webp" aria-label={t("Пәтер фотосы", "Фотография квартиры")} onChange={event => { acceptFile(event.target.files?.[0]); event.target.value = ""; }} />
              <div className={`photo-dropzone ${dragging ? "is-dragging" : ""} ${preview ? "has-photo" : ""}`} onDrop={onDrop} onDragOver={event => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}>
                {preview ? <><img className="photo-preview" src={preview} alt={t("Бағалауға таңдалған пәтер фотосы", "Фотография квартиры для оценки")} onError={() => { invalidate(); setFile(null); setLocalError("decode"); }} /><div className="photo-preview-tools"><span><Check size={14} />{t("Фото қосылды", "Фото добавлено")}</span><button type="button" onClick={() => { invalidate(); setFile(null); }} aria-label={t("Фотоны алып тастау", "Удалить фотографию")}><X size={18} /></button></div></>
                  : <div className="photo-drop-content"><span className="photo-upload-icon"><ImagePlus /></span><h3>{t("Нысан фотосын қосыңыз", "Добавьте фото объекта")}</h3><p>{t("Файлды осында сүйреңіз немесе құрылғыдан таңдаңыз", "Перетащите файл сюда или выберите на устройстве")}</p></div>}
                <button className="button button-secondary photo-file-button" type="button" onClick={() => input.current?.click()}><Upload size={16} />{preview ? t("Фотоны ауыстыру", "Заменить фото") : t("Фотосуретті таңдау", "Выбрать фотографию")}</button>
                <small>JPEG, PNG, WebP · {t("8 МБ-қа дейін", "до 8 МБ")}<br />{t("Әр жағы кемінде 64 px · 16 МП-қа дейін · анимациясыз", "Каждая сторона от 64 px · до 16 МП · без анимации")}</small>
              </div>
              <div className="photo-fields">{meta.features.map(field => <label className="field" key={field.name}><span>{lang === "kk" ? field.label_kk : field.label_ru}{field.unit ? `, ${field.unit}` : ""}</span>
                {field.type === "select" ? <select value={draft[field.name] ?? ""} required onChange={event => { invalidate(); setDraft(previous => ({ ...previous, [field.name]: event.target.value })); }}><option value="" disabled>{t("Таңдаңыз", "Выберите")}</option>{field.options?.map(option => <option key={String(option.value)} value={String(option.value)}>{lang === "kk" ? option.label_kk : option.label_ru}</option>)}</select>
                  : <input type="number" inputMode="decimal" required min={field.min ?? undefined} max={field.max ?? undefined} step={field.step ?? "any"} value={draft[field.name] ?? ""} onChange={event => { invalidate(); setDraft(previous => ({ ...previous, [field.name]: event.target.value })); }} />}
              </label>)}</div>
              {(!!localMessage || !!error) && <div className="notice notice-danger" role="alert"><Info /><div>{localMessage || photoError}</div></div>}
              <button className="button button-primary photo-submit" disabled={working || exampleLoading !== null} type="submit">{working ? <LoaderCircle className="spinner" /> : <Camera />}{working ? t("Фото талдануда…", "Анализируем фотографию…") : t("Фото бойынша есептеу", "Рассчитать с фотографией")}<ArrowRight /></button>
              <p className="photo-private">{t("Фото бағалау үшін осы жергілікті серверге жіберіледі.", "Фотография отправляется этому локальному серверу для расчёта.")}</p>
            </div>
          </form>
          <div className="photo-side">
            <section className={`panel photo-result ${result ? "has-result" : ""}`} aria-live="polite" aria-busy={working}>
              <div className="panel-header"><div><h2>{t("Модель болжамы", "Прогноз модели")}</h2><p className="panel-subtitle">{t("Фотосурет + сипаттамалар", "Фотография + характеристики")}</p></div><span className="photo-currency">USD</span></div>
              <div className="panel-body">{result ? <>
                <span className="photo-result-label">{t("Мультимодальды баға", "Мультимодальная оценка")}</span><strong className="photo-price" data-testid="photo-price">{format(result.price_usd)} <span>$</span></strong>
                <div className="photo-baseline"><span>{t("Тек сипаттамалар моделі", "Модель только по характеристикам")}</span><strong data-testid="photo-baseline">{format(result.tabular_price_usd)} $</strong></div>
                <p className="photo-comparison-note">{t("Бұл — екі бөлек үйретілген модельдің салыстыруы. Айырма жөндеу құны немесе фотоның себептік әсері емес.", "Это сравнение двух отдельно обученных моделей. Разница не означает стоимость ремонта или причинный эффект фотографии.")}</p>
                {(lang === "kk" ? result.warnings_kk : result.warnings_ru)?.map((note, i) => <p className="photo-result-warning" key={i}><Info size={15} />{note}</p>)}
                <div className="photo-version"><Check size={14} /><span>{result.model_id}</span></div>
              </> : <div className="photo-result-empty"><span><Camera /></span><h3>{working ? t("CNN суретті өңдеуде", "CNN обрабатывает изображение") : t("Пәтердің көрінісі де есепке алынады", "Внешний вид тоже участвует в расчёте")}</h3><p>{t("Фото қосып, сипаттамаларды толтырыңыз. Мұнда нейрондық желінің нақты нәтижесі пайда болады.", "Добавьте фото и заполните характеристики. Здесь появится реальный результат нейронной сети.")}</p></div>}</div>
            </section>
            {!!meta.examples.length && <section className="panel photo-examples"><div className="panel-header"><div><h2>{t("Дайын мысалмен тексеру", "Проверить на примере")}</h2><p className="panel-subtitle">{t("Датасеттегі фото және оған тиесілі сипаттамалар", "Фотография из датасета и её характеристики")}</p></div></div><div className="panel-body">{meta.examples.slice(0, 2).map(item => <button type="button" className="photo-example" key={item.id} onClick={() => void example(item)} disabled={exampleLoading !== null || working}><img src={`/api/photo/examples/${encodeURIComponent(item.id)}/image`} alt="" loading="lazy" /><span>{lang === "kk" ? item.label_kk : item.label_ru}<small>{t("Форманы толтыру", "Заполнить форму")}</small></span>{exampleLoading === item.id ? <LoaderCircle className="spinner" /> : <ArrowRight />}</button>)}</div></section>}
          </div>
        </div>
        <section className="panel photo-research"><div className="panel-header"><div><span className="eyebrow">{t("ӨЛШЕНГЕН НӘТИЖЕЛЕР", "ИЗМЕРЕННЫЕ РЕЗУЛЬТАТЫ")}</span><h2>{t("Фото модельге не береді?", "Что даёт фотография модели?")}</h2><p className="panel-subtitle">{t("Бірдей тест нысандарындағы нақты қателіктер", "Реальные ошибки на одних и тех же тестовых объектах")}</p></div></div>
          <div className="panel-body"><div className="photo-method"><span><Camera />{meta.cnn.name}</span><ArrowRight /><span>{t("Суреттің белгілері", "Признаки изображения")}</span><span>+</span><span>{t("Пәтер сипаттамалары", "Характеристики квартиры")}</span><ArrowRight /><span>USD</span></div>
            <p className="photo-method-note">{meta.cnn.frozen ? t("Алдын ала үйретілген CNN сурет белгілерін шығарады; оның салмақтары бекітілген. Бағаға арналған біріктіруші желі осы датасетпен үйретілген.", "Предобученная CNN извлекает признаки изображения; её веса заморожены. Объединяющая сеть для цены обучена на этом датасете.") : t("CNN мен бағаны есептейтін қабаттар туралы мәлімет модель хаттамасында берілген.", "Сведения об обучении CNN и ценовых слоёв сохранены в протоколе модели.")}</p>
            <div className="table-scroll"><table className="photo-metrics"><thead><tr><th>{t("Модель", "Модель")}</th><th>MAE, $</th><th>RMSE, $</th><th>R²</th></tr></thead><tbody>{meta.metrics.map(row => <tr key={row.model}><td>{row.label}</td><td>{format(row.mae_usd)}</td><td>{format(row.rmse_usd)}</td><td>{format(row.r2, 3)}</td></tr>)}</tbody></table></div>
            <p className="photo-metric-note">{t("Аз MAE және RMSE — аз қате. R² дәлдік пайызы емес. Фото қосу сапаны міндетті түрде арттырмайды.", "Меньше MAE и RMSE — меньше ошибка. R² не является процентом точности. Добавление фото не гарантирует улучшения качества.")}</p>
            {(lang === "kk" ? meta.notes_kk : meta.notes_ru)?.map((note, i) => <p key={i} className="photo-research-note">{note}</p>)}
            <div className="photo-source"><span>{meta.dataset.city} · {meta.dataset.period} · {format(meta.dataset.rows)} {t("нысан", "объектов")}</span><a href={meta.dataset.source_url} target="_blank" rel="noreferrer">{t("Деректер көзі", "Источник данных")} · {meta.dataset.license}<ExternalLink size={14} /></a></div>
          </div></section>
      </>}
  </div>;
}
