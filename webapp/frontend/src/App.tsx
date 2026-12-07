import { displayFx, kztToUsd, usdMoney } from "./currency";
import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type FormEvent,
  type ReactNode,
} from "react";
import {
  ArrowDownToLine,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  Bookmark,
  Building2,
  Calculator,
  Camera,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clock3,
  Database,
  ExternalLink,
  FileText,
  Columns3,
  Home,
  Info,
  Layers3,
  LoaderCircle,
  MapPin,
  Menu,
  MessageSquareText,
  RotateCcw,
  Ruler,
  SearchX,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import {
  api,
  ApiError,
  localizedError,
  type DaleSeries,
  type FeatureDefinition,
  type Features,
  type HistoryResponse,
  type Language,
  type Meta,
  type Prediction,
  type Property,
  type PropertyPage,
  type Research,
  type Valuation,
} from "./api";
import { CompareButton, ComparisonWorkspace, HistoryWorkspace, ReportLink, useComparison, type ComparisonState } from "./SavedWorkspace";
import { fieldIssueText, persistDraft, readDraft, validateDraft, type FieldIssue } from "./formState";
import { DeepResearch } from "./DeepResearch";
import { PhotoWorkspace } from "./PhotoWorkspace";
import { RagWorkspace } from "./RagWorkspace";

type T = (kk: string, ru: string) => string;
type Page = "estimate" | "properties" | "history" | "compare" | "research" | "photo" | "assistant";
const pageKeys: Page[] = ["estimate", "photo", "assistant", "properties", "history", "compare", "research"];
const pageIcons = {
  estimate: Calculator,
  properties: Building2,
  history: Clock3,
  compare: Columns3,
  research: BarChart3,
  photo: Camera,
  assistant: MessageSquareText,
};
const pageLabel = (page: Page, t: T) =>
  ({
    estimate: t("Бағалау", "Оценка"),
    properties: t("Нысандар", "Объекты"),
    history: t("Тарих", "История"),
    compare: t("Салыстыру", "Сравнение"),
    research: t("Зерттеу", "Исследование"),
    photo: t("Фото арқылы", "По фотографии"),
    assistant: t("Көмекші", "Помощник"),
  })[page];
const numeric = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);
const number = (value: unknown, decimals = 0) =>
  numeric(value)
    ? new Intl.NumberFormat("ru-RU", {
        maximumFractionDigits: decimals,
      }).format(value)
    : "—";
const money = usdMoney;
const percent = (value: unknown) =>
  numeric(value) ? `${number(value * 100, 1)}%` : "—";
const dateLabel = (value: string, lang: Language) => {
  const date = new Date(value);
  return Number.isFinite(date.getTime())
    ? new Intl.DateTimeFormat(lang === "kk" ? "kk-KZ" : "ru-RU", {
        day: "numeric",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      }).format(date)
    : "—";
};
const initialPage = (): Page => {
  const value = window.location.hash.slice(1);
  return pageKeys.includes(value as Page) ? (value as Page) : "estimate";
};
function featureLabel(feature: FeatureDefinition, lang: Language) {
  return lang === "kk" ? feature.label_kk : feature.label_ru;
}
function displayFeature(
  meta: Meta,
  name: string,
  value: unknown,
  lang: Language,
): string {
  if (value === null || value === undefined || value === "") return "—";
  const definition = meta.features.find((field) => field.name === name);
  const option = definition?.options?.find(
    (item) => String(item.value) === String(value),
  );
  return option
    ? lang === "kk"
      ? option.label_kk
      : option.label_ru
    : typeof value === "number"
      ? number(value, 1)
      : String(value);
}
function propertyTitle(features: Features, t: T) {
  return features.rooms
    ? `${features.rooms} ${t("бөлмелі пәтер", "комнатная квартира")}`
    : t("Пәтер", "Квартира");
}
function defaults(meta: Meta): Record<string, string> {
  return Object.fromEntries(
    meta.features.map((field) => [
      field.name,
      field.default === null || field.default === undefined
        ? ""
        : String(field.default),
    ]),
  );
}

function useApi<TValue>(path: string, enabled = true) {
  const [data, setData] = useState<TValue | null>(null);
  const [loading, setLoading] = useState(enabled);
  const [error, setError] = useState<unknown>(null);
  const [generation, setGeneration] = useState(0);
  const reload = useCallback(() => setGeneration((value) => value + 1), []);
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    api<TValue>(path, { signal: controller.signal })
      .then((value) => {
        if (!controller.signal.aborted) setData(value);
      })
      .catch((reason) => {
        if (!controller.signal.aborted) setError(reason);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [path, enabled, generation]);
  return { data, loading, error, reload };
}

function Notice({
  children,
  kind = "",
  icon = true,
}: {
  children: ReactNode;
  kind?: "warning" | "danger" | "success" | "";
  icon?: boolean;
}) {
  return (
    <div
      className={`notice ${kind ? `notice-${kind}` : ""}`}
      role={kind === "danger" ? "alert" : undefined}
    >
      {icon && <Info />}
      <div>{children}</div>
    </div>
  );
}
function Loading({ t }: { t: T }) {
  return (
    <div className="loading-state" role="status">
      <LoaderCircle className="spinner" />
      {t("Жүктелуде…", "Загружаем…")}
    </div>
  );
}
function LoadError({
  error,
  lang,
  t,
  retry,
}: {
  error: unknown;
  lang: Language;
  t: T;
  retry: () => void;
}) {
  return (
    <div className="empty-state">
      <SearchX />
      <h3>{t("Деректер жүктелмеді", "Не удалось загрузить данные")}</h3>
      <p>{localizedError(error, lang)}</p>
      <button className="button button-secondary" onClick={retry}>
        <RotateCcw />
        {t("Қайталау", "Повторить")}
      </button>
    </div>
  );
}
function Panel({
  title,
  subtitle,
  icon,
  children,
  action,
  className = "",
}: {
  title: string;
  subtitle?: string;
  icon?: ReactNode;
  children: ReactNode;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-header">
        <div>
          <div className="panel-title-row">
            {icon && <span className="panel-title-icon">{icon}</span>}
            <h2>{title}</h2>
          </div>
          {subtitle && <p className="panel-subtitle">{subtitle}</p>}
        </div>
        {action}
      </div>
      <div className="panel-body">{children}</div>
    </section>
  );
}

function DaleChart({ series, t }: { series: DaleSeries; t: T }) {
  const plotId = useId();
  const chartContainer = useRef<HTMLDivElement>(null);
  const [chartWidth, setChartWidth] = useState(625);
  const available =
    !!series.effects &&
    series.effects.length === series.edges.length &&
    series.effects.every(numeric) &&
    series.edges.every(numeric) &&
    series.effects.length > 1;
  useEffect(() => {
    const element = chartContainer.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      setChartWidth(Math.max(280, Math.min(625, entry.contentRect.width)));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [available]);
  if (!available)
    return (
      <>
        <Notice kind="warning">
          {t(
            "Бұл белгі үшін толық DALE қисығын көрсетуге дерек жеткіліксіз. Бос аралықтар болжаммен толтырылмайды.",
            "Недостаточно данных для полной кривой DALE этого признака. Пустые интервалы не заполняются предположениями.",
          )}
        </Notice>
        <div
          className="chart-count-row"
          aria-label={t(
            "Аралықтағы бақылаулар саны",
            "Число наблюдений в интервалах",
          )}
        >
          {series.counts.map((count, index) => (
            <span
              key={index}
              className={`count-cell ${count ? "" : "empty"}`}
              title={`${index + 1}: ${count}`}
            >
              {count}
            </span>
          ))}
        </div>
      </>
    );
  const values = series.effects!;
  const left = 58,
    right = chartWidth - 25,
    top = 28,
    bottom = 166;
  const minX = Math.min(...series.edges),
    maxX = Math.max(...series.edges);
  const minY = Math.min(...values, 0),
    maxY = Math.max(...values, 0),
    pad = (maxY - minY || 1) * 0.14;
  const lowY = minY - pad,
    highY = maxY + pad;
  const x = (value: number) =>
    left + ((value - minX) / (maxX - minX || 1)) * (right - left);
  const y = (value: number) =>
    bottom - ((value - lowY) / (highY - lowY)) * (bottom - top);
  const path = values
    .map(
      (value, index) =>
        `${index ? "L" : "M"}${x(series.edges[index])},${y(value)}`,
    )
    .join(" ");
  const axisMoney = (value: number) => `${number((kztToUsd(value) ?? 0) / 1000, 1)}`;
  return (
    <>
      <div className="chart-wrap" ref={chartContainer}>
        <svg
          viewBox={`0 0 ${chartWidth} 215`}
          role="img"
          aria-label={t(
            "Белгінің модель бағасына жалпы әсері",
            "Глобальный эффект признака на оценку модели",
          )}
        >
          <defs>
            <linearGradient id={plotId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#5c8aeb" stopOpacity=".12" />
              <stop offset="100%" stopColor="#5c8aeb" stopOpacity=".01" />
            </linearGradient>
          </defs>
          {[0, 1, 2, 3].map((index) => {
            const tick = lowY + ((highY - lowY) * index) / 3;
            return (
              <g key={index}>
                <line
                  x1={left}
                  x2={right}
                  y1={y(tick)}
                  y2={y(tick)}
                  stroke="#edf1f7"
                />
                <text
                  x={left - 10}
                  y={y(tick) + 3}
                  textAnchor="end"
                  className="chart-axis"
                >
                  {axisMoney(tick)}
                </text>
              </g>
            );
          })}
          <line
            x1={left}
            x2={right}
            y1={y(0)}
            y2={y(0)}
            stroke="#ccd8ea"
            strokeDasharray="4 4"
          />
          <path
            d={`${path} L${right},${bottom} L${left},${bottom} Z`}
            fill={`url(#${plotId})`}
          />
          <path
            d={path}
            fill="none"
            stroke="#4c7fe7"
            strokeWidth="2.4"
            strokeLinejoin="round"
          />
          {[0, 1, 2, 3, 4].map((index) => {
            const value = minX + ((maxX - minX) * index) / 4;
            return (
              <text
                key={index}
                x={x(value)}
                y={bottom + 20}
                textAnchor="middle"
                className="chart-axis"
              >
                {number(value, 1)}
              </text>
            );
          })}
          <text x={left} y={15} className="chart-axis-label">
            {t("Әсер, мың USD", "Эффект, тыс. USD")}
          </text>
          <text
            x={(left + right) / 2}
            y={bottom + 40}
            textAnchor="middle"
            className="chart-axis-label"
          >
            {t(series.label_kk, series.label_ru)}
            {series.feature === "area_m2" ? " (м²)" : ""}
          </text>
        </svg>
      </div>
      <div
        className="chart-count-row"
        aria-label={t(
          "Аралықтағы бақылаулар саны",
          "Число наблюдений в интервалах",
        )}
      >
        <span className="text-small text-muted">n:</span>
        {series.counts.map((count, index) => (
          <span
            key={index}
            className={`count-cell ${count ? "" : "empty"}`}
            title={`${index + 1}: ${count}`}
          >
            {count}
          </span>
        ))}
      </div>
    </>
  );
}

function DalePanel({
  research,
  loading,
  error,
  retry,
  lang,
  t,
}: {
  research: Research | null;
  loading: boolean;
  error: unknown;
  retry: () => void;
  lang: Language;
  t: T;
}) {
  const selectorId = useId();
  const [feature, setFeature] = useState("area_m2");
  const series =
    research?.dale.find((item) => item.feature === feature) ||
    research?.dale[0];
  return (
    <Panel
      title={t("Бағаға не әсер етеді", "Что влияет на оценку")}
      subtitle={t(
        "DALE · нейрондық желінің белгілерге жалпы жауабы",
        "DALE · глобальная реакция нейросети на признаки",
      )}
      icon={<BarChart3 />}
      className="chart-panel"
    >
      {loading ? (
        <Loading t={t} />
      ) : error ? (
        <LoadError error={error} lang={lang} t={t} retry={retry} />
      ) : !series ? (
        <Notice>
          {t(
            "Түсіндірме деректері әлі қолжетімсіз.",
            "Данные объяснений пока недоступны.",
          )}
        </Notice>
      ) : (
        <>
          <div className="chart-toolbar">
            <label className="visually-hidden" htmlFor={selectorId}>
              {t("Белгіні таңдау", "Выберите признак")}
            </label>
            <select
              id={selectorId}
              value={series.feature}
              onChange={(event) => setFeature(event.target.value)}
            >
              {research!.dale.map((item) => (
                <option key={item.feature} value={item.feature}>
                  {lang === "kk" ? item.label_kk : item.label_ru}
                </option>
              ))}
            </select>
            <div className="chart-legend">
              <span>
                <i className="legend-line" />
                {t("Орташа әсер", "Средний эффект")}
              </span>
              <span>{t("Оқыту деректері", "Данные обучения")}</span>
            </div>
          </div>
          <DaleChart key={series.feature} series={series} t={t} />
          <p className="chart-note">
            <Info />
            {t(
              "Бұл — модельдің жалпы мінез-құлқы. Жеке пәтер құнының бөлшектенуі немесе себептік байланыс емес.",
              "Это общее поведение модели. График не является разложением цены отдельной квартиры или доказательством причинной связи.",
            )}
          </p>
        </>
      )}
    </Panel>
  );
}

function PropertyDrawer({
  property,
  meta,
  lang,
  t,
  close,
  estimate,
}: {
  property: Property;
  meta: Meta;
  lang: Language;
  t: T;
  close: () => void;
  estimate: (features: Features) => void;
}) {
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    panel.current?.focus();
    function key(event: KeyboardEvent) {
      if (event.key === "Escape") close();
      if (event.key !== "Tab") return;
      const elements = Array.from(
        panel.current?.querySelectorAll<HTMLElement>(
          'button:not(:disabled),a[href],input,select,[tabindex="0"]',
        ) || [],
      );
      if (!elements.length) {
        event.preventDefault();
        return;
      }
      const first = elements[0],
        last = elements[elements.length - 1];
      if (
        event.shiftKey &&
        (document.activeElement === first ||
          document.activeElement === panel.current)
      ) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    document.addEventListener("keydown", key);
    return () => {
      document.body.style.overflow = overflow;
      document.removeEventListener("keydown", key);
      previous?.focus();
    };
  }, [close]);
  return (
    <div
      className="drawer-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) close();
      }}
    >
      <div
        ref={panel}
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="property-detail-title"
        tabIndex={-1}
      >
        <div className="drawer-header">
          <div>
            <p className="eyebrow">{t("Нысан туралы", "Об объекте")}</p>
            <h2 id="property-detail-title">
              {propertyTitle(property.features, t)}
            </h2>
            <p>
              {meta.dataset.city} ·{" "}
              {displayFeature(
                meta,
                "district",
                property.features.district,
                lang,
              )}
            </p>
          </div>
          <button
            className="icon-button"
            onClick={close}
            aria-label={t("Жабу", "Закрыть")}
          >
            <X />
          </button>
        </div>
        <div className="drawer-price-label">
          {t("Хабарландырудағы баға", "Цена в объявлении")}
        </div>
        <div className="drawer-price">{money(property.price_kzt)}</div>
        {numeric(property.features.area_m2) &&
          property.features.area_m2 > 0 && (
            <p className="text-muted text-small">
              {money(property.price_kzt / property.features.area_m2)} / м²
            </p>
          )}
        <div className="drawer-section">
          <h3>{t("Пәтер сипаттамалары", "Характеристики квартиры")}</h3>
          <dl className="info-list">
            {meta.features.map((feature) => (
              <div className="detail-line" key={feature.name}>
                <dt>{featureLabel(feature, lang)}</dt>
                <dd>
                  {displayFeature(
                    meta,
                    feature.name,
                    property.features[feature.name],
                    lang,
                  )}
                  {feature.unit ? ` ${feature.unit}` : ""}
                </dd>
              </div>
            ))}
          </dl>
        </div>
        <button
          className="button button-primary"
          onClick={() => estimate(property.features)}
        >
          <Calculator />
          {t("Осы пәтерді бағалау", "Оценить эту квартиру")}
        </button>
        <Notice>
          {t(
            "Бастапқы деректегі жарияланған баға. Нақты мәміле бағасы ретінде қарастырылмайды.",
            "Цена опубликована в исходных данных. Она не считается ценой состоявшейся сделки.",
          )}
        </Notice>
        <a
          className="source-link"
          href={meta.dataset.source_url}
          target="_blank"
          rel="noreferrer"
        >
          {t("Деректер көзі", "Источник данных")}
          <ExternalLink />
        </a>
        <p className="text-small text-muted mt-20">
          ID {String(property.id)} · {meta.dataset.period}
        </p>
      </div>
    </div>
  );
}

function PredictionResult({
  result,
  meta,
  lang,
  t,
  pending,
  saved,
  onSaved,
  onInspect,
  comparison,
}: {
  result: Prediction | null;
  meta: Meta;
  lang: Language;
  t: T;
  pending: boolean;
  saved: Valuation | null;
  onSaved: (result: Valuation) => void;
  onInspect: (property: Property) => void;
  comparison: ComparisonState;
}) {
  const [savingOpen, setSavingOpen] = useState(false),
    [title, setTitle] = useState(""),
    [saving, setSaving] = useState(false),
    [error, setError] = useState<unknown>(null);
  const savingRef = useRef(false);
  const resultRef = useRef(result);
  resultRef.current = result;
  useEffect(() => {
    setSavingOpen(false);
    setTitle(
      result
        ? `${propertyTitle(result.features, t)} · ${displayFeature(meta, "district", result.features.district, lang)}`
        : "",
    );
    setError(null);
  }, [result?.id]);
  async function save(event: FormEvent) {
    event.preventDefault();
    if (!result || !title.trim() || savingRef.current) return;
    const savingId = result.id;
    savingRef.current = true;
    setSaving(true);
    setError(null);
    try {
      const value = await api<Valuation>("/valuations", {
        method: "POST",
        body: { prediction_id: savingId, title: title.trim() },
      });
      onSaved(value);
      if (resultRef.current?.id === savingId) setSavingOpen(false);
    } catch (reason) {
      if (resultRef.current?.id === savingId) setError(reason);
    } finally {
      savingRef.current = false;
      setSaving(false);
    }
  }
  if (pending)
    return (
      <div className="panel result-panel">
        <div className="result-placeholder" aria-live="polite">
          <div className="result-placeholder-icon">
            <LoaderCircle className="spinner" />
          </div>
          <h3>{t("Бағаны есептеп жатырмыз", "Рассчитываем оценку")}</h3>
          <p>
            {t(
              "Нейрондық желі пәтер сипаттамаларын талдайды.",
              "Нейросеть анализирует характеристики квартиры.",
            )}
          </p>
        </div>
      </div>
    );
  if (!result)
    return (
      <div className="panel result-panel">
        <div className="result-top">
          <div className="result-eyebrow">
            <Sparkles />
            {t("Сіздің бағалауыңыз", "Ваша оценка")}
          </div>
        </div>
        <div className="result-placeholder">
          <div className="result-placeholder-icon">
            <Building2 />
          </div>
          <h3>{t("Пәтеріңіз қанша тұрады", "Сколько стоит ваша квартира")}</h3>
          <p>
            {t(
              "Сипаттамаларды толтырыңыз. Есептеу нәтижесі мен баға аралығы осы жерде көрсетіледі.",
              "Укажите характеристики. Здесь появится оценка и интервал стоимости.",
            )}
          </p>
        </div>
        <div className="result-details">
          <Notice>
            {t(
              "Ашық хабарландырулар негізіндегі зерттеу моделі. Бағалау маманының қорытындысын алмастырмайды.",
              "Исследовательская модель на открытых объявлениях. Оценка не заменяет заключение оценщика.",
            )}
          </Notice>
        </div>
      </div>
    );
  const prediction = result.prediction;
  const intervalAvailable =
    numeric(prediction.interval80_low_kzt) &&
    numeric(prediction.interval80_high_kzt);
  return (
    <>
      <div className="panel result-panel" aria-live="polite">
        <div className="result-top">
          <div className="result-eyebrow">
            <Sparkles />
            {t("Модельдің бағалауы", "Оценка модели")}
          </div>
          <div className="result-value">
            {number(kztToUsd(prediction.price_kzt))}
            <span className="result-currency">$</span>
          </div>
          <p className="result-caption">
            {propertyTitle(result.features, t)} ·{" "}
            {displayFeature(meta, "district", result.features.district, lang)}
          </p>
          {numeric(result.features.area_m2) && result.features.area_m2 > 0 && (
            <div className="result-price-area">
              <span>
                {money(prediction.price_kzt / result.features.area_m2)} / м²
              </span>
              <i className="result-divider" />
              <span>{number(result.features.area_m2, 1)} м²</span>
            </div>
          )}
        </div>
        <div className="result-details">
          <dl>
            <div className="detail-line">
              <dt>{t("Баға аралығы", "Интервал стоимости")}</dt>
              <dd>
                {intervalAvailable
                  ? `${money(prediction.interval80_low_kzt)} — ${money(prediction.interval80_high_kzt)}`
                  : t("Есептелмеген", "Не рассчитан")}
              </dd>
            </div>
            <div className="detail-line">
              <dt>{t("Номинал қамту", "Номинальное покрытие")}</dt>
              <dd>{percent(prediction.nominal_coverage)}</dd>
            </div>
            <div className="detail-line">
              <dt>{t("Модельдің тесттегі қамтуы", "Покрытие модели на тесте")}</dt>
              <dd>{percent(prediction.empirical_coverage)}</dd>
            </div>
            <div className="detail-line">
              <dt>{t("Модель нұсқасы", "Версия модели")}</dt>
              <dd>{result.model_version}</dd>
            </div>
          </dl>
          <p className="chart-note">
            <Info />
            {t(
              "Аралық бағаның кепілі емес. Қамту осы модельдің тест нәтижелері бойынша өлшенген.",
              "Интервал не гарантирует цену. Покрытие измерено на тесте этой модели.",
            )}
          </p>
          {!intervalAvailable && <p className="chart-note">{t("Тесттегі жалпы қамту көрсеткіші бұл енгізуге аралық бермейді.", "Общее покрытие на тесте не означает, что для этого ввода рассчитан интервал.")}</p>}
          {(result.warnings || []).map((warning) => (
            <div className="mt-20" key={warning.code}>
              <Notice kind="warning">
                {lang === "kk" ? warning.message_kk : warning.message_ru}
              </Notice>
            </div>
          ))}
          <div className="result-actions">
            <button
              className="button button-primary"
              disabled={!!saved || saving}
              onClick={() => setSavingOpen((value) => !value)}
            >
              {saved ? <Check /> : <Bookmark />}
              {saved ? t("Сақталды", "Сохранено") : t("Сақтау", "Сохранить")}
            </button>
            {saved ? (
              <a
                className="button button-secondary"
                href={`/api/valuations/${encodeURIComponent(saved.id)}/export`}
                download
              >
                <ArrowDownToLine />
                JSON
              </a>
            ) : (
              <button
                className="button button-secondary"
                disabled
                title={t(
                  "Алдымен бағалауды сақтаңыз",
                  "Сначала сохраните оценку",
                )}
              >
                <ArrowDownToLine />
                JSON
              </button>
            )}
          </div>
          {saved && <div className="saved-result-actions"><CompareButton item={saved} comparison={comparison} t={t} /><ReportLink item={saved} lang={lang} t={t} /></div>}
          {savingOpen && (
            <form className="save-form" onSubmit={save}>
              <div className="field">
                <label htmlFor="valuation-title">
                  {t("Бағалау атауы", "Название оценки")}
                </label>
                <input
                  id="valuation-title"
                  autoFocus
                  maxLength={120}
                  required
                  value={title}
                  disabled={saving}
                  onChange={(event) => setTitle(event.target.value)}
                />
              </div>
              <div className="save-form-actions">
                <button
                  className="button button-primary"
                  disabled={saving || !title.trim()}
                >
                  {saving ? <LoaderCircle className="spinner" /> : <Check />}
                  {t("Тарихқа сақтау", "Сохранить в историю")}
                </button>
                <button
                  type="button"
                  className="button button-ghost"
                  disabled={saving}
                  onClick={() => setSavingOpen(false)}
                >
                  {t("Бас тарту", "Отмена")}
                </button>
              </div>
            </form>
          )}
          {!!error && (
            <div className="mt-20">
              <Notice kind="danger">{localizedError(error, lang)}</Notice>
            </div>
          )}
        </div>
      </div>
      {result.comparables?.length > 0 && (
        <div className="below-section">
          <Panel
            title={t("Ұқсас хабарландырулар", "Похожие объявления")}
            subtitle={t(
              "Оқыту мұрағатындағы жақын сипаттамалы нысандар",
              "Объекты с близкими характеристиками из обучающего архива",
            )}
            icon={<Layers3 />}
          >
            {result.comparables.slice(0, 3).map((item) => (
              <button
                key={item.id}
                className="comparable-row"
                onClick={() => onInspect(item)}
              >
                <span>
                  <strong>{propertyTitle(item.features, t)}</strong>
                  <small>
                    {number(item.features.area_m2, 1)} м² ·{" "}
                    {displayFeature(
                      meta,
                      "district",
                      item.features.district,
                      lang,
                    )}
                  </small>
                  {item.distance === 0 && <small>{t("Сипаттамалары дәл сәйкес; тәуелсіз растау емес", "Точное совпадение признаков; не независимое подтверждение")}</small>}
                </span>
                <span className="comparable-price">
                  {money(item.price_kzt)}
                  <ChevronRight />
                </span>
              </button>
            ))}
            <p className="chart-note">
              {t(
                "Көрсетілгені — сатушы сұраған баға.",
                "Указаны цены предложения продавцов.",
              )}
            </p>
          </Panel>
        </div>
      )}
    </>
  );
}

function EstimatePage({
  meta,
  lang,
  t,
  draft,
  setDraft,
  result,
  setResult,
  saved,
  onSaved,
  research,
  onInspect,
  comparison,
  draftStatus,
  resetDraft,
  selectionRevision,
}: {
  meta: Meta;
  lang: Language;
  t: T;
  draft: Record<string, string>;
  setDraft: (value: Record<string, string>) => void;
  result: Prediction | null;
  setResult: (value: Prediction | null) => void;
  saved: Valuation | null;
  onSaved: (value: Valuation) => void;
  research: ReturnType<typeof useApi<Research>>;
  onInspect: (property: Property) => void;
  comparison: ComparisonState;
  draftStatus: "restored" | "outdated" | null;
  resetDraft: () => void;
  selectionRevision: number;
}) {
  const [pending, setPending] = useState(false),
    [error, setError] = useState<unknown>(null);
  const [submitted, setSubmitted] = useState(false);
  const issues: Record<string, FieldIssue> = submitted ? validateDraft(meta, draft) : {};
  const pendingRef = useRef(false);
  const selectedRef = useRef(0);
  const retryCommand = useRef<{ serialized: string; key: string } | null>(null);
  useEffect(() => {
    selectedRef.current++;
    pendingRef.current = false;
    retryCommand.current = null;
    setPending(false);
    setError(null);
    setSubmitted(false);
    return () => { selectedRef.current++; };
  }, [selectionRevision]);
  function update(name: string, value: string) {
    if (pendingRef.current) return;
    setDraft({ ...draft, [name]: value });
    setError(null);
  }
  const dirty =
    !!result &&
    meta.features.some(
      (feature) =>
        String(result.features[feature.name]) !== draft[feature.name],
    );
  const groups = [
    meta.features.filter((field) =>
      ["district", "area_m2", "rooms"].includes(field.name),
    ),
    meta.features.filter(
      (field) => !["district", "area_m2", "rooms"].includes(field.name),
    ),
  ].filter((group) => group.length > 0);
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (pendingRef.current) return;
    setSubmitted(true);
    const invalid = validateDraft(meta, draft);
    const firstInvalid = meta.features.find((field) => invalid[field.name]);
    if (firstInvalid) {
      setError(null);
      const element = document.getElementById(`input-${firstInvalid.name}`);
      element?.focus({ preventScroll: true });
      element?.scrollIntoView({ behavior: "smooth", block: "center" });
      return;
    }
    const features: Features = {};
    for (const field of meta.features) {
      const value = draft[field.name]?.trim() ?? "";
      if (field.type === "number") {
        if (value === "" || !Number.isFinite(Number(value))) {
          setError(new ApiError(422, null));
          return;
        }
        features[field.name] = Number(value);
      } else features[field.name] = value;
    }
    const attempt = ++selectedRef.current;
    const serialized = JSON.stringify(features);
    if (!retryCommand.current || retryCommand.current.serialized !== serialized)
      retryCommand.current = { serialized, key: crypto.randomUUID() };
    setPending(true);
    pendingRef.current = true;
    setError(null);
    try {
      const value = await api<Prediction>("/predict", {
        method: "POST",
        body: { features },
        idempotencyKey: retryCommand.current.key,
      });
      if (attempt === selectedRef.current) {
        setResult(value);
        retryCommand.current = null;
      }
    } catch (reason) {
      if (attempt === selectedRef.current) setError(reason);
    } finally {
      if (attempt === selectedRef.current) { pendingRef.current = false; setPending(false); }
    }
  }
  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">
            {t(
              "Жылжымайтын мүлікке жаңа көзқарас",
              "Новый взгляд на недвижимость",
            )}
          </div>
          <h1>{t("Пәтер құнын бағалау", "Оценка стоимости квартиры")}</h1>
          <p>
            {t(
              "Сипаттамаларды енгізіңіз — бағаны деректерге сүйеніп бағалаңыз.",
              "Укажите характеристики — оцените стоимость с опорой на данные.",
            )}
          </p>
        </div>
        <span className="badge badge-blue">
          <MapPin size={12} />
          {meta.dataset.city}
        </span>
      </div>
      {draftStatus && <div className="page-alert"><Notice>{draftStatus === "restored" ? t("Осы браузерде сақталған сипаттамалар қалпына келтірілді. Қажет болса, бастапқы мәндерге қайтарыңыз.", "Восстановлены характеристики, сохранённые в этом браузере. При необходимости верните исходные значения.") : t("Модель жаңарғандықтан, бұрынғы нобай қолданылмады. Бастапқы мәндер көрсетілген.", "Модель обновилась, поэтому прежний черновик не применён. Показаны исходные значения.")}</Notice></div>}
      <div className="calculator-layout">
        <div>
          <Panel
            title={t("Пәтер сипаттамалары", "Характеристики квартиры")}
            icon={<SlidersHorizontal />}
            action={
              <button
                className="icon-button"
                disabled={pending}
                title={t("Бастапқы мәндер", "Исходные значения")}
                aria-label={t(
                  "Бастапқы мәндерге қайтару",
                  "Вернуть исходные значения",
                )}
                onClick={() => {
                  resetDraft();
                  setError(null);
                  setSubmitted(false);
                }}
              >
                <RotateCcw />
              </button>
            }
          >
            <form onSubmit={submit} noValidate aria-busy={pending}>
              {groups.map((group, index) => (
                <div className="form-section" key={index}>
                  <div className="form-section-title">
                    {index === 0 ? <MapPin /> : <Building2 />}
                    {index === 0
                      ? t("Негізгі мәліметтер", "Основная информация")
                      : t("Үй және жағдайы", "Дом и состояние")}
                  </div>
                  <div className="field-grid">
                    {group.map((field) => (
                      <div
                        className={`field ${field.name === "district" ? "field-wide" : ""}`}
                        key={field.name}
                      >
                        <label htmlFor={`input-${field.name}`}>
                          {featureLabel(field, lang)}
                        </label>
                        <div
                          className={`input-wrap ${field.unit && field.type === "number" ? "has-unit" : ""}`}
                        >
                          {field.type === "select" ? (
                            <>
                              <select
                                id={`input-${field.name}`}
                                aria-invalid={!!issues[field.name]}
                                aria-describedby={issues[field.name] ? `error-${field.name}` : undefined}
                                value={draft[field.name] || ""}
                                required={field.required}
                                disabled={pending}
                                onChange={(event) =>
                                  update(field.name, event.target.value)
                                }
                              >
                                <option value="">
                                  {t("Таңдаңыз", "Выберите")}
                                </option>
                                {draft[field.name] &&
                                  !field.options?.some(
                                    (option) =>
                                      String(option.value) ===
                                      draft[field.name],
                                  ) && (
                                    <option value={draft[field.name]}>
                                      {draft[field.name]} ·{" "}
                                      {t("оқытуда жоқ", "нет в обучении")}
                                    </option>
                                  )}
                                {field.options?.map((option) => (
                                  <option
                                    key={String(option.value)}
                                    value={String(option.value)}
                                  >
                                    {lang === "kk"
                                      ? option.label_kk
                                      : option.label_ru}
                                  </option>
                                ))}
                              </select>
                              <ChevronDown className="select-chevron" />
                            </>
                          ) : (
                            <>
                              <input
                                id={`input-${field.name}`}
                                aria-invalid={!!issues[field.name]}
                                aria-describedby={issues[field.name] ? `error-${field.name}` : undefined}
                                type="number"
                                inputMode="decimal"
                                required={field.required}
                                min={field.min ?? undefined}
                                max={field.max ?? undefined}
                                step={field.step ?? "any"}
                                disabled={pending}
                                value={draft[field.name] || ""}
                                placeholder="—"
                                onChange={(event) =>
                                  update(field.name, event.target.value)
                                }
                              />
                              {field.unit && (
                                <span className="input-unit">{field.unit}</span>
                              )}
                            </>
                          )}
                        </div>
                        {issues[field.name] && <p className="field-error" id={`error-${field.name}`}>{fieldIssueText(issues[field.name], t)}</p>}
                      </div>
                    ))}
                  </div>
                </div>
              ))}
              {!!error && (
                <div className="mt-20">
                  <Notice kind="danger">{localizedError(error, lang)}</Notice>
                </div>
              )}
              <div className="form-footer">
                <button
                  className="button button-primary"
                  disabled={pending || !meta.model.ready}
                >
                  {pending ? (
                    <LoaderCircle className="spinner" />
                  ) : (
                    <Sparkles />
                  )}
                  {pending
                    ? t("Есептелуде…", "Рассчитываем…")
                    : t("Бағалау", "Оценить")}
                </button>
              </div>
              <p className="form-footer-note">
                <ShieldCheck />
                {t(
                  "Сипаттамалар жергілікті модельге беріледі. Тарихқа тек «Сақтау» батырмасынан кейін қосылады.",
                  "Характеристики обрабатывает локальная модель. В историю добавляется только после «Сохранить».",
                )}
              </p>
              {!meta.model.ready && (
                <div className="mt-20">
                  <Notice kind="warning">
                    {t(
                      "Модель әлі дайын емес. Алдымен оқыту сценарийін іске қосыңыз.",
                      "Модель ещё не готова. Сначала выполните сценарий обучения.",
                    )}
                  </Notice>
                </div>
              )}
            </form>
          </Panel>
        </div>
        <div>
          {dirty && !pending && (
            <div className="page-alert">
              <Notice kind="warning">
                {t(
                  "Сипаттамалар өзгерді. Төменде алдыңғы бағалау көрсетілген. Нәтижені жаңарту үшін қайта есептеңіз.",
                  "Характеристики изменились. Ниже показана предыдущая оценка. Рассчитайте заново, чтобы обновить результат.",
                )}
              </Notice>
            </div>
          )}
          <PredictionResult
            result={result}
            meta={meta}
            lang={lang}
            t={t}
            pending={pending}
            saved={saved}
            onSaved={onSaved}
            onInspect={onInspect}
            comparison={comparison}
          />
        </div>
      </div>
      <div className="below-section">
        {result && result.model_version !== meta.model.version ? <Notice kind="warning">{t("Бұл нәтиже басқа модель нұсқасымен сақталған. Қазіргі DALE қисығы оған қолданылмайды. Жаңа нәтижені алу үшін қайта есептеңіз.", "Этот результат сохранён другой версией модели. Текущая кривая DALE к нему не относится. Пересчитайте для получения нового результата.")}</Notice> : <DalePanel
          research={research.data}
          loading={research.loading}
          error={research.error}
          retry={research.reload}
          lang={lang}
          t={t}
        />}
      </div>
      <div className="help-strip">
        <Info />
        {t(
          "Бағалау хабарландырулардағы сұрау бағасына негізделген. Мәміленің нақты бағасы өзгеше болуы мүмкін.",
          "Оценка основана на ценах предложения в объявлениях. Фактическая цена сделки может отличаться.",
        )}
      </div>
    </>
  );
}

function PropertiesPage({
  meta,
  lang,
  t,
  inspect,
}: {
  meta: Meta;
  lang: Language;
  t: T;
  inspect: (property: Property) => void;
}) {
  const [page, setPage] = useState(1),
    [district, setDistrict] = useState(""),
    [rooms, setRooms] = useState(""),
    [sort, setSort] = useState("price_asc"),
    [minArea, setMinArea] = useState(""),
    [maxArea, setMaxArea] = useState("");
  const query = new URLSearchParams({
    page: String(page),
    page_size: "12",
    sort,
  });
  if (district) query.set("district", district);
  if (rooms) query.set("rooms", rooms);
  if (minArea) query.set("min_area", minArea);
  if (maxArea) query.set("max_area", maxArea);
  const resource = useApi<PropertyPage>(`/properties?${query}`);
  const change = (setter: (value: string) => void, value: string) => {
    setter(value);
    setPage(1);
  };
  const districts =
    meta.features.find((feature) => feature.name === "district")?.options || [];
  const count = resource.data?.total ?? 0,
    maxPage = Math.max(1, Math.ceil(count / 12));
  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">
            {t("Деректерден — түсінікке", "От данных — к пониманию")}
          </div>
          <h1>{t("Пәтерлер каталогы", "Каталог квартир")}</h1>
          <p>
            {t(
              "Бастапқы жиындағы шынайы хабарландырулар. Нысанды ашып, модель бағасымен салыстырыңыз.",
              "Реальные объявления из исходного набора. Откройте объект и сравните его с оценкой модели.",
            )}
          </p>
        </div>
        <span className="badge">
          <Database size={12} />
          {number(meta.stats.count)} {t("нысан", "объектов")}
        </span>
      </div>
      <div className="panel">
        <div className="catalog-toolbar">
          <label className="visually-hidden" htmlFor="filter-district">
            {t("Аудан", "Район")}
          </label>
          <select
            id="filter-district"
            className="filter-select"
            value={district}
            onChange={(event) => change(setDistrict, event.target.value)}
          >
            <option value="">{t("Барлық аудан", "Все районы")}</option>
            {districts.map((option) => (
              <option key={String(option.value)} value={String(option.value)}>
                {lang === "kk" ? option.label_kk : option.label_ru}
              </option>
            ))}
          </select>
          <label className="visually-hidden" htmlFor="filter-rooms">
            {t("Бөлме саны", "Число комнат")}
          </label>
          <input
            id="filter-rooms"
            className="filter-select filter-number"
            type="number"
            min="1"
            max={
              meta.features.find((field) => field.name === "rooms")?.max ??
              undefined
            }
            value={rooms}
            onChange={(event) => change(setRooms, event.target.value)}
            placeholder={t("Бөлме саны", "Число комнат")}
          />
          <label className="visually-hidden" htmlFor="filter-sort">
            {t("Сұрыптау", "Сортировка")}
          </label>
          <select
            id="filter-sort"
            className="filter-select"
            value={sort}
            onChange={(event) => change(setSort, event.target.value)}
          >
            <option value="price_asc">
              {t("Арзаннан қымбатқа", "Сначала дешевле")}
            </option>
            <option value="price_desc">
              {t("Қымбаттан арзанға", "Сначала дороже")}
            </option>
            <option value="area_asc">
              {t("Ауданы өсуімен", "Площадь по возрастанию")}
            </option>
            <option value="area_desc">
              {t("Ауданы кемуімен", "Площадь по убыванию")}
            </option>
          </select>
          <div className="area-filter">
            <Ruler size={14} />
            <label className="visually-hidden" htmlFor="min-area">
              {t("Ең аз аудан", "Минимальная площадь")}
            </label>
            <input
              id="min-area"
              type="number"
              min="0"
              value={minArea}
              onChange={(event) => change(setMinArea, event.target.value)}
              placeholder={t("бастап", "от")}
            />
            <span>—</span>
            <label className="visually-hidden" htmlFor="max-area">
              {t("Ең көп аудан", "Максимальная площадь")}
            </label>
            <input
              id="max-area"
              type="number"
              min="0"
              value={maxArea}
              onChange={(event) => change(setMaxArea, event.target.value)}
              placeholder={t("дейін", "до")}
            />
            <span>м²</span>
          </div>
        </div>
        {resource.loading ? (
          <Loading t={t} />
        ) : resource.error ? (
          <LoadError
            error={resource.error}
            lang={lang}
            t={t}
            retry={resource.reload}
          />
        ) : !resource.data?.items.length ? (
          <div className="empty-state">
            <SearchX />
            <h3>{t("Нысан табылмады", "Объекты не найдены")}</h3>
            <p>
              {t(
                "Басқа аудан не кеңірек сипаттамаларды таңдаңыз.",
                "Попробуйте другой район или более широкий диапазон характеристик.",
              )}
            </p>
            <button
              className="button button-secondary"
              onClick={() => {
                setDistrict("");
                setRooms("");
                setMinArea("");
                setMaxArea("");
                setPage(1);
              }}
            >
              {t("Сүзгілерді тазарту", "Сбросить фильтры")}
            </button>
          </div>
        ) : (
          <>
            <div className="table-scroll">
              <table className="catalog-table">
                <thead>
                  <tr>
                    <th>{t("Нысан", "Объект")}</th>
                    <th>{t("Ауданы", "Площадь")}</th>
                    <th>{t("Қабаты", "Этаж")}</th>
                    <th>{t("Сұрау бағасы", "Цена предложения")}</th>
                    <th>
                      <span className="visually-hidden">
                        {t("Әрекет", "Действие")}
                      </span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {resource.data.items.map((item) => (
                    <tr key={item.id}>
                      <td>
                        <div className="property-cell">
                          <span className="property-thumb">
                            <Building2 />
                          </span>
                          <span>
                            <button
                              className="property-name"
                              onClick={() => inspect(item)}
                            >
                              {propertyTitle(item.features, t)}
                            </button>
                            <span className="property-location">
                              <MapPin />
                              {displayFeature(
                                meta,
                                "district",
                                item.features.district,
                                lang,
                              )}
                            </span>
                            <span className="property-mobile-price">
                              {money(item.price_kzt)}
                            </span>
                          </span>
                        </div>
                      </td>
                      <td>{number(item.features.area_m2, 1)} м²</td>
                      <td>
                        {number(item.features.current_floor)} /{" "}
                        {number(item.features.total_floors)}
                      </td>
                      <td>
                        <span className="price-text">
                          {money(item.price_kzt)}
                        </span>
                      </td>
                      <td>
                        <button
                          className="table-action"
                          onClick={() => inspect(item)}
                        >
                          {t("Көру", "Подробнее")}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pagination">
              <span>
                {number((page - 1) * 12 + 1)}–
                {number(Math.min(page * 12, count))} / {number(count)}
              </span>
              <div className="pagination-controls">
                <button
                  aria-label={t("Алдыңғы бет", "Предыдущая страница")}
                  disabled={page <= 1}
                  onClick={() => setPage((value) => value - 1)}
                >
                  <ChevronLeft />
                </button>
                <span>
                  {page} / {maxPage}
                </span>
                <button
                  aria-label={t("Келесі бет", "Следующая страница")}
                  disabled={page >= maxPage}
                  onClick={() => setPage((value) => value + 1)}
                >
                  <ChevronRight />
                </button>
              </div>
            </div>
          </>
        )}
      </div>
      <div className="help-strip">
        <Database />
        {meta.dataset.city} · {meta.dataset.period} · {meta.dataset.license} ·{" "}
        {t(
          "Белсенді нарықтың толық тізімі емес.",
          "Это не полный список активного рынка.",
        )}
      </div>
    </>
  );
}

function ResearchPage({
  meta,
  lang,
  t,
  resource,
}: {
  meta: Meta;
  lang: Language;
  t: T;
  resource: ReturnType<typeof useApi<Research>>;
}) {
  const data = resource.data;
  const currentMetricKey = data?.model.metric_key || "mlp";
  const mlp = data?.metrics.find((item) => item.model === currentMetricKey);
  const modelName = data?.model.name || "MLP";
  const limitations = data
    ? lang === "kk"
      ? data.limitations_kk
      : data.limitations_ru
    : [];
  const architecture = data?.model.architecture ?? meta.model.architecture;
  const notes = data
    ? lang === "kk"
      ? data.data_quality.notes_kk
      : data.data_quality.notes_ru
    : [];
  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">
            {t("Ашық әдістеме", "Открытая методология")}
          </div>
          <h1>{t("Модель және зерттеу", "Модель и исследование")}</h1>
          <p>
            {t(
              "Деректер, өлшенген сапа және модельдің қолданылу шекаралары.",
              "Данные, измеренное качество и границы применимости модели.",
            )}
          </p>
        </div>
        <a
          className="button button-secondary"
          href={meta.dataset.source_url}
          target="_blank"
          rel="noreferrer"
        >
          <ExternalLink />
          {t("Деректер көзі", "Источник данных")}
        </a>
      </div>
      {resource.loading ? (
        <div className="panel">
          <Loading t={t} />
        </div>
      ) : resource.error ? (
        <div className="panel">
          <LoadError
            error={resource.error}
            lang={lang}
            t={t}
            retry={resource.reload}
          />
        </div>
      ) : (
        data && (
          <>
            <div className="metrics-summary">
              <div className="metric-cell">
                <div className="metric-label">{modelName} · MAE</div>
                <div className="metric-value">{money(mlp?.mae_kzt)}</div>
                <div className="metric-description">
                  {t("Орташа абсолюттік қате", "Средняя абсолютная ошибка")}
                </div>
              </div>
              <div className="metric-cell">
                <div className="metric-label">{modelName} · R²</div>
                <div className="metric-value">{number(mlp?.r2, 3)}</div>
                <div className="metric-description">
                  {t("Дәлдік пайызы емес", "Не процент точности")}
                </div>
              </div>
              <div className="metric-cell">
                <div className="metric-label">
                  {t("Аралықты қамту", "Покрытие интервала")}
                </div>
                <div className="metric-value">
                  {percent(data.coverage.empirical)}
                </div>
                <div className="metric-description">
                  {t("Тестте өлшенген", "Измерено на тесте")} ·{" "}
                  {t("номинал", "номинал")} {percent(data.coverage.nominal)}
                </div>
              </div>
            </div>
            <div className="research-layout">
              <Panel
                title={t("Модельдерді салыстыру", "Сравнение моделей")}
                subtitle={t(
                  "Оқытуға қатыспаған бірдей тест жиыны",
                  "Один тестовый набор, не участвовавший в обучении",
                )}
                icon={<BarChart3 />}
              >
                <div
                  className="table-scroll"
                  tabIndex={0}
                  role="region"
                  aria-label={t("Модельдерді салыстыру кестесі", "Таблица сравнения моделей")}
                >
                  <table className="comparison-table">
                    <thead>
                      <tr>
                        <th>{t("Модель", "Модель")}</th>
                        <th>MAE, USD</th>
                        <th>RMSE, USD</th>
                        <th>R²</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.metrics.map((item) => (
                        <tr
                          key={item.model}
                          data-model={item.model}
                          className={
                            item.model === currentMetricKey
                              ? "current-model"
                              : ""
                          }
                        >
                          <td>{item.model}</td>
                          <td>{number(kztToUsd(item.mae_kzt))}</td>
                          <td>{number(kztToUsd(item.rmse_kzt))}</td>
                          <td>{number(item.r2, 3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="table-scroll-hint">
                  {t("Барлық бағанды көру үшін кестені көлденең жылжытыңыз.", "Прокрутите таблицу по горизонтали, чтобы увидеть все столбцы.")}
                </p>
                <p className="research-note">
                  {t(
                    "Аз MAE және RMSE — аз қате. Нейрондық желі әрдайым ең үздік модель болуға міндетті емес.",
                    "Меньше MAE и RMSE — меньше ошибка. Нейросеть не обязана быть лучшей моделью в каждом эксперименте.",
                  )}
                </p>
                {data.deep_learning && <p className="research-note">{t(
                  "Әр нейрондық архитектура үшін валидацияда таңдалған бір модель көрсетілген. Бес seed бойынша орташа нәтижелер төмендегі жеке кестеде берілген.",
                  "Для каждой нейронной архитектуры здесь показан один checkpoint, выбранный по валидации. Средние результаты пяти seed приведены отдельно ниже.",
                )}</p>}
              </Panel>
              <Panel
                title={t("Нейрондық желі", "Нейронная сеть")}
                icon={<Layers3 />}
              >
                <dl className="info-list">
                  <div className="detail-line">
                    <dt>{t("Архитектура", "Архитектура")}</dt>
                    <dd>
                      {Array.isArray(architecture)
                        ? architecture.join(" → ")
                        : architecture}
                    </dd>
                  </div>
                  <div className="detail-line">
                    <dt>{t("Параметрлер", "Параметры")}</dt>
                    <dd>{number(data.model.parameters)}</dd>
                  </div>
                  <div className="detail-line">
                    <dt>{t("Ең жақсы эпоха", "Лучшая эпоха")}</dt>
                    <dd>
                      {number(data.model.best_epoch)} /{" "}
                      {number(data.model.epochs)}
                    </dd>
                  </div>
                  <div className="detail-line">
                    <dt>{t("Нұсқа", "Версия")}</dt>
                    <dd>{meta.model.version}</dd>
                  </div>
                </dl>
              </Panel>
            </div>
            {data.deep_learning && <DeepResearch data={data.deep_learning} cv={data.cross_validation} errors={data.error_analysis} bestEpoch={data.model.best_epoch} lang={lang} />}
            <div className="below-section">
              <DalePanel
                research={data}
                loading={false}
                error={null}
                retry={resource.reload}
                lang={lang}
                t={t}
              />
            </div>
            <div className="research-layout below-section">
              <Panel
                title={t("Деректер құрамы", "Состав данных")}
                icon={<Database />}
              >
                <dl className="info-list">
                  <div className="detail-line">
                    <dt>{t("Бастапқы жолдар", "Исходные строки")}</dt>
                    <dd>{number(data.data_quality.input_rows)}</dd>
                  </div>
                  <div className="detail-line">
                    <dt>{t("Қабылданған", "Принято")}</dt>
                    <dd>{number(data.data_quality.accepted_rows)}</dd>
                  </div>
                  <div className="detail-line">
                    <dt>{t("Алып тасталған", "Исключено")}</dt>
                    <dd>{number(data.data_quality.excluded_rows)}</dd>
                  </div>
                  <div className="detail-line">
                    <dt>{t("Оқыту / валидация", "Обучение / валидация")}</dt>
                    <dd>
                      {number(data.split.train)} /{" "}
                      {number(data.split.validation)}
                    </dd>
                  </div>
                  <div className="detail-line">
                    <dt>{t("Калибрлеу / тест", "Калибровка / тест")}</dt>
                    <dd>
                      {number(data.split.calibration)} /{" "}
                      {number(data.split.test)}
                    </dd>
                  </div>
                </dl>
                <p className="research-note">
                  {lang === "kk"
                    ? meta.dataset.description_kk
                    : meta.dataset.description_ru}
                </p>
                {(Array.isArray(notes) ? notes : [notes])
                  .filter(Boolean)
                  .map((note, index) => (
                    <p className="research-note" key={index}>
                      {note}
                    </p>
                  ))}
                <a
                  className="source-link"
                  href={meta.dataset.source_url}
                  target="_blank"
                  rel="noreferrer"
                >
                  {meta.dataset.license} · {meta.dataset.period}
                  <ExternalLink />
                </a>
              </Panel>
              <Panel
                title={t("Бағалау қалай жасалады", "Как устроена оценка")}
                icon={<FileText />}
              >
                <div className="methodology-steps">
                  {[
                    [
                      t("Деректерді дайындау", "Подготовка данных"),
                      t(
                        "Сипаттамалар тексеріліп, оқытуға арналған шкалаға келтіріледі.",
                        "Характеристики проверяются и приводятся к шкале обучения.",
                      ),
                    ],
                    [
                      t("Нейрондық желі", "Нейронная сеть"),
                      t(
                        "Модель баға туралы нүктелік болжам жасайды.",
                        "Модель формирует точечную оценку стоимости.",
                      ),
                    ],
                    [
                      t("Аралық пен түсіндірме", "Интервал и объяснение"),
                      t(
                        "Калибрлеу аралығы және DALE жалпы әсерлері бөлек көрсетіледі.",
                        "Калибровочный интервал и глобальные эффекты DALE показываются отдельно.",
                      ),
                    ],
                  ].map(([title, description], index) => (
                    <div className="methodology-step" key={title}>
                      <span className="step-number">0{index + 1}</span>
                      <div>
                        <h3>{title}</h3>
                        <p>{description}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </Panel>
            </div>
            {limitations.length > 0 && (
              <div className="below-section">
                <Panel
                  title={t("Қолданылу шекаралары", "Границы применимости")}
                  icon={<Info />}
                >
                  <ul className="limitations-list">
                    {limitations.map((limitation, index) => (
                      <li key={index}>{limitation}</li>
                    ))}
                  </ul>
                </Panel>
              </div>
            )}
          </>
        )
      )}
    </>
  );
}

export default function App() {
  const comparison = useComparison();
  const [historyRevision, setHistoryRevision] = useState(0);
  const [selectionRevision, setSelectionRevision] = useState(0);
  const [draftStatus, setDraftStatus] = useState<"restored" | "outdated" | null>(null);
  const [visited, setVisited] = useState<Page[]>(() => ["estimate", initialPage()]);
  const [lang, setLang] = useState<Language>(() => {
    try {
      return localStorage.getItem("baspana-language") === "ru" ? "ru" : "kk";
    } catch {
      return "kk";
    }
  });
  const t: T = (kk, ru) => (lang === "kk" ? kk : ru);
  const [page, setPage] = useState<Page>(initialPage),
    [menuOpen, setMenuOpen] = useState(false);
  const [draft, setDraft] = useState<Record<string, string>>({}),
    [result, setResultState] = useState<Prediction | null>(null),
    [saved, setSaved] = useState<Valuation | null>(null),
    [property, setProperty] = useState<Property | null>(null),
    [toast, setToast] = useState("");
  const metaResource = useApi<Meta>("/meta");
  const research = useApi<Research>(
    "/research",
    !!metaResource.data?.model.ready,
  );
  const meta = metaResource.data;
  const latestResult = useRef<Prediction | null>(result);
  latestResult.current = result;
  const draftModel = useRef<string | null>(null);
  const closeDrawer = useCallback(() => setProperty(null), []);
  useEffect(() => {
    if (!meta || draftModel.current === meta.model.version) return;
    const stored = readDraft(meta);
    setDraft(stored.draft || defaults(meta));
    setDraftStatus(stored.status);
    draftModel.current = meta.model.version;
  }, [meta]);
  useEffect(() => { if (meta) persistDraft(meta, draft); }, [meta, draft]);
  useEffect(() => {
    document.documentElement.lang = lang;
    document.title = `Baspana — ${lang === "kk" ? "тұрғын үйді бағалау" : "оценка недвижимости"}`;
    try {
      localStorage.setItem("baspana-language", lang);
    } catch {
      /* preference remains in memory */
    }
  }, [lang]);
  useEffect(() => {
    const listener = () => {
      const next = initialPage();
      setPage(next);
      setVisited((current) => current.includes(next) ? current : [...current, next]);
      setMenuOpen(false);
    };
    window.addEventListener("hashchange", listener);
    return () => window.removeEventListener("hashchange", listener);
  }, []);
  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(""), 3600);
    return () => window.clearTimeout(timer);
  }, [toast]);
  useEffect(() => {
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
  const navigate = (next: Page) => {
    setPage(next);
    setVisited((current) => current.includes(next) ? current : [...current, next]);
    setMenuOpen(false);
    window.location.hash = next;
    window.scrollTo({ top: 0, behavior: "auto" });
  };
  const setResult = (value: Prediction | null) => {
    latestResult.current = value;
    setResultState(value);
    setSaved(null);
  };
  const estimateProperty = (features: Features) => {
    setSelectionRevision((current) => current + 1);
    setDraftStatus(null);
    setDraft(
      Object.fromEntries(
        Object.entries(features).map(([key, value]) => [key, String(value)]),
      ),
    );
    setResult(null);
    setProperty(null);
    navigate("estimate");
  };
  const onSaved = (value: Valuation) => {
    if (latestResult.current?.id === value.id) setSaved(value);
    setHistoryRevision((current) => current + 1);
    setToast(t("Бағалау тарихқа сақталды", "Оценка сохранена в историю"));
  };
  const openValuation = (value: Valuation) => {
    setSelectionRevision((current) => current + 1);
    latestResult.current = value;
    setResultState(value);
    setSaved(value);
    setDraft(Object.fromEntries(Object.entries(value.features).map(([key, item]) => [key, String(item)])));
    setDraftStatus(null);
    navigate("estimate");
  };
  const resetDraft = () => { if (meta) setDraft(defaults(meta)); setDraftStatus(null); setSelectionRevision((current) => current + 1); };
  return (
    <div className="app-shell">
      <div
        className={`mobile-backdrop ${menuOpen ? "is-open" : ""}`}
        onClick={() => setMenuOpen(false)}
      />
      <aside
        className={`sidebar ${menuOpen ? "is-open" : ""}`}
        aria-label={t("Негізгі навигация", "Основная навигация")}
      >
        <a
          className="brand"
          href="#estimate"
          onClick={() => navigate("estimate")}
        >
          <span className="brand-mark">
            <Home />
          </span>
          Baspana
        </a>
        <div className="brand-subtitle">
          {t("Дерекке негізделген бағалау", "Оценка на основе данных")}
        </div>
        <div className="nav-caption">
          {t("Жұмыс кеңістігі", "Рабочее пространство")}
        </div>
        <nav className="nav-list">
          {pageKeys.map((key) => {
            const Icon = pageIcons[key];
            return (
              <button
                key={key}
                className={`nav-item ${page === key ? "active" : ""}`}
                aria-current={page === key ? "page" : undefined}
                onClick={() => navigate(key)}
              >
                <Icon />
                {pageLabel(key, t)}
                {key === "compare" && comparison.ids.length > 0 && <span className="nav-count">{comparison.ids.length}</span>}
              </button>
            );
          })}
        </nav>
        <div className="sidebar-bottom">
          <div className="local-label">
            <span
              className={`status-dot ${!meta?.model.ready ? "status-inactive" : ""}`}
            />
            {t("Жергілікті нұсқа", "Локальная версия")}
          </div>
          <p className="sidebar-footnote">
            {t("Терең оқыту және DALE", "Глубокое обучение и DALE")}
            <br />
            {t(
              "Бағаны түсініп бағалаңыз",
              "Понимайте, из чего складывается оценка",
            )}
          </p>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <button
            className="mobile-menu"
            aria-label={t("Мәзірді ашу", "Открыть меню")}
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((value) => !value)}
          >
            <Menu />
          </button>
          <div className="breadcrumb">
            <Home />
            <span>Baspana</span>
            <ChevronRight />
            <strong>{pageLabel(page, t)}</strong>
          </div>
          <div className="topbar-actions">
            {meta && page !== "photo" && page !== "assistant" && (
              <span className="dataset-chip">
                <Database />
                {meta.dataset.city} · {meta.dataset.period} ·{" "}
                {number(meta.dataset.count)} {t("нысан", "объектов")}
              </span>
            )}
            <div className="language-switch" aria-label={t("Тіл", "Язык")}>
              <button
                lang="kk"
                aria-pressed={lang === "kk"}
                className={lang === "kk" ? "selected" : ""}
                onClick={() => setLang("kk")}
              >
                ҚАЗ
              </button>
              <button
                lang="ru"
                aria-pressed={lang === "ru"}
                className={lang === "ru" ? "selected" : ""}
                onClick={() => setLang("ru")}
              >
                РУС
              </button>
            </div>
          </div>
        </header>
        <main className="main-content" id="main-content">
          <p className="currency-notice" data-testid="currency-notice">{t("Бағалар USD түрінде. Астана: KZT ÷", "Цены в USD. Астана: KZT ÷")} {displayFx.kzt_per_usd}. <a href={displayFx.source} target="_blank" rel="noreferrer">{t("Ұлттық банк", "Нацбанк")}</a> · {displayFx.date}. {t("Бекітілген бағам. Дереккөздер мен JSON бастапқы валютасында.", "Фиксированный курс. Источники и JSON сохраняют исходную валюту.")}</p>
          {metaResource.loading && !meta ? (
            <div className="panel">
              <Loading t={t} />
            </div>
          ) : metaResource.error && !meta ? (
            <div className="app-error">
              <Database />
              <h1>
                {t(
                  "Деректерге қосыла алмадық",
                  "Не удалось подключиться к данным",
                )}
              </h1>
              <p>{localizedError(metaResource.error, lang)}</p>
              <button
                className="button button-primary"
                onClick={metaResource.reload}
              >
                <RotateCcw />
                {t("Қайта қосылу", "Подключиться снова")}
              </button>
            </div>
          ) : (
            meta && (
              <>
                <div hidden={page !== "estimate"}>
                  <EstimatePage
                    meta={meta}
                    lang={lang}
                    t={t}
                    draft={draft}
                    setDraft={setDraft}
                    result={result}
                    setResult={setResult}
                    saved={saved}
                    onSaved={onSaved}
                    research={research}
                    onInspect={setProperty}
                    comparison={comparison}
                    draftStatus={draftStatus}
                    resetDraft={resetDraft}
                    selectionRevision={selectionRevision}
                  />
                </div>
                {visited.includes("properties") && <div hidden={page !== "properties"}>
                  <PropertiesPage
                    meta={meta}
                    lang={lang}
                    t={t}
                    inspect={setProperty}
                  />
                </div>}
                {visited.includes("history") && <div hidden={page !== "history"}>
                  <HistoryWorkspace
                    meta={meta}
                    lang={lang}
                    t={t}
                    active={page === "history"}
                    revision={historyRevision}
                    comparison={comparison}
                    estimate={() => navigate("estimate")}
                    open={openValuation}
                  />
                </div>}
                {visited.includes("compare") && <div hidden={page !== "compare"}><ComparisonWorkspace meta={meta} lang={lang} t={t} comparison={comparison} open={openValuation} history={() => navigate("history")} /></div>}
                {visited.includes("research") && <div hidden={page !== "research"}>
                  <ResearchPage
                    meta={meta}
                    lang={lang}
                    t={t}
                    resource={research}
                  />
                </div>}
                {visited.includes("photo") && <div hidden={page !== "photo"}><PhotoWorkspace lang={lang} /></div>}
                {visited.includes("assistant") && <div hidden={page !== "assistant"}><RagWorkspace lang={lang} active={page === "assistant"} /></div>}
                <footer className="page-footer">
                  <span>
                    Baspana ·{" "}
                    {t(
                      "Тұрғын үй құнын зерттеу",
                      "Исследование стоимости жилья",
                    )}
                  </span>
                  {page !== "photo" && page !== "assistant" && <a
                    href={meta.dataset.source_url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {t("Деректер көзі", "Источник данных")} ·{" "}
                    {meta.dataset.license}
                    <ExternalLink />
                  </a>}
                </footer>
              </>
            )
          )}
        </main>
      </div>
      {property && meta && (
        <PropertyDrawer
          property={property}
          meta={meta}
          lang={lang}
          t={t}
          close={closeDrawer}
          estimate={estimateProperty}
        />
      )}
      {toast && (
        <div className="toast" role="status">
          <CheckCircle2 />
          {toast}
        </div>
      )}
    </div>
  );
}
