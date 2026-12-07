export type Language = "kk" | "ru";
export type FeatureValue = string | number;
export type Features = Record<string, FeatureValue>;
export interface FeatureDefinition {
  name: string;
  label_kk: string;
  label_ru: string;
  type: "number" | "select";
  required: boolean;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  unit?: string | null;
  options?: { value: string | number; label_kk: string; label_ru: string }[];
  default?: string | number | null;
  group?: string;
}
export interface Meta {
  app_name: string;
  dataset: {
    title: string;
    country: string;
    city: string;
    currency: string;
    count: number;
    period: string;
    source_url: string;
    license: string;
    target_label_kk: string;
    target_label_ru: string;
    description_kk: string;
    description_ru: string;
  };
  features: FeatureDefinition[];
  stats: {
    count: number;
    median_price_kzt: number;
    median_area_m2: number;
    district_count: number;
  };
  model: { version: string; architecture: string | number[]; ready: boolean };
}
export interface Property {
  id: string | number;
  features: Features;
  price_kzt: number;
  distance?: number;
}
export interface PropertyPage {
  items: Property[];
  total: number;
  page: number;
  page_size: number;
}
export interface Prediction {
  id: string;
  created_at: string;
  features: Features;
  prediction: {
    price_kzt: number;
    interval80_low_kzt?: number | null;
    interval80_high_kzt?: number | null;
    nominal_coverage: number | null;
    empirical_coverage?: number | null;
  };
  warnings: { code: string; message_kk: string; message_ru: string }[];
  comparables: Property[];
  model_version: string;
}
export interface Valuation extends Prediction {
  title: string;
  saved_at: string;
}
export interface HistoryResponse {
  items: Valuation[];
  total: number;
  page: number;
  page_size: number;
}
export interface DaleSeries {
  feature: string;
  label_kk: string;
  label_ru: string;
  edges: number[];
  effects: number[] | null;
  counts: number[];
  status: string;
}
export interface Research {
  metrics: {
    model: string;
    mae_kzt: number;
    rmse_kzt: number;
    r2: number;
    mape?: number | null;
  }[];
  split: {
    train: number;
    validation: number;
    calibration: number;
    test: number;
    method: string;
  };
  model: {
    version?: string;
    name?: string;
    metric_key?: string;
    architecture: string | number[];
    epochs: number;
    best_epoch: number;
    parameters: number;
  };
  coverage: { nominal: number; empirical: number };
  dale: DaleSeries[];
  data_quality: {
    input_rows: number;
    accepted_rows: number;
    excluded_rows: number;
    notes_kk: string[] | string;
    notes_ru: string[] | string;
  };
  limitations_kk: string[];
  limitations_ru: string[];
  deep_learning?: DeepLearningResearch | null;
  cross_validation?: CrossValidationResearch | null;
  error_analysis?: ErrorAnalysis | null;
}

export interface ErrorAnalysis {
  train_price_cuts_kzt: number[];
  used_for_selection: false;
  groups: Record<string, { group: string; n: number; mae_kzt: number; rmse_kzt: number; r2: number | null; coverage: number; small_sample: boolean }[]>;
}

export interface CrossValidationResearch {
  protocol_hash: string;
  pool_rows: number;
  outer_folds: number;
  neural_seeds: number[];
  used_for_deployment_selection: false;
  summary: { family: string; label: string; folds: number; runs: number;
    mae_mean_kzt: number; mae_sd_kzt: number; rmse_mean_kzt: number; rmse_sd_kzt: number;
    r2_mean: number; r2_sd: number }[];
}

export interface DeepLearningResearch {
  selected_family: string;
  selected_seed: number;
  architecture: { blocks: number; d_token: number; heads: number; dropout: number; pooling: string };
  protocol: { seeds: number[]; selection: string; data_split_reused: boolean };
  training_history: { epoch: number; train_mse_standardized_log: number; validation_mse_standardized_log: number; gradient_norm?: number }[];
  seed_summary: { family: string; label: string; runs: number; parameter_count: number;
    mae_mean_kzt: number; mae_sd_kzt: number; rmse_mean_kzt: number; rmse_sd_kzt: number; r2_mean: number; r2_sd: number }[];
  diagnostics: { gradient_max_scaled_error: number; dale_max_abs_center_kzt: number };
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: unknown,
  ) {
    super(`HTTP ${status}`);
  }
}

let csrfToken: string | null = null;
let sessionRequest: Promise<string> | null = null;
export async function session(): Promise<string> {
  if (csrfToken) return csrfToken;
  if (!sessionRequest) {
    sessionRequest = fetch("/api/session", { credentials: "same-origin" })
      .then(async (response) => {
        if (!response.ok) throw new ApiError(response.status, null);
        const body = (await response.json()) as { csrf_token: string };
        if (!body.csrf_token) throw new Error("Session is unavailable");
        csrfToken = body.csrf_token;
        return csrfToken;
      })
      .finally(() => {
        sessionRequest = null;
      });
  }
  return sessionRequest;
}

export async function api<T>(
  path: string,
  options: {
    method?: "GET" | "POST";
    body?: unknown;
    signal?: AbortSignal;
    idempotencyKey?: string;
  } = {},
): Promise<T> {
  const method = options.method || "GET";
  const headers: Record<string, string> = { Accept: "application/json" };
  if (method === "POST") {
    headers["Content-Type"] = "application/json";
    headers["X-CSRF-Token"] = await session();
  }
  if (options.idempotencyKey)
    headers["Idempotency-Key"] = options.idempotencyKey;
  const response = await fetch(`/api${path}`, {
    method,
    headers,
    credentials: "same-origin",
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    signal: options.signal,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    if (response.status === 403) csrfToken = null;
    throw new ApiError(response.status, body?.detail ?? body);
  }
  return response.json() as Promise<T>;
}

export function localizedError(error: unknown, language: Language): string {
  if (error instanceof ApiError) {
    if (
      typeof error.detail === "string" &&
      error.detail.startsWith("Unsupported category for")
    )
      return language === "kk"
        ? "Таңдалған санат оқыту деректерінде жоқ. Басқа санатты таңдаңыз; бастапқы мән үнсіз ауыстырылмайды."
        : "Выбранная категория отсутствует в обучающих данных. Выберите другую категорию; исходное значение не заменяется автоматически.";
    const detail = error.detail as {
      message_kk?: string;
      message_ru?: string;
    } | null;
    if (detail && typeof detail === "object" && !Array.isArray(detail)) {
      const message = language === "kk" ? detail.message_kk : detail.message_ru;
      if (message) return message;
    }
    if (error.status === 422 || error.status === 400)
      return language === "kk"
        ? "Енгізілген мәндерді тексеріңіз. Барлық сипаттама деректер талабына сәйкес болуы керек."
        : "Проверьте введённые значения. Все характеристики должны соответствовать требованиям данных.";
    if (error.status === 403)
      return language === "kk"
        ? "Сессияны жаңарту қажет. Әрекетті қайта орындаңыз."
        : "Нужно обновить сессию. Повторите действие.";
    if (error.status === 409)
      return language === "kk"
        ? "Бұл әрекет бұрынғы сұрауға сәйкес келмейді. Нәтижені жаңартып, қайта көріңіз."
        : "Действие конфликтует с предыдущим запросом. Обновите результат и повторите попытку.";
    if (error.status === 404)
      return language === "kk"
        ? "Бұл жазба табылмады."
        : "Эта запись не найдена.";
    if (error.status === 503)
      return language === "kk"
        ? "Модель әлі дайын емес. Деректер мен модельді дайындап, қайта көріңіз."
        : "Модель пока не готова. Подготовьте данные и модель и повторите попытку.";
  }
  return language === "kk"
    ? "Сервермен байланысу мүмкін болмады. Жергілікті сервердің жұмысын тексеріп, қайта көріңіз."
    : "Не удалось связаться с сервером. Проверьте, что локальный сервер работает, и повторите попытку.";
}
