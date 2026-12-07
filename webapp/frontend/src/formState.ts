import type { FeatureDefinition, Meta } from "./api";

export type Draft = Record<string, string>;
export type FieldIssue = { code: "required" | "number" | "integer" | "min" | "max" | "category" | "floor"; limit?: number };
export const DRAFT_KEY = "baspana-draft-v1";

export function validateDraft(meta: Meta, draft: Draft): Record<string, FieldIssue> {
  const issues: Record<string, FieldIssue> = {};
  for (const field of meta.features) {
    const raw = draft[field.name]?.trim() ?? "";
    if (!raw) { if (field.required) issues[field.name] = { code: "required" }; continue; }
    if (field.type === "select") {
      if (!field.options?.some((option) => String(option.value) === raw)) issues[field.name] = { code: "category" };
      continue;
    }
    const value = Number(raw);
    if (!Number.isFinite(value)) issues[field.name] = { code: "number" };
    else if (field.step === 1 && !Number.isInteger(value)) issues[field.name] = { code: "integer" };
    else if (typeof field.min === "number" && value < field.min) issues[field.name] = { code: "min", limit: field.min };
    else if (typeof field.max === "number" && value > field.max) issues[field.name] = { code: "max", limit: field.max };
  }
  if (!issues.current_floor && !issues.total_floors && draft.current_floor && draft.total_floors && Number(draft.current_floor) > Number(draft.total_floors)) issues.current_floor = { code: "floor" };
  return issues;
}

export function fieldIssueText(issue: FieldIssue, t: (kk: string, ru: string) => string): string {
  switch (issue.code) {
    case "required": return t("Мәнді енгізіңіз.", "Укажите значение.");
    case "number": return t("Дұрыс санды енгізіңіз.", "Введите корректное число.");
    case "integer": return t("Бүтін санды енгізіңіз.", "Введите целое число.");
    case "min": return t(`Мән ${issue.limit} шамасынан кем болмауы керек.`, `Значение должно быть не меньше ${issue.limit}.`);
    case "max": return t(`Мән ${issue.limit} шамасынан аспауы керек.`, `Значение должно быть не больше ${issue.limit}.`);
    case "category": return t("Бұл санат оқыту деректерінде жоқ. Басқа санатты таңдаңыз.", "Эта категория отсутствует в обучении. Выберите другую категорию.");
    case "floor": return t("Пәтер қабаты үйдің қабат санынан аспауы керек.", "Этаж квартиры не может превышать число этажей в доме.");
  }
}

export function readDraft(meta: Meta): { draft: Draft | null; status: "restored" | "outdated" | null } {
  try {
    const raw = localStorage.getItem(DRAFT_KEY);
    if (!raw || raw.length > 10000) return { draft: null, status: null };
    const value = JSON.parse(raw);
    if (!value || value.schema !== 1 || value.model !== meta.model.version) return { draft: null, status: "outdated" };
    if (!value.features || Array.isArray(value.features) || typeof value.features !== "object") return { draft: null, status: null };
    const draft: Draft = {};
    for (const field of meta.features) {
      const item = value.features[field.name];
      if (typeof item !== "string" || item.length > 250) return { draft: null, status: null };
      draft[field.name] = item;
    }
    return { draft, status: "restored" };
  } catch { return { draft: null, status: null }; }
}

export function persistDraft(meta: Meta, draft: Draft) {
  if (!meta.features.every((field: FeatureDefinition) => typeof draft[field.name] === "string")) return;
  try { localStorage.setItem(DRAFT_KEY, JSON.stringify({ schema: 1, model: meta.model.version, features: Object.fromEntries(meta.features.map((field) => [field.name, draft[field.name]])) })); } catch { /* Draft remains available in this tab. */ }
}
