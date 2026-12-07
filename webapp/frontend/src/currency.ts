import fx from "../../display_fx.json";
export const displayFx = fx;
export const kztToUsd = (value: unknown): number | null => typeof value === "number" && Number.isFinite(value) ? value / fx.kzt_per_usd : null;
export const usdMoney = (value: unknown, currency = "KZT") => {
  const amount = currency === "KZT" ? kztToUsd(value) : currency === "USD" && typeof value === "number" && Number.isFinite(value) ? value : null;
  return amount === null ? "—" : `${new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 0 }).format(amount)} $`;
};
