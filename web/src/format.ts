export const count = (n: number) => n.toLocaleString("en-US");

export const plural = (n: number, one: string, many = `${one}s`) =>
  `${count(n)} ${n === 1 ? one : many}`;

export function percent(rate: number): string {
  if (rate === 0) return "0%";
  if (rate < 0.001) return "<0.1%";
  const value = rate * 100;
  return `${value < 10 ? Number(value.toFixed(1)) : Math.round(value)}%`;
}

export function short(value: number | string | undefined): string {
  if (typeof value !== "number") return value ?? "";
  const size = Math.abs(value);
  if (size >= 100_000)
    return value.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 1 });
  if (size >= 100) return value.toLocaleString("en-US", { maximumFractionDigits: 0 });
  return String(Number(value.toPrecision(3)));
}

export const fileName = (path: string) => path.split(/[\\/]/).pop() || path;

export const when = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
