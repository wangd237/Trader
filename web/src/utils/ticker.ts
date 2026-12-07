export function normalizeTickerInput(value: string): string {
  const symbol = value.trim().toUpperCase();
  if (!/^[0-9]{6}$/.test(symbol)) return symbol;
  if (/^(60|688|689)/.test(symbol)) return `${symbol}.SH`;
  if (/^(00|300|301)/.test(symbol)) return `${symbol}.SZ`;
  if (/^(43|83|87|92)/.test(symbol)) return `${symbol}.BJ`;
  return symbol;
}
