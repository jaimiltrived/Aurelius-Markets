export function isIndianTicker(ticker: string): boolean {
  const t = ticker.toUpperCase().trim();
  return (
    t.endsWith('.NS') ||
    t.endsWith('.BO') ||
    t.endsWith('.NSI') ||
    t.endsWith('.BSE') ||
    t.startsWith('^NSE') ||
    t.startsWith('^BSE') ||
    t.startsWith('^CNX') ||
    t.startsWith('^INDIAVIX') ||
    t.startsWith('^NSMIDCP') ||
    t.startsWith('^CRSLDX')
  );
}

export function getCurrencySymbol(ticker: string, explicitSymbol?: string): string {
  if (explicitSymbol) return explicitSymbol;
  const t = ticker.toUpperCase().trim();
  if (isIndianTicker(t)) return '₹';
  if (t.endsWith('.L') || t === '^FTSE') return '£';
  if (t.endsWith('.T') || t === '^N225') return '¥';
  return '$';
}

export function formatPrice(value: number, ticker: string, explicitSymbol?: string): string {
  const sym = getCurrencySymbol(ticker, explicitSymbol);
  const locale = isIndianTicker(ticker) ? 'en-IN' : 'en-US';
  return `${sym}${value.toLocaleString(locale, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}
