/**
 * Exact decimal-to-minor-unit monetary conversion without floating-point arithmetic.
 */

export const CURRENCY_DECIMALS = {
  INR: 2,
  USD: 2,
  EUR: 2,
  GBP: 2,
  AUD: 2,
  CAD: 2,
  SGD: 2,
  AED: 2,
  JPY: 0,
  KRW: 0,
  KWD: 3,
  BHD: 3,
};

export const SUPPORTED_CURRENCIES = Object.keys(CURRENCY_DECIMALS);

/**
 * Convert a decimal string (e.g. "32000.00") to exact integer minor units.
 * Returns { ok: true, amountMinor: number } or { ok: false, error: string }.
 */
export function decimalStringToMinorUnits(rawValue, currency) {
  const trimmed = String(rawValue ?? '').trim();
  if (!trimmed) {
    return { ok: true, amountMinor: null };
  }
  if (!currency || !(currency in CURRENCY_DECIMALS)) {
    return { ok: false, error: 'Select a valid ISO 4217 currency alongside amount.' };
  }
  if (!/^\d+(?:\.\d+)?$/.test(trimmed)) {
    return { ok: false, error: 'Amount must be a non-negative decimal number.' };
  }

  const decimals = CURRENCY_DECIMALS[currency];
  const [wholePart, fracPart = ''] = trimmed.split('.');

  if (fracPart.length > decimals) {
    return {
      ok: false,
      error: `${currency} supports at most ${decimals} decimal place(s).`,
    };
  }

  const paddedFrac = fracPart.padEnd(decimals, '0');
  const combined = `${wholePart}${paddedFrac}`.replace(/^0+(?=\d)/, '');
  const amountMinor = Number(combined);

  if (!Number.isSafeInteger(amountMinor) || amountMinor < 0) {
    return { ok: false, error: 'Amount is outside safe integer minor-unit range.' };
  }
  return { ok: true, amountMinor };
}

/**
 * Convert integer minor units back to display string (e.g. 3200000 INR -> "32000.00").
 */
export function minorUnitsToDecimalString(amountMinor, currency) {
  if (amountMinor === null || amountMinor === undefined) return '';
  const decimals = CURRENCY_DECIMALS[currency] ?? 2;
  if (decimals === 0) return String(amountMinor);
  const str = String(amountMinor).padStart(decimals + 1, '0');
  const splitIdx = str.length - decimals;
  return `${str.slice(0, splitIdx)}.${str.slice(splitIdx)}`;
}
