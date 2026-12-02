/**
 * Parse the API's "2024-03-02 00:00:00" as a local date. `new Date()` on that exact
 * string is an Invalid Date in Safari, so only the YYYY-MM-DD part is used.
 */
export function parseRaceDate(value?: string | null): Date {
  return new Date((value ?? '').slice(0, 10) + 'T00:00:00');
}

/** True if the race is today or later. */
export function isUpcoming(value?: string | null): boolean {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  return parseRaceDate(value) >= today;
}

/** "2024-03-02 00:00:00" -> "2 Mar 2024" (falls back to the raw string if it can't be parsed). */
export function formatRaceDate(value?: string | null): string {
  if (!value) return '';
  const d = parseRaceDate(value);
  if (Number.isNaN(d.getTime())) return value;
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
}

/** Fallback season list used before /status has loaded. */
export const DEFAULT_YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];
