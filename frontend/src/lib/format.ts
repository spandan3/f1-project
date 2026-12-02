/** "2024-03-02 00:00:00" -> "2 Mar 2024" (falls back to the raw string if it can't be parsed). */
export function formatRaceDate(value?: string | null): string {
  if (!value) return '';
  const d = new Date(value.slice(0, 10) + 'T00:00:00');
  if (Number.isNaN(d.getTime())) return value;
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
}

/** Fallback season list used before /status has loaded. */
export const DEFAULT_YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025];
