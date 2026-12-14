/** Bytes as "43.8 MB" / "161 MB" / "1.25 GB" (manga dependency and model sizes). */
export function formatMb(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb >= 10 ? Math.round(mb) : mb.toFixed(1)} MB`;
}
