/**
 * Sliding-window + EMA ETA estimator for chapter translation runs.
 *
 * Unlike cumulative `elapsed / completed` (which gets skewed permanently by startup
 * overhead, glossary extraction, or early rate-limit stalls), this tracks only recent
 * chapter completion deltas and gently smooths bursty parallel batches.
 */
export interface EtaSample {
  t: number; // ms
  c: number; // completed chapters
}

export class EtaTracker {
  private samples: EtaSample[] = [];
  private jobId = "";
  private smoothedSec: number | null = null;
  private readonly maxSamples: number;

  constructor(maxSamples = 12) {
    this.maxSamples = Math.max(3, maxSamples);
  }

  reset(jobId = "") {
    this.jobId = jobId;
    this.samples = [];
    this.smoothedSec = null;
  }

  update(jobId: string, completed: number, total: number, nowMs = Date.now()): number | null {
    if (!jobId || total <= 0 || completed >= total) {
      if (jobId !== this.jobId) this.reset(jobId);
      return null;
    }
    if (jobId !== this.jobId) {
      this.reset(jobId);
    }

    const last = this.samples[this.samples.length - 1];
    if (!last || completed < last.c) {
      this.samples = [{ t: nowMs, c: completed }];
      this.smoothedSec = null;
      return null;
    }

    if (completed > last.c) {
      this.samples.push({ t: nowMs, c: completed });
      if (this.samples.length > this.maxSamples) {
        this.samples.shift();
      }
      const first = this.samples[0];
      const dtSec = (nowMs - first.t) / 1000;
      const dc = completed - first.c;
      if (dc > 0 && dtSec >= 1.5) {
        const rawSec = ((total - completed) * dtSec) / dc;
        this.smoothedSec =
          this.smoothedSec === null
            ? rawSec
            : this.smoothedSec * 0.6 + rawSec * 0.4;
      }
    }

    return this.smoothedSec;
  }
}

export function formatEta(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds <= 0) return "";
  if (seconds < 55) return `~${Math.max(5, Math.round(seconds / 5) * 5)}s left`;
  const totalMin = Math.max(1, Math.round(seconds / 60));
  if (totalMin < 60) return `~${totalMin}m left`;
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  return m > 0 ? `~${h}h ${m}m left` : `~${h}h left`;
}
