import { describe, expect, it } from "vitest";
import { EtaTracker, formatEta } from "./eta";

describe("EtaTracker", () => {
  it("ignores startup/baseline sample and estimates from recent completion window", () => {
    const eta = new EtaTracker(8);
    // Baseline at t=0 with 10 chapters already done from an earlier session
    expect(eta.update("job-1", 10, 110, 0)).toBeNull();
    // 1 chapter completes 10s later -> 99 remaining * 10s = 990s
    const s1 = eta.update("job-1", 11, 110, 10_000);
    expect(s1).toBeCloseTo(990, 0);
    // Another 5 chapters complete over 50s -> steady 10s/ch -> ~940s
    const s2 = eta.update("job-1", 16, 110, 60_000);
    expect(s2).not.toBeNull();
    expect(s2!).toBeGreaterThan(900);
    expect(s2!).toBeLessThan(1000);
  });

  it("resets cleanly on a new job id and formats calmly", () => {
    const eta = new EtaTracker();
    eta.update("job-1", 0, 20, 0);
    expect(eta.update("job-1", 2, 20, 20_000)).not.toBeNull();
    expect(eta.update("job-2", 0, 20, 30_000)).toBeNull();

    expect(formatEta(null)).toBe("");
    expect(formatEta(28)).toBe("~30s left");
    expect(formatEta(840)).toBe("~14m left");
    expect(formatEta(8100)).toBe("~2h 15m left");
  });
});
