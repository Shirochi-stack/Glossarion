import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Api, GenderResolution } from "../../lib/api";
import { GENDER_DECISIONS, GenderDecisionPanel, overviewLines, shownGender } from "./GenderDecisionPanel";

const summary: GenderResolution = {
  found: true,
  raw_name: "李娜",
  translated_name: "Li Na",
  current_decision: "auto",
  can_resolve: true,
  calculated_auto_gender: "female",
  calculated_auto_label: "Female",
  editor_label: "Female",
  threshold_percent: "10",
  bias_label: "Balanced",
  total: 5,
  history_lines: ["Female: 4 (80.0%)", "Male: 1 (20.0%)"],
  flip_count: 1,
  flip_lines: ["Chapter 3: Female -> Male"],
  note: "Counts are unique chapter/file tracker observations, not textual mention counts.",
  decisions: GENDER_DECISIONS,
};

afterEach(cleanup);

describe("shownGender", () => {
  const status = (label: string, conflict = false) => ({ label, conflict, decision: "auto", can_resolve: conflict });

  it("offers the tracker's gender when the row has none, so that it can be emptied", () => {
    expect(shownGender("", status("Male"))).toBe("Male");
    expect(shownGender("Female", status("Male"))).toBe("Female");
    expect(shownGender("", status("Male / Female", true))).toBe("");
  });

  it("is only the row's own gender where the tracker has no say (another category)", () => {
    expect(shownGender("", undefined)).toBe("");
    expect(shownGender("Male", undefined)).toBe("Male");
  });
});

describe("GenderDecisionPanel", () => {
  it("shows the PySide6 overview lines", () => {
    expect(overviewLines(summary)).toEqual([
      "Calculated Auto result: Female · Editor display: Female",
      "Ignore rare flips: 10% · Bias: Balanced",
    ]);
  });

  it("loads the tracking history and applies the chosen decision", async () => {
    const setGenderDecision = vi.fn(async () => ({ ok: true, decision: "male", updated_rows: 2 }));
    const api = {
      genderResolution: vi.fn(async () => summary),
      setGenderDecision,
    } as unknown as Api;
    const onApplied = vi.fn();
    render(<GenderDecisionPanel api={api} bookRef="/books/a.epub" rawName="李娜" onApplied={onApplied} />);
    await waitFor(() => expect(screen.getByText("Tracking history")).toBeTruthy());
    expect(screen.getByText("Female: 4 (80.0%)")).toBeTruthy();
    expect(screen.getByText("Gender flips: 1")).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Exclude Gender Column" })).toBeTruthy();

    fireEvent.click(screen.getByRole("tab", { name: "Male" }));
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(setGenderDecision).toHaveBeenCalledWith("/books/a.epub", "李娜", "male"));
    await waitFor(() => expect(onApplied).toHaveBeenCalledWith("male", 2));
    expect(await screen.findByText(/2 glossary row\(s\)/)).toBeTruthy();
  });

  it("says so when the book has no gender tracker", async () => {
    const api = {
      genderResolution: vi.fn(async () => ({ found: false, message: "No gender tracker for this book." })),
    } as unknown as Api;
    render(<GenderDecisionPanel api={api} bookRef="b" rawName="x" />);
    expect(await screen.findByText("No gender tracker for this book.")).toBeTruthy();
  });
});
