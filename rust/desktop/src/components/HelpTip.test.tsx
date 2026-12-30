import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HelpText } from "./HelpTip";
import { Modal, useEscape } from "./Modal";

const FULL = "A long description that does not fit on one line, because it explains the setting in every detail &lt;p&gt;.";
const TIP = FULL.replace("&lt;", "<").replace("&gt;", ">");
const wait = (ms: number) => act(() => void vi.advanceTimersByTime(ms));
const tip = () => screen.queryByRole("tooltip");

function Form({ onClose }: { onClose: () => void }) {
  useEscape("Form", onClose);
  return <Modal label="Form" onClose={onClose}><HelpText label="Speed" full={FULL} short="How fast it goes." /></Modal>;
}

describe("HelpText", () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());

  it("opens over the label, the short line and the icon after a short delay, and closes when the pointer leaves", () => {
    render(<HelpText label="Speed" full={FULL} short="How fast it goes." />);
    for (const el of [screen.getByText("Speed"), screen.getByText("How fast it goes."), screen.getByRole("button")]) {
      fireEvent.pointerEnter(el);
      wait(100);
      expect(tip()).toBeNull();
      wait(200);
      expect(tip()!.textContent).toBe(TIP);
      fireEvent.pointerLeave(el);
      wait(200);
      expect(tip()).toBeNull();
    }
  });

  it("stays while the pointer is over the tooltip", () => {
    render(<HelpText label="Speed" full={FULL} short="How fast it goes." />);
    fireEvent.pointerEnter(screen.getByText("Speed"));
    wait(300);
    fireEvent.pointerLeave(screen.getByText("Speed"));
    fireEvent.pointerEnter(tip()!);
    wait(1000);
    expect(tip()).toBeTruthy();
  });

  it("opens on keyboard focus with an accessible description, and closes on blur", () => {
    render(<HelpText label="Speed" full={FULL} short="How fast it goes." />);
    const icon = screen.getByRole("button", { name: "About Speed" });
    fireEvent.focus(icon);
    expect(icon.getAttribute("aria-describedby")).toBe(tip()!.id);
    expect(icon.getAttribute("title")).toBeNull();
    fireEvent.blur(icon);
    wait(200);
    expect(tip()).toBeNull();
  });

  it("a click keeps it open until a second click, a click elsewhere, or a scroll", () => {
    render(<HelpText label="Speed" full={FULL} short="How fast it goes." />);
    const icon = screen.getByRole("button");
    fireEvent.click(icon);
    fireEvent.pointerLeave(icon);
    wait(1000);
    expect(tip()).toBeTruthy();
    fireEvent.click(icon);
    expect(tip()).toBeNull();
    fireEvent.click(icon);
    fireEvent.mouseDown(document.body);
    expect(tip()).toBeNull();
    fireEvent.click(icon);
    fireEvent.scroll(document);
    expect(tip()).toBeNull();
  });

  it("keyboard focus on another icon replaces a tooltip that a click kept open; hovering does not", () => {
    render(<><HelpText label="Speed" full={FULL} short="How fast it goes." /><HelpText label="Size" full={`${FULL} (size)`} short="How big it is." /></>);
    fireEvent.click(screen.getByRole("button", { name: "About Speed" }));
    fireEvent.pointerEnter(screen.getByText("Size"));
    wait(300);
    expect(tip()!.textContent).toBe(TIP);
    fireEvent.focus(screen.getByRole("button", { name: "About Size" }));
    expect(screen.getAllByRole("tooltip").map((t) => t.textContent)).toEqual([`${TIP} (size)`]);
  });

  it("takes the larger side and scrolls when neither side of the label has room for all of it", () => {
    const height = vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockReturnValue(2000);
    const rect = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({ left: 20, top: 400, bottom: 440, width: 100, height: 40 } as DOMRect);
    render(<HelpText label="Speed" full={FULL} short="How fast it goes." />);
    fireEvent.click(screen.getByRole("button"));
    const { top, maxHeight } = tip()!.style;
    // jsdom's window is 768 px high: more room above (386 px) than below
    expect([parseFloat(top), parseFloat(maxHeight)]).toEqual([8, 386]);
    height.mockRestore();
    rect.mockRestore();
  });

  it("Escape closes the tooltip first, not the dialog under it", () => {
    const onClose = vi.fn();
    render(<Form onClose={onClose} />);
    fireEvent.click(screen.getByRole("button", { name: "About Speed" }));
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(tip()).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.keyDown(document.body, { key: "Escape" });
    expect(onClose).toHaveBeenCalled();
  });

  it("has no icon when the line already says it all, and one when a status takes the line", () => {
    const { rerender } = render(<HelpText label="Speed" full="How fast it goes." />);
    expect(screen.getByText("How fast it goes.")).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
    rerender(<HelpText label="Speed" full="How fast it goes." line="Needs a GPU" />);
    expect(screen.getByText("Needs a GPU")).toBeTruthy();
    expect(screen.queryByText("How fast it goes.")).toBeNull();
    expect(screen.getByRole("button")).toBeTruthy();
  });
});
