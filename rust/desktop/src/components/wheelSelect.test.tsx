import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { SelectDropdown } from "./controls";

const options = [{ value: "Universal", label: "Universal" }, { value: "Korean", label: "Korean" }];

describe("SelectDropdown mouse wheel", () => {
  it("changes the choice when the wheel is unlocked", () => {
    const onChange = vi.fn();
    render(<SelectDropdown label="Prompt Profile" value="Universal" onChange={onChange} options={options} wheelSelect />);
    fireEvent.wheel(screen.getByLabelText("Prompt Profile"), { deltaY: 100 });
    expect(onChange).toHaveBeenCalledWith("Korean");
  });

  it("leaves the choice alone when the wheel is locked", () => {
    const onChange = vi.fn();
    render(<SelectDropdown label="Prompt Profile" value="Universal" onChange={onChange} options={options} />);
    fireEvent.wheel(screen.getByLabelText("Prompt Profile"), { deltaY: 100 });
    expect(onChange).not.toHaveBeenCalled();
  });
});
