import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Api } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { CustomGlossaryFields, fieldNameProblem, RelationsPromptQuestion, RelationsTrackerExtras } from "./RelationsSettings";

const TOGGLE = "glossary_enable_relations_tracker";

function mount(config: Record<string, unknown>) {
  const relationsPrompts = vi.fn(async (reset = false) => ({
    warning: reset ? "" : "The Minimal prompt is missing the relations line. Add this line to it:",
    line: "- {relations_instruction}",
    question: reset ? "" : "Reset the Minimal prompt to default?",
  }));
  const api = {
    relationsPrompts,
    patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    config: vi.fn(async () => ({ config: { ...config, [TOGGLE]: true }, state: {}, path: "" })),
  };
  useSettings.setState({ api: api as unknown as Api, config, saveStatus: "idle" });
  return api;
}
function Fields() {
  const { config, setValue } = useSettings();
  return (
    <CustomGlossaryFields label="Custom Glossary Fields" value={config.custom_glossary_fields} disabled={false}
      onChange={(v) => setValue("custom_glossary_fields", v)} />
  );
}

beforeEach(() => useWorkspace.setState({ activeBookPath: "" }));
afterEach(cleanup);

describe("Relations Tracker settings", () => {
  it("View Diagram needs the tracker and a book; the missing line is shown only while the tracker is on", async () => {
    mount({ [TOGGLE]: false });
    useWorkspace.setState({ activeBookPath: "book" });
    render(<RelationsTrackerExtras />);
    const button = screen.getByRole("button", { name: "View Diagram" }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.queryByLabelText("Relations line")).toBeNull();
    useSettings.setState({ config: { [TOGGLE]: true } });
    expect(((await screen.findByLabelText("Relations line")) as HTMLInputElement).value).toBe("- {relations_instruction}");
    expect(button.disabled).toBe(false);
  });

  it("turning the tracker on asks once to reset the prompts, after the toggle is saved", async () => {
    const api = mount({ [TOGGLE]: false });
    render(<RelationsPromptQuestion />);
    useSettings.getState().setValue(TOGGLE, true);
    expect(await screen.findByText("Reset the Minimal prompt to default?")).toBeTruthy();
    expect(api.patch.mock.invocationCallOrder[0]).toBeLessThan(api.relationsPrompts.mock.invocationCallOrder[0]);
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.relationsPrompts).toHaveBeenLastCalledWith(true));
    expect(screen.queryByText("Reset the Minimal prompt to default?")).toBeNull();
  });

  it("does not ask when the page opens with the tracker on", async () => {
    const api = mount({ [TOGGLE]: true });
    render(<RelationsPromptQuestion />);
    await new Promise((done) => setTimeout(done, 20));
    expect(api.relationsPrompts).not.toHaveBeenCalled();
  });

  it("the relations column stays in Custom Glossary Fields and is renamed in place", () => {
    mount({ [TOGGLE]: true, custom_glossary_fields: ["description", "relations", "notes"] });
    render(<Fields />);
    fireEvent.click(screen.getByRole("button", { name: "Remove relations" }));
    expect(screen.getByRole("status").textContent).toContain("stays while Enable Relations Tracker is on");
    const rename = (to: string) => {
      fireEvent.doubleClick(screen.getByText("relations"));
      const box = screen.getByLabelText("Relations field name");
      fireEvent.change(box, { target: { value: to } });
      fireEvent.keyDown(box, { key: "Enter" });
    };
    rename("Notes");
    expect(screen.getByRole("status").textContent).toBe("'Notes' is already a custom field.");
    rename("bonds");
    expect(useSettings.getState().config).toMatchObject({
      glossary_relations_field_name: "bonds", custom_glossary_fields: ["description", "bonds", "notes"],
    });
    expect(screen.getByRole("status").textContent).toBe("Relations field renamed to 'bonds'.");
  });

  it("with the tracker off a field named relations is an ordinary one", () => {
    mount({ [TOGGLE]: false, custom_glossary_fields: ["relations"] });
    render(<Fields />);
    fireEvent.click(screen.getByRole("button", { name: "Remove relations" }));
    expect(useSettings.getState().config.custom_glossary_fields).toEqual([]);
  });

  it("names a glossary column cannot take", () => {
    expect(fieldNameProblem(" ", [])).toBe("The relations field needs a name.");
    expect(fieldNameProblem("Gender", [])).toBe("'Gender' is a built-in glossary column.");
    expect(fieldNameProblem("bonds", ["notes"])).toBe("");
  });
});
