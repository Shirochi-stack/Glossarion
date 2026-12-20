import "@testing-library/dom";
import { afterEach } from "vitest";
import { cleanup } from "@testing-library/react";
import { setApi } from "./api";

afterEach(() => {
  cleanup();
  setApi(null);
});

globalThis.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
};
