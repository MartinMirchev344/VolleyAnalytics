import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { useShortcuts } from "./useShortcuts";

function Page({ onKey }: { onKey: (key: string) => void }) {
  useShortcuts({ n: () => onKey("n"), Enter: () => onKey("Enter"), " ": () => onKey("space") });
  return (
    <div>
      <input aria-label="Name" />
      <label>
        <input type="radio" name="show" /> All
      </label>
      <button type="button">Save</button>
    </div>
  );
}

describe("useShortcuts", () => {
  it("runs a shortcut, in either letter case", async () => {
    const onKey = vi.fn();
    render(<Page onKey={onKey} />);
    await userEvent.keyboard("n");
    await userEvent.keyboard("N");
    expect(onKey.mock.calls).toEqual([["n"], ["n"]]);
  });

  it("stays out of the way while typing or with Ctrl held", async () => {
    const onKey = vi.fn();
    render(<Page onKey={onKey} />);
    await userEvent.click(screen.getByLabelText("Name"));
    await userEvent.keyboard("n{Enter}");
    await userEvent.keyboard("{Control>}n{/Control}");
    expect(onKey).not.toHaveBeenCalled();
  });

  it("still works while a radio button has focus, except for its own keys", async () => {
    const onKey = vi.fn();
    render(<Page onKey={onKey} />);
    await userEvent.click(screen.getByRole("radio", { name: "All" }));
    await userEvent.keyboard("n ");
    expect(onKey.mock.calls).toEqual([["n"]]);
  });

  it("leaves Enter and Space to a focused button", async () => {
    const onKey = vi.fn();
    render(<Page onKey={onKey} />);
    screen.getByRole("button", { name: "Save" }).focus();
    await userEvent.keyboard("{Enter} n");
    expect(onKey.mock.calls).toEqual([["n"]]);
  });
});
