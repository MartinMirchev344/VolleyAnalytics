import { useEffect, useRef } from "react";

export type Shortcuts = Record<string, (event: KeyboardEvent) => void>;

// Inputs that are not for typing: shortcuts still work while one of them has focus.
const NOT_TYPING = new Set(["checkbox", "radio", "button", "submit", "reset", "range", "color", "file"]);

function typing(target: HTMLElement): boolean {
  if (target.isContentEditable || target.tagName === "TEXTAREA" || target.tagName === "SELECT") return true;
  return target instanceof HTMLInputElement && !NOT_TYPING.has(target.type);
}

// Keys that a focused control acts on itself: leave them to it.
const TOGGLES = "input[type=checkbox], input[type=radio], [role=switch], [role=checkbox]";
const ARROWS = "video, audio, input[type=radio], input[type=range], [role=tab], [role=slider], [role=radio]";
const OWN_KEYS: Record<string, string> = {
  Enter: "button, a[href], summary, [role=button], [role=tab], " + TOGGLES,
  " ": "button, a[href], summary, video, audio, [role=button], [role=tab], " + TOGGLES,
  ArrowLeft: ARROWS,
  ArrowRight: ARROWS,
  ArrowUp: ARROWS,
  ArrowDown: ARROWS,
};

/** The key a shortcut is listed under: letters in lower case, others as `KeyboardEvent.key`. */
export const shortcutKey = (event: KeyboardEvent) =>
  event.key.length === 1 ? event.key.toLowerCase() : event.key;

/**
 * Page-wide keyboard shortcuts, by key. They don't fire while typing in a field, with
 * Ctrl, Alt or Meta held, or for a key the focused control handles itself (Enter on a
 * button), so the page stays usable with the keyboard alone.
 */
export function useShortcuts(shortcuts: Shortcuts, enabled = true) {
  const current = useRef(shortcuts);
  useEffect(() => {
    current.current = shortcuts;
  });
  useEffect(() => {
    if (!enabled) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing) return;
      if (event.ctrlKey || event.altKey || event.metaKey) return;
      const target = event.target instanceof HTMLElement ? event.target : null;
      if (target && typing(target)) return;
      const own = OWN_KEYS[event.key];
      if (own && target?.closest(own)) return;
      const action = current.current[shortcutKey(event)];
      if (!action) return;
      event.preventDefault();
      action(event);
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [enabled]);
}
