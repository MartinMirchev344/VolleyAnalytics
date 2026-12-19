/** Scroll `viewport` (and nothing around it) so that `item` inside it is in view. */
export function scrollIntoList(viewport: HTMLElement | null, item: Element | null | undefined) {
  if (!viewport || !item) return;
  const outer = viewport.getBoundingClientRect();
  const inner = item.getBoundingClientRect();
  if (inner.top < outer.top) viewport.scrollTop -= outer.top - inner.top;
  else if (inner.bottom > outer.bottom) viewport.scrollTop += inner.bottom - outer.bottom;
}
