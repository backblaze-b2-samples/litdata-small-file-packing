/** Inputs that mean the user is moving the page themselves: stop re-landing then. */
const USER_SCROLL_EVENTS = ["wheel", "touchstart", "keydown", "pointerdown"] as const;

/**
 * Re-run `land` whenever the page layout changes for `settleMs` after a
 * programmatic scroll, so content that finishes loading above the target (a
 * chunk table, a versions list) cannot push it back below the fold. Stops early
 * as soon as the user scrolls, types or clicks. Returns the cleanup.
 */
export function keepInViewWhileLayoutSettles(land: () => void, settleMs = 8000): () => void {
  if (typeof ResizeObserver === "undefined") return () => {};
  let stopped = false;
  // A notification already queued when the user scrolls must not pull the page back.
  const observer = new ResizeObserver(() => {
    if (!stopped) land();
  });
  // The body grows or shrinks whenever anything in the page changes height.
  observer.observe(document.body);
  const stop = () => {
    stopped = true;
    observer.disconnect();
    window.clearTimeout(timer);
    for (const name of USER_SCROLL_EVENTS) window.removeEventListener(name, stop, true);
  };
  const timer = window.setTimeout(stop, settleMs);
  for (const name of USER_SCROLL_EVENTS) window.addEventListener(name, stop, { capture: true, passive: true });
  return stop;
}
