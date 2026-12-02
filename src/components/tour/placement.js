/** Geometry helpers for the tour: where to scroll, and where the panel goes relative to the spotlight. */

export const SHEET_BREAKPOINT = 640; // below this width the panel becomes a bottom sheet
const GAP = 16;
const EDGE = 12;
const PAD = 8; // spotlight padding around the target

export const reducedMotion = () => typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const isSheet = () => window.innerWidth < SHEET_BREAKPOINT;

const topbarHeight = () => document.querySelector('.topbar')?.getBoundingClientRect().height || 0;

/** A target counts as visible when it has a box and lies horizontally inside the viewport (e.g. not an off-canvas sidebar). */
export function visibleRect(el) {
  if (!el) return null;
  const r = el.getBoundingClientRect();
  if (r.width < 2 || r.height < 2 || r.right <= 0 || r.left >= window.innerWidth) return null;
  return r;
}

/**
 * Scroll the window so the target sits in the free area (below the sticky header, above a bottom sheet).
 * With `panelHeight` (floating panel), leave room for the panel above or below the target when both can fit.
 */
export function scrollTargetIntoView(el, { sheetHeight = 0, panelHeight = 0, instant = false } = {}) {
  const r = el.getBoundingClientRect();
  const head = topbarHeight();
  const freeTop = head + GAP;
  const freeBottom = window.innerHeight - (sheetHeight ? sheetHeight + GAP : GAP);
  const free = freeBottom - freeTop;
  const room = panelHeight ? panelHeight + GAP + PAD : 0;
  const visible = r.top >= freeTop && r.bottom <= freeBottom;
  const panelFits = !room || freeBottom - r.bottom >= room || r.top - freeTop >= room;
  const bothFit = room && r.height + 2 * PAD + room <= free;
  if (visible && (panelFits || !bothFit)) return; // nothing better is possible
  const offset = bothFit ? PAD + (free - r.height - 2 * PAD - room) / 2
    : r.height + 2 * PAD <= free ? (free - r.height) / 2 : PAD;
  const top = Math.max(0, window.scrollY + r.top - freeTop - offset);
  window.scrollTo({ top, behavior: instant || reducedMotion() ? 'auto' : 'smooth' });
}

export function spotlightBox(r) {
  if (!r) return null;
  return { top: r.top - PAD, left: r.left - PAD, width: r.width + 2 * PAD, height: r.height + 2 * PAD };
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/** Panel position next to the spotlight: below, above, right, left, else the corner furthest from the target. */
export function panelPosition(box, w, h) {
  const vw = window.innerWidth, vh = window.innerHeight, head = topbarHeight();
  if (!box) return { top: clamp((vh - h) / 2, EDGE, vh - h - EDGE), left: clamp((vw - w) / 2, EDGE, vw - w - EDGE), placement: 'center' };
  const cx = clamp(box.left + box.width / 2 - w / 2, EDGE, vw - w - EDGE);
  const cy = clamp(box.top + box.height / 2 - h / 2, head + EDGE, vh - h - EDGE);
  if (box.top + box.height + GAP + h <= vh - EDGE) return { top: box.top + box.height + GAP, left: cx, placement: 'bottom' };
  if (box.top - GAP - h >= head + EDGE) return { top: box.top - GAP - h, left: cx, placement: 'top' };
  if (box.left + box.width + GAP + w <= vw - EDGE) return { top: cy, left: box.left + box.width + GAP, placement: 'right' };
  if (box.left - GAP - w >= EDGE) return { top: cy, left: box.left - GAP - w, placement: 'left' };
  const right = box.left + box.width / 2 < vw / 2;
  return { top: vh - h - EDGE, left: right ? vw - w - EDGE : EDGE, placement: 'corner' };
}
