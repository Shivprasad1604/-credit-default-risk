const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
const FMT = {
  int: v => Math.round(v).toLocaleString('en-US'),
  pct0: v => (v * 100).toFixed(0) + '%', pct1: v => (v * 100).toFixed(1) + '%',
  f3: v => v.toFixed(3),
  usd: v => { const s = v < 0 ? '-' : '', a = Math.abs(v);
    return s + (a >= 1e6 ? '$' + (a / 1e6).toFixed(1) + 'M' : a >= 1e4 ? '$' + Math.round(a / 1e3).toLocaleString('en-US') + 'k' : '$' + Math.round(a).toLocaleString('en-US')); },
};
/* animate from whatever the element last showed to the new value */
function countTo(el, to, fmt, ms = 650) {
  const from = el._v ?? 0, f = FMT[fmt];
  el._v = to; cancelAnimationFrame(el._r); clearTimeout(el._t);
  if (REDUCED || from === to) { el.textContent = f(to); return; }
  const t0 = performance.now();
  const step = t => { const k = Math.min((t - t0) / ms, 1), e = 1 - Math.pow(1 - k, 3);
    el.textContent = f(from + (to - from) * e); if (k < 1) el._r = requestAnimationFrame(step); };
  el._r = requestAnimationFrame(step);
  el._t = setTimeout(() => { cancelAnimationFrame(el._r); el.textContent = f(to); }, ms + 120);
}
const icon = p => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${p}</svg>`;
const polar = (cx, cy, r, a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
function arc(cx, cy, r, a0, a1) {
  const [x0, y0] = polar(cx, cy, r, a0), [x1, y1] = polar(cx, cy, r, a1);
  return `M${x0.toFixed(2)} ${y0.toFixed(2)}A${r} ${r} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}
