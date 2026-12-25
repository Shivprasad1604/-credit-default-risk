const I = {
  rate: '<path d="M19 5 5 19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
  crit: '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3M12 9v4M12 17h.01"/>',
  conc: '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
  auc: '<path d="M3 3v16a2 2 0 0 0 2 2h16M19 9l-5 5-4-4-3 3"/>',
  info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
};
export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.root');
  if (!root.querySelector('.g')) root.innerHTML = `<div class="g">${data.cards.map(c => `<article class="k" data-k="${c.id}" style="--c:${c.color}"><div class="h">${icon(I[c.id])}${c.label}<button class="tip" aria-label="About ${c.label}: ${c.tip}">${icon(I.info)}<span aria-hidden="true">${c.tip}</span></button></div><div class="v n"></div><p class="d"></p><div class="m"></div></article>`).join('')}</div>`;
  data.cards.forEach(c => {
    const k = root.querySelector(`[data-k="${c.id}"]`), m = k.querySelector('.m'); k.style.setProperty('--c', c.color);
    countTo(k.querySelector('.v'), c.value, c.fmt); k.querySelector('.d').textContent = c.desc;
    if (c.id === 'rate') { const mx = Math.max(...c.bars, .01), w = 200 / c.bars.length;
      m.innerHTML = `<svg viewBox="0 0 200 46" preserveAspectRatio="none" role="img" aria-label="Default rate by PD decile">${c.bars.map((b, i) => `<rect x="${i * w + 1.5}" width="${w - 3}" y="${46 - Math.max(b / mx * 44, 1.5)}" height="${Math.max(b / mx * 44, 1.5)}" rx="2" fill="${c.color}" opacity="${.35 + .65 * i / c.bars.length}"><title>PD decile ${i + 1}: ${FMT.pct1(b)} defaulted</title></rect>`).join('')}</svg>`; }
    if (c.id === 'crit') m.innerHTML = `<div class="bar">${c.parts.map(p => `<i style="flex:${p.share} 0 0;background:${p.color}" title="${p.name}: ${FMT.int(p.n)} accounts, ${FMT.pct1(p.share)}"></i>`).join('')}</div><div class="bl">Accounts by tier, low to critical</div>`;
    if (c.id === 'conc') { const pts = c.curve.map((y, i) => `${(i / (c.curve.length - 1) * 200).toFixed(1)},${(45 - y * 44).toFixed(1)}`).join(' ');
      m.innerHTML = `<svg viewBox="0 0 200 46" preserveAspectRatio="none" role="img" aria-label="Defaulters caught as more accounts are reviewed"><polygon points="0,45 ${pts} 200,45" fill="${c.color}" opacity=".16"/><polyline points="${pts}" fill="none" stroke="${c.color}" stroke-width="2" vector-effect="non-scaling-stroke"/><path d="M0 45L200 1" stroke="var(--faint)" stroke-dasharray="3 4" vector-effect="non-scaling-stroke"/><path d="M40 45V${45 - c.value * 44}" stroke="var(--text)" vector-effect="non-scaling-stroke"/></svg>`; }
    if (c.id === 'auc') { const X = v => (v - .7) / .1 * 100;
      m.innerHTML = `<div style="position:relative;height:22px;border-bottom:1px solid var(--line2);margin:0 6px">${c.models.map(p => `<i title="${p.name}: ${p.v.toFixed(3)}" style="position:absolute;bottom:-6px;left:calc(${X(p.v)}% - 6px);width:12px;height:12px;border-radius:50%;background:${p.on ? c.color : 'var(--raised)'};border:2px solid ${p.on ? c.color : 'var(--faint)'}"></i>`).join('')}</div><div class="bl" style="display:flex;justify-content:space-between;margin-top:.6rem"><span>0.70</span><span>four models compared</span><span>0.80</span></div>`; }
  });
}
