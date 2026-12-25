export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector('.root'), $ = s => root.querySelector(s);
  if (!$('.hero')) root.innerHTML = `
    <section class="hero" aria-label="Expected loss overview"><div class="glow"></div><canvas aria-hidden="true"></canvas>
      <div class="l"><p class="lab">Expected loss next month</p><div class="big n"></div><p class="say"></p>
        <div class="stats"><div><span>Total exposure</span><b class="n ex"></b></div><div><span>Share of exposure</span><b class="n pc"></b></div>
        <div><span>Accounts selected</span><b class="n ac"></b> <small class="of"></small></div></div></div>
      <div class="r"><div class="dial"><svg viewBox="0 0 220 220" role="img"></svg><div class="mid"><b class="n mv"></b><span class="ml"></span></div></div><div class="leg"></div></div>
      <p class="cap">Contours: density of selected accounts by PD and bill size</p></section>`;
  const hero = $('.hero'); hero.style.setProperty('--sev', data.sevColor);
  countTo($('.big'), data.el, 'usd'); countTo($('.ex'), data.exposure, 'usd'); countTo($('.pc'), data.pct, 'pct1'); countTo($('.ac'), data.n, 'int');
  $('.of').textContent = 'of ' + FMT.int(data.total);
  $('.say').innerHTML = `Likely to go unpaid if <b>${FMT.pct0(data.lgd)}</b> of each defaulted bill is lost. Weighted by bill size, the average account sits in the <b>${data.severity.toLowerCase()}</b> risk range.`;

  /* outer ring: who the loss comes from. inner arc: how much of the exposure it is */
  const svg = $('.dial svg'), TAU = Math.PI * 2, top = -Math.PI / 2, gap = .045;
  let a = top; const live = data.tiers.filter(t => t.share > 0);
  const segs = live.map(t => { const a0 = a, a1 = a + t.share * TAU; a = a1; const g = live.length > 1 ? Math.min(gap / 2, t.share * TAU / 3) : .0005;
    return `<path class="seg" data-t="${t.name}" d="${arc(110, 110, 98, a0 + g, a1 - g)}" stroke="${t.color}" stroke-width="14" fill="none"/>`; }).join('');
  const L = TAU * 78, prev = svg._o ?? L; svg._o = L * (1 - Math.min(data.pct, 1));
  svg.setAttribute('aria-label', `${FMT.pct1(data.pct)} of exposure expected to be lost. ` + live.map(t => `${t.name} ${FMT.pct0(t.share)}`).join(', '));
  svg.innerHTML = `${segs}<circle cx="110" cy="110" r="78" fill="none" stroke="var(--line)" stroke-width="5"/><circle class="val" cx="110" cy="110" r="78" fill="none" stroke="${data.sevColor}" stroke-width="5" stroke-linecap="round" transform="rotate(-90 110 110)" stroke-dasharray="${L}" stroke-dashoffset="${prev}"/>`;
  setTimeout(() => { const v = svg.querySelector('.val'); if (v) v.style.strokeDashoffset = svg._o; }, 30);
  $('.leg').innerHTML = `<p>Expected loss by tier</p>` + data.tiers.map(t => `<button data-t="${t.name}" ${t.n ? '' : 'disabled style="opacity:.4"'} title="Show only ${t.name.toLowerCase()} risk accounts"><i style="background:${t.color}"></i>${t.name}<span class="n">${FMT.usd(t.el)}</span><span class="n s">${FMT.pct0(t.share)}</span></button>`).join('');
  const mid = t => { if (t) { $('.mv').textContent = FMT.pct0(t.share); $('.mv')._v = undefined; $('.ml').textContent = `of loss, from ${FMT.int(t.n)} accounts`; }
    else { countTo($('.mv'), data.pct, 'pct1'); $('.ml').textContent = 'of exposure expected lost'; } };
  mid();
  root.querySelectorAll('[data-t]').forEach(el => {
    const t = data.tiers.find(x => x.name === el.dataset.t);
    const mark = on => { root.querySelectorAll('.seg').forEach(s => { s.classList.toggle('on', on && s.dataset.t === t.name); s.classList.toggle('dim', on && s.dataset.t !== t.name); }); mid(on ? t : null); };
    el.onmouseenter = el.onfocus = () => mark(true); el.onmouseleave = el.onblur = () => mark(false);
    el.onclick = () => setTriggerValue('tier', t.name);
  });

  /* contour lines of the real PD x bill-size density, levels creeping slowly outward */
  const cv = $('canvas'), cx = cv.getContext('2d'), G = data.grid, R = G.length, C = G[0].length, N = 9;
  let raf, last = 0, seen = true;
  const draw = now => {
    const w = hero.clientWidth, h = hero.clientHeight, d = Math.min(devicePixelRatio || 1, 2);
    if (cv.width !== Math.round(w * d)) cv.width = Math.round(w * d); if (cv.height !== Math.round(h * d)) cv.height = Math.round(h * d);
    cx.setTransform(d, 0, 0, d, 0, 0); cx.clearRect(0, 0, w, h); cx.strokeStyle = data.sevColor; cx.lineWidth = 1;
    const sx = w / (C - 1), sy = h / (R - 1), ph = (now / 14000) % 1;
    for (let k = 0; k < N; k++) {
      const u = (k + 1 - ph) / N, lv = Math.pow(u, 1.7); if (lv < .004) continue;
      cx.globalAlpha = .34 * Math.min(1, u * 4) * Math.min(1, (1 - u) * 5 + .15); cx.beginPath();
      for (let r = 0; r < R - 1; r++) for (let c = 0; c < C - 1; c++) {
        const p = G[r][c], q = G[r][c + 1], s = G[r + 1][c + 1], t = G[r + 1][c], m = (p > lv) | (q > lv) << 1 | (s > lv) << 2 | (t > lv) << 3;
        if (m === 0 || m === 15) continue;
        const e = [];
        if ((p > lv) !== (q > lv)) e.push([c + (lv - p) / (q - p), r]); if ((q > lv) !== (s > lv)) e.push([c + 1, r + (lv - q) / (s - q)]);
        if ((s > lv) !== (t > lv)) e.push([c + (lv - t) / (s - t), r + 1]); if ((t > lv) !== (p > lv)) e.push([c, r + (lv - p) / (t - p)]);
        for (let i = 0; i + 1 < e.length; i += 2) { cx.moveTo(e[i][0] * sx, e[i][1] * sy); cx.lineTo(e[i + 1][0] * sx, e[i + 1][1] * sy); }
      }
      cx.stroke();
    }
  };
  const loop = t => { raf = requestAnimationFrame(loop); if (!seen || t - last < 50) return; last = t; draw(t); };
  draw(performance.now()); if (!REDUCED) raf = requestAnimationFrame(loop);
  const io = new IntersectionObserver(e => { seen = e[0].isIntersecting; }); io.observe(hero);
  return () => { cancelAnimationFrame(raf); io.disconnect(); };
}
