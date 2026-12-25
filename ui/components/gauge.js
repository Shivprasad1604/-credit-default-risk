export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.root'), $ = s => root.querySelector(s), A = p => Math.PI * (1 + p);
  if (!$('.c')) root.innerHTML = `<div class="c"><svg class="gg" viewBox="0 0 300 168" role="img"><g class="zs"></g><g class="nd"><path d="M150 144 L46 150 L150 156 Z" fill="var(--text)"/><circle cx="150" cy="150" r="9" fill="var(--text)"/><circle cx="150" cy="150" r="4" fill="var(--surface)"/></g></svg>
    <div class="v n"></div><div class="s">chance of default next month</div><div class="vd"><span class="vt"></span><small></small></div>
    <div class="f"><div><span>Riskier than</span><b class="n rk"></b></div><div><span>Expected loss</span><b class="n el"></b></div><div><span>Current bill</span><b class="n bl"></b></div></div></div>`;
  $('.zs').innerHTML = data.zones.map(z => `<path class="z" d="${arc(150, 150, 126, A(z.from) + .012, A(z.to) - .012)}" fill="none" stroke="${z.color}" stroke-width="${z.name === data.tier ? 18 : 12}" opacity="${z.name === data.tier ? 1 : .38}"><title>${z.name}: ${FMT.pct0(z.from)} to ${FMT.pct0(z.to)}</title></path>`).join('');
  $('svg.gg').setAttribute('aria-label', `Chance of default ${FMT.pct0(data.p)}, ${data.tier} risk`);
  const nd = $('.nd'); if (!nd.style.transform) { nd.style.transform = 'rotate(0deg)'; nd.getBoundingClientRect(); }
  setTimeout(() => nd.style.transform = `rotate(${data.p * 180}deg)`, 30);
  $('.c').style.setProperty('--c', data.color); countTo($('.v'), data.p, 'pct1'); countTo($('.rk'), data.rank, 'pct0'); countTo($('.el'), data.el, 'usd'); countTo($('.bl'), data.bill, 'usd');
  $('.vt').textContent = data.verdict; $('.vd small').textContent = `${data.tier} risk tier`;
}
