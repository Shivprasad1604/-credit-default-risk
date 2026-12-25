export default function ({ data, parentElement }) {
  const root = parentElement.querySelector('.root'), sig = data.cards.map(c => c.label).join('|');
  if (root._sig !== sig) { root._sig = sig; root.innerHTML = `<div class="g ${data.plain ? 'plain' : ''}">${data.cards.map(c => `<div class="k"><div class="h">${c.color ? '<i></i>' : ''}<span>${c.label}</span></div><div class="v n"></div><p class="d"></p>${c.meters ? `<div class="mt">${c.meters.map(m => `<span>${m.label}</span><div class="tr"><i></i></div><span class="n"></span>`).join('')}</div>` : ''}</div>`).join('')}</div>`; }
  root.querySelectorAll('.k').forEach((k, i) => { const c = data.cards[i];
    if (c.color) k.querySelector('.h i').style.background = c.color;
    countTo(k.querySelector('.v'), c.value, c.fmt); k.querySelector('.d').textContent = c.desc;
    (c.meters || []).forEach((m, j) => { const b = k.querySelectorAll('.tr i')[j]; b.style.background = m.color; setTimeout(() => b.style.width = Math.min(m.value, 1) * 100 + '%', 30); countTo(k.querySelectorAll('.mt > .n')[j], m.value, 'pct0'); });
  });
}
