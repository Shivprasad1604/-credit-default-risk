export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector('.root');
  let nav = root.querySelector('nav');
  if (!nav) {
    root.innerHTML = `<nav aria-label="Pages" class="${data.horizontal ? 'h' : ''}"><span class="ind"></span>${data.items.map(i => `<button data-id="${i.id}">${icon(i.icon)}<span>${i.label}</span></button>`).join('')}</nav>`;
    nav = root.querySelector('nav');
  }
  const ind = nav.querySelector('.ind'), btns = [...nav.querySelectorAll('button')];
  const place = id => btns.forEach(b => {
    if (b.dataset.id !== id) return b.removeAttribute('aria-current');
    b.setAttribute('aria-current', 'page');
    ind.style.width = b.offsetWidth + 'px'; ind.style.height = b.offsetHeight + 'px';
    ind.style.transform = `translate(${b.offsetLeft}px, ${b.offsetTop}px)`;
  });
  let active = data.active;
  btns.forEach(b => b.onclick = () => { active = b.dataset.id; place(active); setTriggerValue('page', active); });
  place(active);
  if (data.horizontal) { const b = btns.find(x => x.dataset.id === active); nav.scrollTo({ left: b.offsetLeft - (nav.clientWidth - b.offsetWidth) / 2, behavior: REDUCED ? 'auto' : 'smooth' }); }
  const ro = new ResizeObserver(() => place(active)); ro.observe(nav);
  return () => ro.disconnect();
}
