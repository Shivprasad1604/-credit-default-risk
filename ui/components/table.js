const COLS = [['id', 'Account'], ['tierRank', 'Tier'], ['pd', 'Chance of default'], ['el', 'Expected loss'], ['bill', 'Current bill'], ['limit', 'Limit'], ['late', 'Months late now'], ['late6', 'Late, 6 mo total'], ['util', 'Credit used'], ['def', 'Defaulted']];
export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector('.root'), S = root._s ??= { q: '', key: 'el', dir: -1, open: null };
  if (!root.querySelector('table')) root.innerHTML = `<div class="bar"><div class="q">${icon('<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>')}<input type="search" aria-label="Search accounts" placeholder="Search account, tier, age group or limit band"></div><span class="ct" role="status"></span></div><div class="w" tabindex="0" aria-label="Watch list table"><table><thead><tr><th><button tabindex="-1" style="visibility:hidden">.</button></th>${COLS.map(([k, l]) => `<th data-k="${k}"><button>${l}</button></th>`).join('')}</tr></thead><tbody></tbody></table></div>`;
  const body = root.querySelector('tbody'), input = root.querySelector('input');
  const detail = r => `<tr class="dt"><td colspan="11"><div class="in"><div><span>Age</span><b>${r.age} (${r.ageGroup})</b></div><div><span>Education</span><b>${r.edu}</b></div><div><span>Marital status</span><b>${r.mar}</b></div><div><span>Limit band (NT$)</span><b>${r.band}</b></div>
    <div><span>Riskier than</span><b class="n">${FMT.pct1(r.pctile)} of portfolio</b></div><div><span>Six-month bills repaid</span><b class="n">${FMT.pct1(r.p2b)}</b></div><div><span>Share of selected loss</span><b class="n">${(r.elShare * 100).toFixed(3)}%</b></div><div><span>Latest status</span><b>${r.status}</b></div><button class="go" data-go="${r.id}">Explain this score</button></div></td></tr>`;
  const render = () => {
    const q = S.q.trim().toLowerCase();
    const rows = data.rows.filter(r => !q || `${r.id} ${r.tier} ${r.ageGroup} ${r.band}`.toLowerCase().includes(q)).sort((a, b) => ((a[S.key] > b[S.key]) - (a[S.key] < b[S.key])) * S.dir || a.id - b.id);
    root.querySelector('.ct').textContent = q ? `${FMT.int(rows.length)} of ${FMT.int(data.rows.length)} listed accounts match` : `${FMT.int(rows.length)} accounts listed`;
    root.querySelectorAll('th[data-k]').forEach(h => h.dataset.k === S.key ? h.setAttribute('aria-sort', S.dir < 0 ? 'descending' : 'ascending') : h.removeAttribute('aria-sort'));
    body.innerHTML = rows.map(r => `<tr class="r ${S.open === r.id ? 'open' : ''}" data-id="${r.id}"><td><button class="x" aria-expanded="${S.open === r.id}" aria-label="Details for account ${r.id}">${icon('<path d="m9 18 6-6-6-6"/>')}</button></td><td class="n">${r.id}</td><td><span class="bd" style="--c:${data.colors[r.tier]}">${r.tier}</span></td><td><div class="pd"><div><i style="width:${r.pd * 100}%;background:${data.colors[r.tier]}"></i></div><span class="n">${FMT.pct1(r.pd)}</span></div></td><td class="n">$${FMT.int(r.el)}</td><td class="n">$${FMT.int(r.bill)}</td><td class="n">$${FMT.int(r.limit)}</td><td class="n">${r.late}</td><td class="n">${r.late6}</td><td class="n">${FMT.pct0(r.util)}</td><td>${r.def ? 'Yes' : 'No'}</td></tr>${S.open === r.id ? detail(r) : ''}`).join('') || `<tr><td colspan="11" class="em">No listed account matches that search. Clear it, or raise "Accounts to show".</td></tr>`;
  };
  input.oninput = () => { S.q = input.value; render(); };
  root.querySelectorAll('th[data-k] button').forEach(b => b.onclick = () => { const k = b.parentElement.dataset.k; S.dir = S.key === k ? -S.dir : -1; S.key = k; render(); });
  body.onclick = e => { const go = e.target.closest('[data-go]'); if (go) return setTriggerValue('score', +go.dataset.go);
    const tr = e.target.closest('tr.r'); if (!tr) return; const id = +tr.dataset.id, kb = e.target.closest('.x') && e.detail === 0; S.open = S.open === id ? null : id; render(); if (kb) body.querySelector(`[data-id="${id}"] .x`)?.focus(); };
  render();
}
