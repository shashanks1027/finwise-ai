import {
  monthID,
  monthKey,
  totals,
  sum,
  validate,
  predict,
  suggest,
  counterparty,
  dayNumber,
  dayString,
  previewCSV,
  duplicates,
  forecast,
  backtest,
  outliers,
  median,
} from './ledger.mjs';

const $ = (s) => document.querySelector(s);
const main = $('main'),
  modal = $('dialog');
const pages = {
  overview: 'Overview',
  transactions: 'Transactions',
  insights: 'Insights',
  forecast: 'Forecast',
};
const palette = ['#2858de', '#60b8af', '#f8a765', '#8eaafa', '#254364', '#cbd4df'];
const icons = {
  Rent: 'house',
  'Food & Dining': 'utensils',
  Groceries: 'shopping-cart',
  Transport: 'car',
  'Bills & Utilities': 'zap',
  Shopping: 'shopping-bag',
  Health: 'heart-pulse',
  Education: 'graduation-cap',
  Entertainment: 'clapperboard',
  Transfers: 'arrow-right-left',
  Salary: 'briefcase-business',
  'Other Income': 'banknote',
};
const icon = (id, size = 18) =>
  `<svg class="icon" width="${size}" height="${size}" aria-hidden="true"><use href="./assets/icons.svg#${id}"></use></svg>`;
const esc = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  );
const money = (v) =>
  `${v < 0 ? '−' : ''}₹${Math.abs(v).toLocaleString('en-IN', { maximumFractionDigits: 2 })}`;
const rounded = (v) => money(Math.round(v));
const dateName = (s, opts) => new Date(s + 'T00:00:00').toLocaleDateString('en-GB', opts);
const month = (id, year = false) =>
  dateName(monthKey(id) + '-01', { month: 'short', year: year ? 'numeric' : undefined });
const monthSpan = (a, b) =>
  a === b ? month(a, true) : month(a, Math.floor(a / 12) !== Math.floor(b / 12)) + ' – ' + month(b, true);
const today = () => new Date().toLocaleDateString('sv-SE');
const group = (items, key) =>
  items.reduce((map, r) => {
    const k = key(r);
    if (!map.has(k)) map.set(k, []);
    map.get(k).push(r);
    return map;
  }, new Map());
const options = (items, selected) =>
  items.map((v) => `<option ${v === selected ? 'selected' : ''}>${esc(v)}</option>`).join('');
const storageKey = 'finwise-ledger-v1';
let data, state, previous, page, first, last, range, rows, stats, flags;
let filter = '',
  query = '',
  offset = 0,
  chart = 'bars',
  scale = null,
  skipLast = false,
  timer,
  pending;
const sample = () => ({ rows: data.sample, demo: true, original: true });
const bounds = () => {
  const ids = state.rows.map((r) => monthID(r.date));
  const now = monthID(today());
  first = ids.length ? ids.reduce((a, b) => Math.min(a, b)) : now;
  last = ids.length ? ids.reduce((a, b) => Math.max(a, b)) : now;
  range = [first, last];
  skipLast = false;
  query = filter = '';
  offset = 0;
};
function notice(message) {
  clearTimeout(timer);
  $('#notice').textContent = message;
  timer = setTimeout(() => ($('#notice').textContent = ''), 4200);
}
function save(next, message) {
  previous = state;
  state = next;
  try {
    sessionStorage.setItem(storageKey, JSON.stringify(state));
  } catch {
    message += ' Browser storage unavailable. Export before refreshing.';
  }
  modal.close();
  bounds();
  render();
  notice(message);
}
function route() {
  const name = location.hash.slice(1);
  if (name === 'top' && page) return;
  page = Object.hasOwn(pages, name) ? name : 'overview';
  document.title = pages[page] + ' · FinWise';
  offset = 0;
  render();
  window.scrollTo(0, 0);
}
function render() {
  const [start, end] = range;
  rows = state.rows
    .filter((r) => monthID(r.date) >= start && monthID(r.date) <= end)
    .reverse()
    .sort((a, b) => b.date.localeCompare(a.date));
  stats = totals(rows, start, end);
  flags = state.original
    ? data.flags.map((i) => state.rows[i]).filter((r) => rows.includes(r))
    : outliers(rows);
  $('nav').innerHTML = Object.entries(pages)
    .map(([id, label]) => `<a href="#${id}" ${page === id ? 'aria-current="page"' : ''}>${label}</a>`)
    .join('');
  $('.tools').innerHTML = `<button data-action="data" class="dataset">${icon('database', 16)}
    ${state.demo ? 'Sample data' : 'My ledger'} ${icon('chevron-down', 15)}</button>
    <button class="primary" data-action="add">${icon('plus')} Add<span> transaction</span></button>`;
  main.innerHTML = `<div class="heading"><h1>${pages[page]}</h1><div class="actions">
    <button data-action="period" class="outline">${icon('calendar-days', 16)}${monthSpan(start, end)} ${icon('chevron-down', 15)}</button>
    <button data-action="import" class="outline" aria-label="Import CSV or PDF">${icon('upload', 16)}<span>Import CSV or PDF</span></button>
    </div></div>${{ overview, transactions, insights, forecast: forecastPage }[page]()}`;
  if (page === 'transactions') list();
}
function waves() {
  const paths = Array.from(
    { length: 30 },
    (_, i) => `<path d="M-4 ${170 + i * 2} Q65 ${5 + i * 5} 126 ${66 + i * 3} T270 ${-58 + 4 * i}"/>`,
  ).join('');
  return `<svg class="waves" aria-hidden="true" viewBox="0 0 240 155" fill="none" stroke="currentColor" stroke-width=".85">${paths}</svg>`;
}
function spark(key) {
  const vs = stats.series.map((m) => m[key]);
  if (vs.length < 2) return '';
  const min = vs.reduce((a, b) => Math.min(a, b)),
    max = vs.reduce((a, b) => Math.max(a, b));
  let points = vs.map((v, i) => [(i * 105) / (vs.length - 1), 42 - (37 * (v - min)) / (max - min || 1)]);
  const d = points.map(([x, y], i) => (i ? 'L' + x + ',' + y : 'M' + x + ',' + y)).join(' ');
  return `<svg class="spark ${key}" viewBox="-3 0 111 56" aria-hidden="true">
    <defs><linearGradient id="fade-${key}" x2="0" y2="1"><stop stop-color="currentColor" stop-opacity=".22"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs>
    <path d="${d}L105,56 L0,56Z" fill="url(#fade-${key})"/><path d="${d}" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}
function overview() {
  const { savings, income, expense, series } = stats;
  const kpis = [
    [
      'Total savings',
      savings,
      'wallet',
      income ? `${((savings / income) * 100).toFixed(1)}% of income` : 'No income recorded',
      'savings',
    ],
    [
      'Total income',
      income,
      'arrow-down-left',
      `${rounded(income / series.length)} avg. per month`,
      'income',
    ],
    [
      'Total expenses',
      expense,
      'arrow-up-right',
      `${rounded(expense / series.length)} avg. per month`,
      'expense',
    ],
  ];
  return `<div class="summary">${kpis
    .map(
      ([title, value, id, note, key]) => `<div class="metric ${key}">
    <div class="label">${icon(id, 17)}${title}</div><strong>${money(value)}</strong><small>${note}</small>
    ${key === 'savings' ? waves() : spark(key)}</div>`,
    )
    .join('')}</div>
    <div class="charts"><section class="panel flow"><div class="panelhead"><h2>Cash flow</h2>
    <div class="switch">${['day', 'month'].map((v) => `<button class="text" data-action="${v}" aria-pressed="${daily() === (v === 'day')}">${v === 'day' ? 'Day' : 'Month'}</button>`).join('')}</div>
    <div class="switch">${['bars', 'line'].map((v, i) => `<button data-action="${v}" aria-label="${i ? 'Line' : 'Bar'} chart" aria-pressed="${chart === v}">${icon(i ? 'chart-line' : 'rows-3', 17)}</button>`).join('')}</div></div>
    <div class="legend"><span>Income</span><span>Expenses</span></div>${cashflow(series)}</section>
    <section class="panel breakdown"><div class="panelhead"><h2>Spending by category</h2>
    <a class="link" href="#insights">Details ${icon('arrow-up-right', 15)}</a></div>${distribution()}</section></div>
    <section class="panel recent"><div class="panelhead"><h2>Recent transactions</h2>
      <a class="link" href="#transactions" data-action="all">View all ${icon('arrow-right', 16)}</a></div>
      ${table(rows.slice(0, 5))}</section>`;
}
// Daily by default for one or two months, where monthly bars say little.
const daily = () => (scale ?? (range[1] - range[0] <= 1 ? 'day' : 'month')) === 'day';
const day = (s) => dateName(s, { day: 'numeric', month: 'short' });
function cashflow(series) {
  const bars = [];
  if (daily()) {
    const days = rows.map((r) => dayNumber(r.date));
    const lo = Math.min(...days),
      hi = Math.max(...days);
    // shortcut: long periods group days into equal buckets of at most 62 bars.
    const size = Math.ceil((hi - lo + 1) / 62) || 1;
    for (let d = lo; d <= hi; d += size)
      bars.push({ from: dayString(d), to: dayString(Math.min(d + size - 1, hi)), income: 0, expense: 0 });
    for (const r of rows) bars[Math.floor((dayNumber(r.date) - lo) / size)][r.type] += r.amount;
  }
  const step = Math.ceil(series.length / 12);
  for (let i = 0; !daily() && i < series.length; i += step) {
    const chunk = series.slice(i, i + step);
    bars.push({
      from: chunk[0].id,
      to: chunk.at(-1).id,
      income: sum(chunk, 'income'),
      expense: sum(chunk, 'expense'),
    });
  }
  const high = Math.max(1, ...bars.flatMap((b) => [b.income, b.expense]));
  const scale = Math.pow(10, Math.floor(Math.log10(high / 4)));
  const ceiling = Math.ceil((high / 4 / scale) * 2) * scale * 2;
  const ticks = Array.from({ length: 5 }, (_, i) => (ceiling * i) / 4);
  const axes = ticks
    .map(
      (v, i) =>
        `<div class="axis" style="bottom:${i * 25}%"><span>₹${v >= 1000000 ? +(v / 100000).toFixed(1) + 'L' : v >= 1000 ? +(v / 1000).toFixed(1) + 'k' : +v.toFixed(1)}</span></div>`,
    )
    .join('');
  let lines = '';
  if (chart === 'line') {
    lines = `<svg viewBox="0 0 100 100" preserveAspectRatio="none" class="lines" aria-hidden="true">${[
      'income',
      'expense',
    ]
      .map(
        (k) =>
          `<polyline class="${k}" points="${bars.map((b, i) => [((i + 0.5) * 100) / bars.length, 100 - (100 * b[k]) / ceiling].join(',')).join(' ')}" fill="none" stroke="currentColor" stroke-width="2.5" vector-effect="non-scaling-stroke"/>`,
      )
      .join('')}</svg>`;
  }
  const every = Math.ceil(bars.length / 10);
  const title = (b) =>
    daily() ? (b.from === b.to ? day(b.from) : day(b.from) + ' – ' + day(b.to)) : monthSpan(b.from, b.to);
  const label = (b, i) => (daily() ? (i % every ? '' : day(b.from)) : month(b.from));
  return `<div class="plot">${axes}${lines}${bars
    .map(
      (b, i) => `<button class="pair ${chart}" ${daily() ? '' : `data-action="drill" data-index="${b.from}" data-end="${b.to}"`}
    aria-label="${title(b)}, income ${money(b.income)}, expenses ${money(b.expense)}">
    <i class="income" style="--value:${(b.income * 100) / ceiling}%"></i><i class="expense" style="--value:${(b.expense * 100) / ceiling}%"></i>
    <span>${label(b, i)}</span><div class="tooltip ${i === 0 ? 'first' : i === bars.length - 1 ? 'last' : ''}">${title(b)}<br>Income ${money(b.income)}<br>Expenses ${money(b.expense)}</div></button>`,
    )
    .join('')}</div>`;
}
function distribution() {
  const cats = stats.byCategory.slice(0, 5);
  if (!cats.length) return empty('No expenses in this period.');
  if (stats.byCategory.length > 5)
    cats.push(['Other', stats.byCategory.slice(5).reduce((s, [, v]) => s + v, 0)]);
  let progress = 0;
  const segments = cats
    .map(([c, v], i) => {
      const share = (v * 100) / stats.expense;
      const seg = `<circle cx="90" cy="90" r="76" pathLength="100" fill="none" stroke="${palette[i]}" stroke-width="23" stroke-dasharray="${Math.max(0, share - 0.52)} ${100 - Math.max(0, share - 0.52)}" stroke-dashoffset="${-progress}"><title>${esc(c)} · ${money(v)}</title></circle>`;
      progress += share;
      return seg;
    })
    .join('');
  return `<div class="split"><div class="donut"><svg viewBox="0 0 180 180" aria-hidden="true">${segments}</svg>
    <div><small>Total spent</small><b>${rounded(stats.expense)}</b></div></div>
    <div class="key">${cats
      .map(
        ([c, v], i) => `<button data-action="category" data-index="${i}">
      <i style="background:${palette[i]}"></i>${esc(c)}<b>${((100 * v) / stats.expense).toFixed(1)}%</b></button>`,
      )
      .join('')}</div></div>`;
}
const empty = (text) => `<p class="empty">${text}</p>`;
const tag = (r) => `<span class="cat">${icon(icons[r.category], 15)}${esc(r.category)}</span>`;
function table(items) {
  if (!items.length) return empty('No matching transactions.');
  return `<div class="ledger"><div class="tr titles"><span>Transaction</span><span>Category</span><span>Date</span><span>Amount</span></div>
    ${items
      .map(
        (r) => `<button data-action="edit" data-index="${state.rows.indexOf(r)}" class="tr">
    <span class="desc"><span class="badge tone${data.classifier.labels.indexOf(r.category) % 6}">${icon(icons[r.category])}</span>
    <span>${esc(r.description)}<small>${dateName(r.date, { day: 'numeric', month: 'short' })} · ${esc(r.category)}</small></span></span>
    ${tag(r)}<span class="date">${dateName(r.date, { day: 'numeric', month: 'short', year: 'numeric' })}</span>
    <b class="${r.type === 'income' ? 'positive' : ''}">${r.type === 'income' ? '+' : '−'}${money(r.amount)}</b>${icon('chevron-right', 16)}</button>`,
      )
      .join('')}</div>`;
}
function transactions() {
  return `<section class="panel"><div class="filters"><label class="search">${icon('search')}<input id="search" aria-label="Search transactions" placeholder="Search transactions" value="${esc(query)}"></label>
  <select id="category-filter" aria-label="Filter by category"><option value="">All categories</option>${options(data.classifier.labels, filter)}</select>
  <button class="outline" data-action="export">${icon('download', 16)}Export ledger</button></div><div id="list"></div></section>`;
}
function list() {
  const items = rows.filter(
    (r) =>
      (!filter || filter === r.category) &&
      r.description.toLowerCase().includes(query.trim().toLowerCase()),
  );
  $('#list').innerHTML =
    table(items.slice(offset, offset + 20)) +
    `<div class="pager">${items.length ? offset + 1 : 0}–${Math.min(items.length, offset + 20)} of ${items.length}
    <button aria-label="Previous" data-action="prev" ${offset ? '' : 'disabled'}>${icon('chevron-left')}</button>
    <button aria-label="Next" data-action="next" ${items.length > offset + 20 ? '' : 'disabled'}>${icon('chevron-right')}</button></div>`;
}
function insights() {
  const months = stats.series.length;
  const dates = rows.map((r) => dayNumber(r.date));
  const days = dates.length ? Math.max(...dates) - Math.min(...dates) + 1 : 1;
  // Under two months of entries, a monthly average is mostly one partial month.
  const [per, span] = days < 60 ? ['Daily', days] : ['Monthly', months];
  const needs = stats.byCategory.reduce((s, [c, v]) => s + (data.needs.includes(c) ? v : 0), 0);
  const recurring = [
    ...group(
      rows.filter((r) => r.type === 'expense' && !['Rent', 'Transfers'].includes(r.category)),
      (r) => r.description.toLowerCase().replace(/\d+/g, '').trim(),
    ).values(),
  ].filter((g) => {
    const m = new Set(g.map((r) => monthID(r.date))).size;
    return (
      m >= 3 &&
      g.length <= m + 1 &&
      g.every((r) => Math.abs(r.amount - sum(g) / g.length) <= (0.05 * sum(g)) / g.length)
    );
  });
  const merchants = [
    ...group(
      rows.filter((r) => r.type === 'expense'),
      (r) => counterparty(r.description),
    ).entries(),
  ]
    .sort((a, b) => sum(b[1]) - sum(a[1]))
    .slice(0, 6);
  const pairs = (title, items, none = 'No matches in this period.') =>
    `<section class="panel"><h2>${title}</h2>${
      items.length
        ? items.map(([k, v]) => `<div class="row"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('')
        : empty(none)
    }</section>`;
  return `<div class="grid">${pairs(
    'Spending by category',
    stats.byCategory.map(([c, v]) => [c, money(v)]),
  )}
    ${pairs(
      'Top merchants',
      merchants.map(([c, g]) => [c, `${money(sum(g))} · ${g.length}×`]),
    )}
    ${pairs(`${per} averages`, [
      ['Needs', rounded(needs / span)],
      ['Other expenses', rounded((stats.expense - needs) / span)],
      ['Savings', rounded(stats.savings / span)],
      ['Savings rate', stats.income ? ((stats.savings * 100) / stats.income).toFixed(1) + '%' : 'N/A'],
    ])}
    ${pairs(
      'Recurring payments',
      recurring.map((g) => [g[0].description, rounded(median(g.map((r) => r.amount))) + ' × ' + g.length]),
      months < 3 ? 'Needs at least three months of entries.' : undefined,
    )}</div>
    <section class="panel"><h2>Unusual spending</h2><p>${state.original ? 'Isolation Forest flags from the full sample ledger.' : 'This tab flags amounts over three times the category median when there are at least five payments. Transfers are not flagged.'}</p>
    ${flags.length ? table(flags.slice(0, 30)) : empty('No flags for this period.')}</section>`;
}
function forecastPage() {
  const [start, end] = range,
    until = end - (skipLast ? 1 : 0);
  const history = rows.filter((r) => monthID(r.date) <= until);
  const demo = state.original && start === first && until === last;
  const projected = forecast(history, start, until, demo ? flags : outliers(history));
  const tests = demo ? data.test : backtest(history, start, until);
  const error = (key) => rounded(tests.reduce((s, r) => s + Math.abs(r[key] - r.actual), 0) / tests.length);
  return `<section class="panel"><div class="panelhead"><h2>${month(until + 1, true)} estimate</h2>
    <label class="check"><input type="checkbox" id="partial" ${skipLast ? 'checked' : ''} ${end === start ? 'disabled' : ''}> Exclude ${month(end)} if incomplete</label></div>
    ${
      projected.length
        ? `<strong class="big">${rounded(sum(projected, 'estimate'))}</strong>
    <p>${
      until === start
        ? 'One month of history. The estimate repeats adjusted spending.'
        : 'Each trend uses monthly expenses after unusual payments are removed. Months without entries count as zero.'
    }
    ${demo ? 'The sample uses Isolation Forest.' : 'Custom periods use a threshold of three times the category median for groups of five or more.'}</p>
    <div class="forecast-table"><div class="row titles"><span>Category</span><span>${month(until)} actual</span><span>${month(until + 1)} estimate</span></div>
    ${projected.map((r) => `<div class="row">${tag(r)}<span>${money(r.actual)}</span><b>${rounded(r.estimate)}</b></div>`).join('')}</div>`
        : empty('Add an expense to see an estimate.')
    }</section>
    <section class="panel"><h2>Forecast accuracy</h2>${
      tests.length
        ? `<p>Average absolute error over ${tests.length} test months. Each test uses earlier entries only and includes every actual expense.</p>
      <div class="row">Linear regression<b>${error('linear_regression')}</b></div><div class="row">Historical average<b>${error('average_baseline')}</b></div>`
        : empty('At least three months with enough expense history are required.')
    }</section>`;
}
function dialog(title, body) {
  modal.innerHTML = `<div class="panelhead"><h2 id="modal-title">${title}</h2><button aria-label="Close" data-action="close">${icon('x', 21)}</button></div>${body}<p id="error" role="alert"></p>`;
  if (!modal.open) modal.showModal();
}
const submit = (label) => `<button class="primary" type="submit">${label}</button>`;
function edit(index) {
  const old = state.rows[index];
  const r = old || { date: today(), description: '', amount: '', type: 'expense' };
  dialog(
    old ? 'Edit transaction' : 'Add transaction',
    `<form id="entry">
    <label>Description<input name="description" required maxlength="250" placeholder="e.g. Metro pass" value="${esc(r.description)}"></label>
    <div class="fields"><label>Amount (₹)<input type="number" name="amount" min="0.01" step="0.01" required value="${r.amount}"></label>
      <label>Date<input type="date" name="date" required value="${r.date}"></label></div>
    <div class="fields"><label>Type<select name="type"><option value="expense">Expense</option><option value="income" ${r.type === 'income' ? 'selected' : ''}>Income</option></select></label>
      <label>Category<select name="category">${options(data.categories[r.type], r.category)}</select></label></div>
    <p id="suggestion"></p>
    ${state.original && !old ? '<label class="check"><input type="checkbox" name="fresh"> Start fresh without the sample entries</label>' : ''}
    <div class="actions">${old ? '<button type="button" class="danger" data-action="delete">Delete transaction</button>' : ''}${submit(old ? 'Save changes' : 'Add transaction')}</div></form>`,
  );
  const form = $('#entry'),
    f = form.elements;
  let manual = !!old,
    fixedType = !!old;
  function suggest() {
    if (!fixedType && f.description.value.trim()) {
      const best = predict(data.classifier, f.description.value)[0];
      f.type.value = data.categories.income.includes(best.category) ? 'income' : 'expense';
    }
    const best = suggest(data.classifier, f.description.value, f.type.value);
    if (!manual) {
      f.category.innerHTML = options(data.categories[f.type.value], best.category);
      f.category.value = best.category;
    }
    $('#suggestion').textContent = f.description.value.trim()
      ? `Suggested category · ${best.category} · ${Math.round(best.confidence * 100)}% confidence${best.confidence < 0.5 ? ' · Please check' : ''}`
      : '';
  }
  if (old) f.category.value = old.category;
  f.description.oninput = suggest;
  f.type.onchange = () => {
    fixedType = true;
    manual = false;
    suggest();
  };
  f.category.onchange = () => {
    fixedType = manual = true;
  };
  if (old)
    $('[data-action="delete"]').onclick = () =>
      save({ rows: state.rows.filter((x) => x !== old), demo: state.demo }, 'Transaction deleted');
  form.onsubmit = (e) => {
    e.preventDefault();
    try {
      const entry = validate(Object.fromEntries(new FormData(form)), data);
      const fresh = f.fresh?.checked;
      const updated = fresh ? [] : state.rows.slice();
      if (old) updated[index] = entry;
      else updated.push(entry);
      save(
        { rows: updated, demo: !fresh && state.demo },
        old ? 'Transaction updated' : 'Transaction added',
      );
    } catch (err) {
      $('#error').textContent = err.message;
    }
  };
}
function importFile() {
  dialog(
    'Import CSV or PDF',
    `<p>Choose a bank statement PDF with selectable text or a CSV. Files are read in this tab.</p>
    <label class="file">Statement file<input type="file" accept=".pdf,application/pdf,.csv,text/csv" id="csv"></label>
    <div id="unlock"></div>
    <a class="link" href="./assets/example-statement.pdf" download>Download example PDF ${icon('download')}</a>
    <details id="formats"><summary>Supported formats</summary>
      <p>PDF · One dated transaction per line, with debit and credit columns, DR/CR labels or signed amounts. Scans need OCR.</p>
      <p>CSV · Use date, description, amount, type and optional category. Dates support YYYY-MM-DD or DD/MM/YYYY.</p>
      <button class="link" data-action="example">Download example CSV ${icon('download')}</button>
    </details>
    <div id="preview"></div>`,
  );
  const input = $('#csv');
  let revision = 0;
  input.onchange = () => read();
  async function read(password = '') {
    const job = ++revision;
    const current = () => input === $('#csv') && job === revision;
    $('#preview').innerHTML = '';
    $('#unlock').innerHTML = '';
    $('#error').textContent = '';
    const file = input.files[0];
    if (!file) return;
    const pdf = /\.pdf$/i.test(file.name) || file.type === 'application/pdf';
    $('#formats').open = false;
    $('#preview').textContent = pdf ? 'Reading statement…' : 'Reading CSV…';
    try {
      if (file.size > 5000000) throw Error('Choose a file under 5 MB.');
      const result = pdf
        ? await (
            await import('./pdf.mjs')
          ).previewPDF(new Uint8Array(await file.arrayBuffer()), data, password)
        : previewCSV(await file.text(), window.Papa, data);
      if (!current()) return;
      pending = result;
      const { valid, errors } = pending;
      $('#preview').innerHTML = `<p>${valid.length} valid · ${errors.length} rejected</p>
        ${pdf ? '<span>Check each date, direction and amount against the statement. Some layouts can omit entries.</span>' : ''}
        ${errors.length ? `<p class="danger">${errors.slice(0, 5).map(esc).join('<br>')}</p><label class="check"><input type="checkbox" id="ack"> Skip rejected entries and unreadable pages</label>` : ''}
        ${
          valid.length
            ? `<label>Import mode<select id="mode"><option value="replace">Replace current data</option><option value="append" ${state.original ? '' : 'selected'}>Append to current data</option></select></label>
        <div id="matches"></div><div class="previewRows">${valid
          .map(
            (r, i) => `<label>${esc(r.description)} · ${r.date} · ${r.type} · ${money(r.amount)}
        ${r.confidence != null ? ` · ${Math.round(r.confidence * 100)}% confidence` : ''}<select data-row="${i}">${options(data.categories[r.type], r.category)}</select></label>`,
          )
          .join('')}</div>
        <div id="import-total"></div>
        ${pdf ? '<label class="check"><input type="checkbox" id="reviewed"> I checked these entries against my statement</label>' : ''}
        <button class="primary" id="accept">Import transactions</button>`
            : ''
        }`;
      if (!valid.length) return;
      const matches = () => {
        const duplicate = duplicates($('#mode').value === 'append' ? state.rows : [], valid);
        const count = duplicate.filter(Boolean).length;
        $('#matches').innerHTML = count
          ? `<label class="check"><input type="checkbox" id="keep"> Keep ${count} possible duplicates</label>`
          : '';
        pending.duplicate = duplicate;
        const summarize = () => {
          const selected = valid.filter((_, i) => !duplicate[i] || $('#keep')?.checked);
          const total = (kind) => money(sum(selected.filter((r) => r.type === kind)));
          $('#import-total').textContent =
            `${selected.length} to import · ${total('income')} in · ${total('expense')} out`;
        };
        if ($('#keep')) $('#keep').onchange = summarize;
        summarize();
      };
      $('#mode').onchange = matches;
      matches();
      $('#preview').onchange = (e) => {
        if (e.target.dataset.row) valid[Number(e.target.dataset.row)].category = e.target.value;
      };
      $('#accept').onclick = () => {
        if (pdf && !$('#reviewed').checked) {
          $('#error').textContent = 'Review the statement and check the confirmation box first.';
          return;
        }
        if (errors.length && !$('#ack').checked) {
          $('#error').textContent = 'Confirm that rejected rows can be skipped.';
          return;
        }
        const accepted = valid.filter((_, i) => !pending.duplicate[i] || $('#keep')?.checked);
        if (!accepted.length) {
          $('#error').textContent = 'All entries match existing transactions.';
          return;
        }
        const append = $('#mode').value === 'append';
        save(
          { rows: append ? state.rows.concat(accepted) : accepted, demo: append && state.demo },
          `Imported ${accepted.length} transactions`,
        );
      };
    } catch (err) {
      if (!current()) return;
      $('#preview').innerHTML = '';
      $('#error').textContent = err.message;
      if (pdf && err.message.includes('PDF password')) {
        $('#unlock').innerHTML =
          '<form><label>PDF password<input name="password" type="password" autocomplete="off" required></label><button class="outline">Open statement</button></form>';
        $('#unlock form').onsubmit = (e) => {
          e.preventDefault();
          read(e.target.elements.password.value);
        };
        $('#unlock input').focus();
      }
    }
  }
}
function download(entries, name = 'finwise') {
  if (!entries.length) {
    notice('Nothing to export');
    return;
  }
  const csv = window.Papa.unparse(entries, {
    columns: ['date', 'description', 'amount', 'type', 'category'],
    escapeFormulae: true,
  });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }));
  link.download = name + '.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function period() {
  dialog(
    'Reporting period',
    `<form id="range"><div class="fields">${['From', 'Through'].map((label, i) => `<label>${label}<input type="month" min="${monthKey(first)}" max="${monthKey(last)}" value="${monthKey(range[i])}" required></label>`).join('')}</div>
    <div class="actions"><button type="button" data-action="reset-range">All dates</button>${submit('Apply period')}</div></form>`,
  );
  $('#range').onsubmit = (e) => {
    e.preventDefault();
    const [a, b] = Array.from($('#range').querySelectorAll('input'), (n) => monthID(n.value));
    if (!Number.isFinite(a + b) || a > b || a < first || b > last) {
      $('#error').textContent = 'Choose a valid range within the ledger.';
      return;
    }
    range = [a, b];
    offset = 0;
    skipLast = false;
    modal.close();
    render();
  };
}
function dataMenu() {
  dialog(
    'Ledger settings',
    `<p>${state.rows.length} transactions. ${state.demo ? 'Includes sample entries.' : ''} Changes are saved in this tab. Export your ledger before closing it.</p>
    ${[['export', 'download', 'Export entire ledger'], ['import', 'upload', 'Import CSV or PDF'], ...(previous ? [['undo', 'undo-2', 'Undo last change']] : []), ['fresh', 'file-text', 'Start empty ledger'], ['reset', 'rotate-ccw', 'Restore sample data']].map(([k, ic, text]) => `<button class="menuitem" data-action="${k}">${icon(ic)} ${text}</button>`).join('')}`,
  );
}
function confirmReset(fresh) {
  dialog(
    'Replace this ledger?',
    `<p>All current entries will be replaced. Export your ledger first to keep a copy.</p>
    <div class="actions"><button data-action="close">Cancel</button><button class="primary" id="replace">${fresh ? 'Start empty' : 'Restore sample'}</button></div>`,
  );
  $('#replace').onclick = () => save(fresh ? { rows: [], demo: false } : sample(), 'Ledger replaced');
}
function model() {
  const m = data.classifier;
  dialog(
    'About the model',
    `<p>FinWise suggests categories from descriptions using character patterns and logistic regression. The model is trained on synthetic data and runs in your browser.</p>
    <div class="row">Random holdout · ${m.testCount} entries<b>${(100 * m.accuracy).toFixed(1)}%</b></div>
    <div class="row">Unseen merchants · five folds<b>${(100 * m.grouped).toFixed(1)}%</b></div>
    <p>New merchants are harder to identify. Review suggestions before saving. Your corrections stay in the ledger and do not retrain the model.</p>
    <details><summary>Correct predictions by category</summary>${m.labels.map((label, i) => `<div class="row">${esc(label)}<b>${m.confusion[i][i]} / ${m.confusion[i].reduce((a, b) => a + b, 0)}</b></div>`).join('')}</details>`,
  );
}
document.addEventListener('click', (event) => {
  const b = event.target.closest('[data-action]');
  if (!b) return;
  const k = b.dataset.action,
    i = Number(b.dataset.index);
  switch (k) {
    case 'add':
      edit();
      break;
    case 'edit':
      edit(i);
      break;
    case 'close':
      modal.close();
      break;
    case 'data':
      dataMenu();
      break;
    case 'model':
      model();
      break;
    case 'period':
      period();
      break;
    case 'reset-range':
      bounds();
      modal.close();
      render();
      break;
    case 'drill':
      range = [i, Number(b.dataset.end)];
      skipLast = false;
      render();
      break;
    case 'day':
    case 'month':
      scale = k;
      render();
      break;
    case 'line':
    case 'bars':
      chart = k;
      render();
      break;
    case 'all':
      filter = query = '';
      break;
    case 'category':
      filter = i < 5 ? stats.byCategory[i][0] : '';
      query = '';
      location.hash = i < 5 ? 'transactions' : 'insights';
      break;
    case 'import':
      importFile();
      break;
    case 'example':
      download(data.sample.slice(0, 6), 'example');
      break;
    case 'export':
      download(state.rows);
      break;
    case 'fresh':
    case 'reset':
      confirmReset(k === 'fresh');
      break;
    case 'undo':
      if (previous) {
        save(previous, 'Last change undone');
        previous = null;
      }
      break;
    case 'prev':
    case 'next':
      offset += k === 'prev' ? -20 : 20;
      list();
      break;
  }
});
document.addEventListener('input', (e) => {
  if (e.target.id === 'search') {
    query = e.target.value;
    offset = 0;
    list();
  }
  if (e.target.id === 'category-filter') {
    filter = e.target.value;
    offset = 0;
    list();
  }
  if (e.target.id === 'partial') {
    skipLast = e.target.checked;
    render();
  }
});
modal.addEventListener('close', () => {
  modal.innerHTML = '';
  pending = null;
});
window.addEventListener('hashchange', route);
async function start() {
  const response = await fetch('./model.json');
  if (!response.ok) throw Error('Unable to load model');
  data = await response.json();
  try {
    state = JSON.parse(sessionStorage.getItem(storageKey));
  } catch {}
  if (!state || !Array.isArray(state.rows)) state = sample();
  bounds();
  route();
}
start().catch((err) => {
  main.textContent = 'The ledger could not load. Refresh to retry.';
  console.error(err);
});
