// Calendar arithmetic uses month indices, independent of the browser's time zone.
export const monthID = (date) => Number(date.slice(0, 4)) * 12 + Number(date.slice(5, 7)) - 1;
export const monthKey = (n) => `${Math.floor(n / 12)}-${String((n % 12) + 1).padStart(2, '0')}`;
export const sum = (list, field = 'amount') => list.reduce((n, r) => n + r[field], 0);
export const clean = (s) =>
  s
    .toLowerCase()
    .replace(/[^a-z]+/g, ' ')
    .trim();

export function predict(model, description, type) {
  // Match scikit-learn's char_wb 2–4 grams, sublinear TF and L2 normalization.
  const counts = new Map();
  for (const token of clean(description).split(' ').filter(Boolean)) {
    const word = ' ' + token + ' ';
    for (let n = 2; n <= Math.min(4, word.length); n++) {
      for (let p = 0; p + n <= word.length; p++) {
        const id = model.vocab[word.slice(p, p + n)];
        if (Number.isInteger(id)) counts.set(id, (counts.get(id) || 0) + 1);
      }
    }
  }
  const features = [...counts].map(([id, count]) => [id, (1 + Math.log(count)) * model.idf[id]]);
  const norm = Math.sqrt(features.reduce((s, [, v]) => s + v * v, 0)) || 1;
  const logits = model.coeff.map(
    (weights, i) => model.intercept[i] + features.reduce((s, [id, v]) => s + (weights[id] * v) / norm, 0),
  );
  const exp = logits.map((v) => Math.exp(v - Math.max(...logits)));
  const denom = exp.reduce((a, b) => a + b, 0);
  return model.labels
    .map((category, i) => ({ category, confidence: exp[i] / denom }))
    .filter((r) => !type || ['Salary', 'Other Income'].includes(r.category) === (type === 'income'))
    .sort((a, b) => b.confidence - a.confidence);
}

export function validate(row, data) {
  let date = String(row.date || '')
    .trim()
    .replace(/^(\d{2})\/(\d{2})\/(\d{4})$/, '$3-$2-$1');
  if (
    !/^[1-9]\d{3}-\d\d-\d\d$/.test(date) ||
    isNaN(Date.parse(date)) ||
    new Date(date).toISOString().slice(0, 10) !== date
  )
    throw Error('Invalid date');
  const description = String(row.description || '').trim();
  if (!description) throw Error('Missing description');
  const raw = String(row.amount ?? '').trim();
  const amount = Math.abs(Number(raw));
  if (
    !/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(raw) ||
    !Number.isSafeInteger(Math.round(amount * 100)) ||
    amount < 0.01 ||
    Math.abs(amount * 100 - Math.round(amount * 100)) > 0.00001
  )
    throw Error('Enter a nonzero amount with up to two decimals');
  const label = String(row.type || '')
    .trim()
    .toLowerCase();
  const type =
    new Map([
      ['credit', 'income'],
      ['cr', 'income'],
      ['debit', 'expense'],
      ['dr', 'expense'],
    ]).get(label) || label;
  if (!['income', 'expense'].includes(type)) throw Error('Unknown transaction type');
  const given = String(row.category || '')
    .trim()
    .toLowerCase();
  const result = { date, description, amount, type };
  if (!given) return { ...result, ...predict(data.classifier, description, type)[0] };
  const category = data.categories[type].find((c) => c.toLowerCase() === given);
  if (!category) throw Error('Invalid category for ' + type);
  return { ...result, category };
}

export function previewCSV(text, parser, data) {
  const parsed = parser.parse(text, {
    skipEmptyLines: 'greedy',
    delimiter: ',',
    header: true,
    transformHeader: (h) => h.trim().toLowerCase(),
  });
  if (
    parsed.meta.renamedHeaders ||
    !['date', 'description', 'type', 'amount'].every((f) => parsed.meta.fields?.includes(f))
  )
    throw Error('Use unique headers for date, description, amount, type and optional category.');
  if (parsed.errors.length) throw Error('Check CSV formatting. ' + parsed.errors[0].message);
  const valid = [],
    errors = [];
  parsed.data.forEach((row, i) => {
    try {
      valid.push(validate(row, data));
    } catch (e) {
      errors.push(`Row ${i + 2} · ${e.message}`);
    }
  });
  return { valid, errors };
}

export const fingerprint = (r) => JSON.stringify([r.date, r.description.toLowerCase(), r.type, r.amount]);
export function duplicates(current, incoming) {
  const known = new Set(current.map(fingerprint));
  return incoming.map((r) => {
    const id = fingerprint(r),
      repeat = known.has(id);
    known.add(id);
    return repeat;
  });
}

export function totals(rows, start, end) {
  const series = Array.from({ length: end - start + 1 }, (_, i) => ({
    id: i + start,
    income: 0,
    expense: 0,
    savings: 0,
  }));
  const byCategory = new Map();
  for (const r of rows) {
    const m = series[monthID(r.date) - start];
    if (!m) continue;
    m[r.type] += r.amount;
    m.savings = m.income - m.expense;
    if (r.type === 'expense') byCategory.set(r.category, (byCategory.get(r.category) || 0) + r.amount);
  }
  const income = sum(series, 'income'),
    expense = sum(series, 'expense');
  return {
    income,
    expense,
    savings: income - expense,
    series,
    byCategory: [...byCategory].sort((a, b) => b[1] - a[1]),
  };
}

export function median(values) {
  const a = [...values].sort((x, y) => x - y),
    i = Math.floor(a.length / 2);
  return a.length % 2 ? a[i] : (a[i - 1] + a[i]) / 2;
}

export function outliers(rows) {
  // Custom ledgers use an explainable category threshold. Demo flags come from the Python forest.
  const groups = new Map();
  for (const r of rows.filter((r) => r.type === 'expense')) {
    if (!groups.has(r.category)) groups.set(r.category, []);
    groups.get(r.category).push(r.amount);
  }
  const limits = new Map([...groups].map(([k, v]) => [k, v.length < 5 ? Infinity : median(v) * 3]));
  return rows.filter((r) => r.type === 'expense' && r.amount > limits.get(r.category));
}

export function forecast(rows, start, end, flags = []) {
  const excluded = new Set(flags);
  const { byCategory } = totals(rows, start, end);
  const n = end - start + 1,
    mid = (n - 1) / 2;
  return byCategory
    .map(([category]) => {
      const points = rows.filter(
        (r) => r.category === category && r.type === 'expense' && !excluded.has(r),
      );
      const { series, expense } = totals(points, start, end);
      const average = expense / n;
      const slope =
        n < 2 ? 0 : series.reduce((s, m, i) => s + (i - mid) * m.expense, 0) / ((n * (n * n - 1)) / 12);
      const actual = sum(
        rows.filter((r) => r.category === category && r.type === 'expense' && monthID(r.date) === end),
      );
      return { category, actual, average, slope, estimate: Math.max(0, average + slope * (n - mid)) };
    })
    .sort((a, b) => b.estimate - a.estimate);
}

export function backtest(rows, start, end) {
  const tests = [];
  for (let id = Math.max(start + 2, end - 2); id <= end; id++) {
    const prior = rows.filter((r) => monthID(r.date) < id && monthID(r.date) >= start);
    const prediction = forecast(prior, start, id - 1, outliers(prior));
    if (!prediction.length) continue;
    const actual = sum(rows.filter((r) => monthID(r.date) === id && r.type === 'expense'));
    tests.push({
      actual,
      linear_regression: sum(prediction, 'estimate'),
      average_baseline: sum(prediction, 'average'),
    });
  }
  return tests;
}
