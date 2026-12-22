import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import Papa from '../dist/assets/papaparse.min.js';
import {
  monthID,
  totals,
  forecast,
  backtest,
  sum,
  predict,
  previewCSV,
  duplicates,
  validate,
} from '../dist/ledger.mjs';

const data = JSON.parse(readFileSync(new URL('../dist/model.json', import.meta.url)));
const start = monthID('2026-05'),
  end = monthID('2026-10');

test('dashboard reconciles to the sample ledger', () => {
  const result = totals(data.sample, start, end);
  assert.equal(result.income, 502324);
  assert.equal(result.expense, 417778);
  assert.equal(result.savings, 84546);
  assert.equal(result.series.at(-1).expense, 77525);
});

test('browser classifier reproduces the Python sample accuracy', () => {
  const hits = data.sample.filter(
    (r) => predict(data.classifier, r.description)[0].category === r.category,
  );
  assert.equal(hits.length, 416);
  assert.equal(predict(data.classifier, 'Netflix renewal', 'expense')[0].category, 'Entertainment');
  assert.ok(
    predict(data.classifier, 'Groceries', 'income').every((r) =>
      data.categories.income.includes(r.category),
    ),
  );
});

test('adjusted forecast includes every expense in actuals', () => {
  const result = forecast(
    data.sample,
    start,
    end,
    data.flags.map((i) => data.sample[i]),
  );
  assert.equal(sum(result, 'actual'), 77525);
  assert.equal(Math.round(sum(result, 'estimate')), 58746);
  assert.equal(data.test.at(-1).actual, 77525);
});

test('CSV upload validates direction, missing fields, duplicates and quoted cells', () => {
  const csv =
    'date,description,amount,type,category\n31/10/2026,"Transport, bus",-23.60,DR,Transport\n' +
    '2026-10-31,Salary,100,expense,Salary\n2026-02-29,Invalid,1,income,\n2026-08-02,Invalid,inf,expense,\n' +
    '2026-09-01,Mistyped,100,cred,\n2026-10-31,Netflix renewal,199,debit,';
  const { valid, errors } = previewCSV(csv, Papa, data);
  assert.equal(errors.length, 4);
  assert.equal(valid.length, 2);
  assert.equal(valid[0].amount, 23.6);
  assert.equal(valid[1].category, 'Entertainment');
  assert.deepEqual(duplicates([valid[0]], valid), [true, false]);
  assert.throws(() => previewCSV('date,description,amount,type\nA,b,c,d,e', Papa, data));
  assert.throws(() => validate({ ...valid[0], amount: '0' }, data));
});

test('income-only, empty and missing months', () => {
  assert.deepEqual(
    forecast(
      data.sample.filter((r) => r.type === 'income'),
      start,
      end,
    ),
    [],
  );
  assert.deepEqual(forecast([], start, start), []);
  const rows = ['05', '06', '08'].map((m) => ({
    date: '2026-' + m + '-01',
    amount: 10,
    type: 'expense',
    category: 'Rent',
  }));
  assert.equal(backtest(rows, start, start + 3)[0].actual, 0);
  const changed = rows.map((r) => ({ ...r }));
  changed.at(-1).amount = 99999;
  assert.equal(
    backtest(changed, start, start + 3).at(-1).linear_regression,
    backtest(rows, start, start + 3).at(-1).linear_regression,
  );
});
