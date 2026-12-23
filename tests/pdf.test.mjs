import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { previewPDF } from '../dist/pdf.mjs';

const data = JSON.parse(readFileSync(new URL('../dist/model.json', import.meta.url)));

test('read a two-page bank statement without importing balances', async () => {
  const bytes = readFileSync(new URL('../dist/assets/example-statement.pdf', import.meta.url));
  const { valid, errors } = await previewPDF(new Uint8Array(bytes), data);
  assert.deepEqual(errors, []);
  assert.deepEqual(
    valid.map((r) => [r.date, r.type, r.amount]),
    [
      ['2026-10-01', 'income', 120000],
      ['2026-10-02', 'expense', 380.25],
      ['2026-10-03', 'expense', 199],
      ['2026-10-04', 'expense', 1000.5],
      ['2026-10-05', 'income', 2000],
    ],
  );
  assert.equal(valid[2].category, 'Entertainment');
  assert.equal(valid[3].description, 'Grocery store');
});

test('honour explicit directions and flag ambiguous rows and unreadable pages', async () => {
  const bytes = readFileSync(new URL('./fixtures/amounts.pdf', import.meta.url));
  const { valid, errors } = await previewPDF(new Uint8Array(bytes), data);
  assert.deepEqual(
    valid.map((r) => [r.amount, r.type]),
    [
      [560.75, 'expense'],
      [1350, 'income'],
      [51.25, 'expense'],
      [500, 'income'],
    ],
  );
  assert.equal(errors.length, 3);
  assert.match(errors[0], /direction/);
  assert.match(errors[1], /date/);
  assert.match(errors[2], /Page 2/);
});

test('read minus-signed debits, unsigned credits and wrapped descriptions', async () => {
  const bytes = readFileSync(new URL('./fixtures/signed-statement.pdf', import.meta.url));
  const { valid, errors } = await previewPDF(new Uint8Array(bytes), data);
  assert.deepEqual(errors, []);
  assert.deepEqual(
    valid.map((r) => [r.date, r.type, r.amount]),
    [
      ['2026-12-01', 'income', 0.25],
      ['2026-12-01', 'income', 1500],
      ['2026-12-02', 'expense', 420.5],
      ['2026-12-03', 'expense', 1000],
      ['2026-12-04', 'expense', 215],
      ['2026-12-05', 'income', 99],
    ],
  );
  // Fixed-width wrapping joins without a space.
  assert.equal(valid[2].description, 'UPI-Debit-444455556666-Swiggy-YESB0YESBANK-swiggy@ybl-Food order');
  assert.deepEqual(
    valid.map((r) => r.category),
    ['Other Income', 'Other Income', 'Food & Dining', 'Transfers', 'Transport', 'Other Income'],
  );
});

test('unreadable files do not yield transactions', async () => {
  await assert.rejects(previewPDF(new Uint8Array([1, 2, 3]), data), /Could not open/);
});
