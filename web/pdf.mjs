import { validate } from './ledger.mjs';

const DATE = /^(?:\d{4}-\d\d-\d\d|\d{1,2}[-/. ](?:\d{1,2}|[a-z]{3})[-/. ]['’]?\d{2,4})(?=\s|$)/i;
// The sign may come before or after the currency: -₹360 and ₹-360.
const NUMBER =
  /^([+-]?)(?:₹|INR|Rs\.?)?([+-]?(?:\d+|\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?)$/i;
const KIND = /^(dr|cr|debit|credit|income|expense)\.?$/i;
const RANGE = /^(?:[-–—]|to)\s+/i;
const REFERENCE = /^\d{10,}$/;
const months = 'jan feb mar apr may jun jul aug sep oct nov dec'.split(' ');

function isoDate(value) {
  if (/^\d{4}-/.test(value)) return value;
  let [d, m, y] = value.toLowerCase().replace(/['’]/g, '').split(/[-/. ]/);
  if (!/^\d+$/.test(m)) m = String(months.indexOf(m) + 1);
  return [y.length === 2 ? '20' + y : y, m.padStart(2, '0'), d.padStart(2, '0')].join('-');
}

// Group text by baseline before looking at column positions. A PDF can store
// an entire column before the next one, or put several cells in a single run.
function linesOf(items) {
  const words = [];
  for (const item of items) {
    if (!item.str?.trim()) continue;
    const [, , , , x, y] = item.transform;
    for (const match of item.str.matchAll(/\S+/g)) {
      words.push({
        text: match[0],
        y,
        x: x + (item.width * (match.index + match[0].length / 2)) / item.str.length,
        right: x + (item.width * (match.index + match[0].length)) / item.str.length,
      });
    }
  }
  const lines = [];
  for (const word of words.sort((a, b) => b.y - a.y)) {
    if (!lines.length || lines.at(-1)[0].y - word.y > 3) lines.push([]);
    lines.at(-1).push(word);
  }
  return lines.map((line) => line.sort((a, b) => a.x - b.x));
}

function columns(line) {
  const find = (re) => line.find((w) => re.test(w.text))?.x;
  if (find(/^date$/i) == null) return null;
  const debit = find(/^(debits?|withdrawals?|paid-out|dr)\b/i);
  const credit = find(/^(credits?|deposits?|paid-in|cr)\b/i);
  const balance = find(/^(balance|bal)\b/i);
  const amount = find(/^(amount|amt)\b/i);
  const type = find(/^(type|dr\/cr|cr\/dr)$/i);
  if (debit != null && credit != null && type == null) return { debit, credit, balance };
  if (amount != null) return { amount, balance, type };
  return {};
}

function parseRow(line, date, header, data) {
  let cells = line.slice(date.split(' ').length);
  const values = cells.map((w) => w.text);
  if (
    /^(?:(?:opening|closing|starting|ending)\s+(?:balance|bal)|brought forward|carried forward)\b/i.test(
      values.join(' '),
    )
  )
    return null;
  const tokens = cells.filter((w) => !/^(?:₹|INR|Rs\.?|[-–—]+)$/i.test(w.text));
  const price = (w) => {
    const match = w?.text.match(NUMBER);
    return match ? (match[1] + match[2]).replaceAll(',', '') : undefined;
  };
  let amount,
    type,
    sign = null,
    category = '',
    stop;
  if (header.debit != null) {
    // A balance is never a payment. Use the closest column heading, not
    // the rightmost number. Ignore zero placeholders in unused columns.
    const names = ['debit', 'credit', 'balance'].filter((k) => header[k] != null);
    const boundary = Math.min(header.credit, header.debit) - Math.abs(header.credit - header.debit) * 0.43;
    const payments = [];
    for (const word of tokens) {
      if (word.x < boundary) continue;
      const key = names.reduce((a, b) =>
        Math.abs(word.x - header[a]) < Math.abs(word.x - header[b]) ? a : b,
      );
      if (key === 'balance') continue;
      const value = price(word);
      if (value == null) throw Error('Unreadable debit or credit');
      stop ??= word;
      if (Number(value) !== 0) payments.push([value, key]);
    }
    if (payments.length !== 1) throw Error('Expected one debit or credit');
    [amount, type] = payments[0];
  } else {
    if (header.balance != null && header.amount != null) {
      const edge = (header.balance + Math.max(header.amount, header.type ?? 0)) / 2;
      while (tokens.length && tokens.at(-1).x > edge) tokens.pop();
    }
    // Prefer explicit direction. A plain unsigned amount is ambiguous.
    for (let i = tokens.length - 1; i >= 1; i--) {
      const w = tokens[i];
      const attached = w.text.match(/^(.+?)(dr|cr)\.?$/i);
      if (attached && price({ text: attached[1] }) != null) {
        amount = price({ text: attached[1] });
        type = attached[2];
        stop = w;
        break;
      }
      if (KIND.test(w.text)) {
        const before = price(tokens[i - 1]),
          after = price(tokens[i + 1]);
        if (before == null && after == null) continue;
        const typeFirst = header.type != null && header.type < header.amount;
        const useAfter = after != null && (before == null || typeFirst);
        type = w.text.replace('.', '');
        amount = useAfter ? after : before;
        stop = useAfter ? w : tokens[i - 1];
        const tail = tokens
          .slice(i + (useAfter ? 2 : 1))
          .map((t) => t.text)
          .join(' ');
        if (data.classifier.labels.some((c) => c.toLowerCase() === tail.toLowerCase())) category = tail;
        break;
      }
    }
    if (!type) {
      // Signed amounts carry their direction. An unsigned one is decided
      // later from the rest of the statement (see resolve).
      stop = tokens.at(-1);
      amount = price(stop);
      if (!amount) throw Error('Missing debit or credit direction');
      sign = /^[+-]/.test(amount) ? amount[0] : '';
      type = { '-': 'expense', '+': 'income' }[sign] ?? 'unsigned';
    }
  }
  const words = cells.slice(0, cells.indexOf(stop)).filter((w) => !REFERENCE.test(w.text));
  const description = words
    .map((w) => w.text)
    .join(' ')
    .replace(/\s+(?:₹|INR|Rs\.?|[-–—]+)$/i, '')
    .trim();
  return {
    row: { date: isoDate(date), description, type, amount, category },
    sign,
    limit: stop.x,
    right: Math.max(0, ...words.map((w) => w.right)),
    pieces: [],
  };
}

// Many statements mark only debits with a minus sign. If this one has
// minus signs and never a plus, an unsigned amount is a credit. Otherwise
// it stays ambiguous and is reported instead of guessed.
// A page without transactions is reported when it has no text (a scan) or
// sits between pages with transactions. Cover and summary pages are not.
// Wrapped descriptions: when every wrapped line ends at the same width, the
// statement cuts text mid-word ("Pho" / "nePe"), so the pieces join without
// a space. Ragged line ends mean wrapping between words.
function resolve(entries, data) {
  const edges = entries.flatMap((e) => e.pieces?.map((p) => p.after) ?? []);
  const widest = Math.max(...edges);
  const glue =
    edges.length >= 3 && edges.filter((e) => widest - e <= 6).length >= 0.8 * edges.length ? '' : ' ';
  const signs = new Set(entries.map((e) => e.sign));
  const unsignedIsCredit = signs.has('-') && !signs.has('+');
  const pages = entries.filter((e) => e.row).map((e) => e.page);
  const first = Math.min(...pages),
    last = Math.max(...pages);
  const valid = [],
    errors = [];
  for (const { row, where, error, page, blank, pieces } of entries) {
    try {
      if (blank === 'text' && (page < first || page > last)) continue;
      if (blank === 'text') throw Error(`Page ${page} · No readable transactions`);
      if (blank === 'none') throw Error(`Page ${page} · No text found. Scanned pages need OCR`);
      if (error) throw Error(error);
      for (const piece of pieces) row.description += glue + piece.text;
      if (row.type === 'unsigned') {
        if (!unsignedIsCredit) throw Error('Missing debit or credit direction');
        row.type = 'income';
      }
      valid.push(validate(row, data));
    } catch (err) {
      errors.push(where ? `${where} · ${err.message}` : err.message);
    }
  }
  return { valid, errors };
}

export async function previewPDF(bytes, data, password = '') {
  const pdf = await import('./assets/pdfjs/pdf.min.mjs');
  pdf.GlobalWorkerOptions.workerSrc = new URL('./assets/pdfjs/pdf.worker.min.mjs', import.meta.url).href;
  const task = pdf.getDocument({
    data: bytes,
    password,
    isEvalSupported: false,
    disableFontFace: true,
    useSystemFonts: true,
    useWasm: false,
    verbosity: 0,
  });
  const entries = [];
  try {
    const doc = await task.promise;
    if (doc.numPages > 100) throw new RangeError('Choose a statement with at most 100 pages.');
    let header = {};
    for (let p = 1; p <= doc.numPages; p++) {
      const page = await doc.getPage(p);
      const lines = linesOf((await page.getTextContent()).items);
      const count = entries.length;
      // The transaction whose description may wrap onto the next lines.
      let last = null;
      for (const [i, line] of lines.entries()) {
        const text = line.map((w) => w.text).join(' ');
        const date = text.match(DATE)?.[0];
        const rest = date ? text.slice(date.length).trim() : '';
        if (!date) {
          const heading = columns(line);
          const wrapped =
            !heading &&
            last &&
            last.y - line[0].y <= 14 &&
            last.lines < 3 &&
            line.every((w) => w.x < last.limit);
          if (wrapped) {
            const words = line.filter((w) => !REFERENCE.test(w.text));
            last.pieces.push({ text: words.map((w) => w.text).join(' '), after: last.right });
            last.right = Math.max(...words.map((w) => w.right));
            last.y = line[0].y;
            last.lines++;
          } else last = null;
          header = heading ?? header;
          continue;
        }
        last = null;
        // A period such as "01 Dec '26 - 22 Dec '26" is not a transaction.
        if (RANGE.test(rest) && DATE.test(rest.replace(RANGE, ''))) continue;
        const where = `Page ${p}, line ${i + 1}`;
        try {
          const parsed = parseRow(line, date, header, data);
          if (!parsed) continue;
          entries.push({ ...parsed, where, page: p });
          last = { ...parsed, y: line[0].y, lines: 0 };
        } catch (err) {
          entries.push({ where, error: err.message, page: p });
        }
      }
      if (count === entries.length) entries.push({ page: p, blank: lines.length ? 'text' : 'none' });
      page.cleanup();
    }
  } catch (err) {
    if (err.name === 'PasswordException') throw Error('Enter the correct PDF password and try again.');
    if (err instanceof RangeError) throw err;
    throw Error('Could not open this PDF. Try a fresh copy or use CSV.');
  } finally {
    await task.destroy();
  }
  const { valid, errors } = resolve(entries, data);
  if (!valid.length)
    throw Error(
      'No readable transactions found. Use a text-based statement with dates and debit/credit amounts, or import CSV. Scans need OCR. ' +
        errors.slice(0, 2).join(' '),
    );
  return { valid, errors };
}
