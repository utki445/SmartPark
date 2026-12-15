/*
 * Renders a plain Markdown document to .docx, for documents that are kept in
 * the repository as Markdown but shared as Word files.
 *
 * Supports what the project's documents use: #/##/### headings, paragraphs,
 * **bold**, `code`, "-" bullets, "1." numbered lists, pipe tables, ">" quote
 * blocks (rendered as an indented letter) and ``` code blocks.
 *
 * Usage:  node scripts/md_to_docx.js <input.md> <output.docx>
 */
const fs = require('fs');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, Footer, PageNumber,
  LevelFormat,
} = require('docx');

const FONT = 'Calibri';
const MONO = 'Consolas';
const W = 9638;                       // A4 with 2 cm side margins, DXA

function runs(text, base = {}) {
  // Split on **bold** and `code`; everything else is plain.
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0; let m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: 21, ...base }));
    const tok = m[0];
    if (tok.startsWith('**')) out.push(new TextRun({ text: tok.slice(2, -2), font: FONT, size: 21, bold: true, ...base }));
    else out.push(new TextRun({ text: tok.slice(1, -1), font: MONO, size: 19, ...base }));
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: 21, ...base }));
  return out;
}

const para = (text, o = {}) => new Paragraph({
  spacing: { after: o.after ?? 100, line: 276 },
  indent: o.indent,
  alignment: o.align,
  children: runs(text, o.run),
});

function heading(level, text) {
  const size = [0, 34, 27, 23][level];
  return new Paragraph({
    heading: [null, HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][level],
    spacing: { before: level === 1 ? 0 : 260, after: 120 },
    keepNext: true,
    children: [new TextRun({ text, font: FONT, size, bold: true, color: level === 1 ? '1F3864' : '2E5597' })],
  });
}

function table(rows) {
  const n = rows[0].length;
  // Width by content length, clamped, so short columns stay narrow.
  const len = Array.from({ length: n }, (_, c) => Math.max(...rows.map(r => (r[c] || '').length)));
  const w = len.map(l => Math.min(Math.max(l, 6), 60));
  const tot = w.reduce((a, b) => a + b, 0);
  const cols = w.map(x => Math.round(x * W / tot));
  return new Table({
    width: { size: W, type: WidthType.DXA },
    columnWidths: cols,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0,
      cantSplit: true,
      children: r.map((c, ci) => new TableCell({
        width: { size: cols[ci], type: WidthType.DXA },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: 'D9E2F3' } : undefined,
        margins: { top: 50, bottom: 50, left: 90, right: 90 },
        children: [new Paragraph({ spacing: { after: 0 }, children: runs(c, ri === 0 ? { bold: true } : {}) })],
      })),
    })),
  });
}

function convert(md) {
  const lines = md.replace(/\r/g, '').split('\n');
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (!l.trim()) { i++; continue; }
    let m;
    if ((m = /^(#{1,3})\s+(.*)$/.exec(l))) { out.push(heading(m[1].length, m[2])); i++; continue; }
    if (l.startsWith('```')) {
      i++;
      while (i < lines.length && !lines[i].startsWith('```')) {
        out.push(new Paragraph({ spacing: { after: 0 }, shading: { type: ShadingType.CLEAR, fill: 'F2F2F2' },
          children: [new TextRun({ text: lines[i] || ' ', font: MONO, size: 17 })] }));
        i++;
      }
      i++; out.push(new Paragraph({ spacing: { after: 120 }, children: [] })); continue;
    }
    if (l.startsWith('|')) {
      const rows = [];
      while (i < lines.length && lines[i].startsWith('|')) {
        const cells = lines[i].trim().replace(/^\||\|$/g, '').split('|').map(s => s.trim());
        if (!cells.every(c => /^:?-{3,}:?$/.test(c))) rows.push(cells);
        i++;
      }
      out.push(table(rows)); out.push(new Paragraph({ spacing: { after: 120 }, children: [] })); continue;
    }
    if (l.startsWith('>')) {
      while (i < lines.length && lines[i].startsWith('>')) {
        const t = lines[i].replace(/^>\s?/, '');
        out.push(t ? para(t, { indent: { left: 567 }, after: 60 }) : new Paragraph({ spacing: { after: 60 }, children: [] }));
        i++;
      }
      continue;
    }
    if (/^\s*-\s+/.test(l)) {
      while (i < lines.length && /^\s*-\s+/.test(lines[i])) {
        out.push(new Paragraph({ numbering: { reference: 'bullets', level: 0 }, spacing: { after: 60, line: 276 },
          children: runs(lines[i].replace(/^\s*-\s+/, '')) }));
        i++;
      }
      continue;
    }
    if (/^\d+\.\s+/.test(l)) {
      const ref = 'num' + i;           // restart numbering for each list
      numberedRefs.push(ref);
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) {
        out.push(new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 60, line: 276 },
          children: runs(lines[i].replace(/^\d+\.\s+/, '')) }));
        i++;
      }
      continue;
    }
    // Paragraph: join consecutive non-blank, non-structural lines.
    // A line ending in two spaces, or a **Label:** line, keeps its own line.
    const buf = [l];
    i++;
    while (i < lines.length && lines[i].trim() && !/^(#|\||>|```|\s*-\s|\d+\.\s)/.test(lines[i])) {
      buf.push(lines[i]); i++;
    }
    const lineBroken = buf.length > 1 && buf.every(b => /^\*\*[^*]+:\*\*/.test(b));
    if (lineBroken) buf.forEach(b => out.push(para(b, { after: 20 })));
    else out.push(para(buf.join(' ')));
  }
  return out;
}

const numberedRefs = [];
const [, , src, dst] = process.argv;
if (!src || !dst) { console.error('usage: node scripts/md_to_docx.js <input.md> <output.docx>'); process.exit(1); }
const children = convert(fs.readFileSync(src, 'utf8'));

const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 21 } } } },
  numbering: {
    config: [
      { reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] },
      ...numberedRefs.map(reference => ({ reference, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.',
        alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] })),
    ],
  },
  sections: [{
    properties: { page: { margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(dst, b); console.log('wrote', dst, (b.length / 1024).toFixed(0) + ' KB'); });
