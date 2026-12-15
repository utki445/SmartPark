/*
 * Builds docs/SmartPark_Research_Report.docx from the LaTeX manuscript.
 *
 * docs/latex/main.tex is the single source of the paper. This script runs
 * scripts/latex_to_blocks.py to parse it into document blocks, then renders
 * those blocks as a single-column Word document, so the Word and LaTeX
 * versions cannot drift apart. Edit the LaTeX, then rebuild:
 *
 *   node scripts/build_report_docx.js
 *
 * Figures are read from docs/figures (written by scripts/make_report_figures.py).
 */
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType,
  Table, TableRow, TableCell, WidthType, ShadingType, ImageRun, PageBreak,
  Footer, PageNumber, LevelFormat,
} = require('docx');

const ROOT = path.resolve(__dirname, '..');
const TEX = path.join(ROOT, 'docs', 'latex', 'main.tex');
const BLOCKS = path.join(ROOT, 'build', 'paper_blocks.json');
const OUT = path.join(ROOT, 'docs', 'SmartPark_Research_Report.docx');
const FONT = 'Times New Roman';
const MATH_FONT = 'Cambria Math';
const W = 9638;                       // usable width, DXA (A4, 2 cm side margins)
const W_PX = 643;                     // the same width in pixels at 96 dpi

execFileSync(process.env.PYTHON || 'python', [path.join(__dirname, 'latex_to_blocks.py'), TEX, BLOCKS],
  { stdio: 'inherit' });
const blocks = JSON.parse(fs.readFileSync(BLOCKS, 'utf8'));

// ── run rendering ─────────────────────────────────────────────────────
function textRuns(runs, base = {}) {
  return runs.map(r => new TextRun({
    text: r.t,
    font: r.mono ? 'Consolas' : (base.math ? MATH_FONT : FONT),
    size: r.mono ? Math.round((base.size || 22) * 0.9) : (base.size || 22),
    bold: r.b || base.bold,
    italics: r.i || base.italics,
    subScript: r.sub,
    superScript: r.sup,
  }));
}

const para = (runs, o = {}) => new Paragraph({
  alignment: o.align || AlignmentType.JUSTIFIED,
  spacing: { before: o.before || 0, after: o.after == null ? 120 : o.after, line: 276 },
  keepNext: o.keepNext,
  children: [
    ...(o.lead ? textRuns(o.lead, { bold: true, size: o.size }).concat([new TextRun({ text: ' ', font: FONT })]) : []),
    ...textRuns(runs, { size: o.size, italics: o.italics, bold: o.bold }),
  ],
});

function heading(b) {
  const size = { 1: 28, 2: 24, 3: 22 }[b.level];
  const label = b.number ? `${b.number}${b.level === 1 ? '.' : ''}  ` : '';
  const caps = b.level === 1;
  return new Paragraph({
    heading: [null, HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3][b.level],
    keepNext: true,
    spacing: { before: b.level === 1 ? 320 : 220, after: 120 },
    children: [new TextRun({ text: label, font: FONT, size, bold: true, color: '000000' }),
      ...b.runs.map(r => new TextRun({ text: caps && !r.mono ? r.t.toUpperCase() : r.t,
        font: r.mono ? 'Consolas' : FONT, size, bold: true, italics: b.level === 3, color: '000000' }))],
  });
}

function pngSize(file) {
  const buf = fs.readFileSync(file);
  return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20), buf };
}

function figure(b) {
  const { w, h, buf } = pngSize(path.join(ROOT, 'docs', 'figures', b.file));
  const width = Math.round(W_PX * b.width);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 40 },
      children: [new ImageRun({ data: buf, type: 'png', transformation: { width, height: Math.round(width * h / w) } })] }),
    para(b.caption, { align: AlignmentType.CENTER, size: 20, italics: true, after: 200 }),
  ];
}

function table(b) {
  const size = b.size === 'footnotesize' ? 17 : 19;
  const n = b.align.length;
  // Column widths from content length, clamped so short columns stay narrow.
  const text = (rs) => rs.map(r => r.t).join('');
  const len = Array.from({ length: n }, (_, c) => Math.max(...b.rows.map(r => text(r[c]).length)));
  const wt = len.map(l => Math.min(Math.max(l, 5), 70));
  const tot = wt.reduce((a, x) => a + x, 0);
  const cols = wt.map(x => Math.round(x * W / tot));
  const align = { left: AlignmentType.LEFT, center: AlignmentType.CENTER, right: AlignmentType.RIGHT };
  return [
    para(b.caption, { align: AlignmentType.CENTER, size: 20, bold: true, before: 160, after: 80, keepNext: true }),
    new Table({
      width: { size: W, type: WidthType.DXA },
      columnWidths: cols,
      rows: b.rows.map((row, ri) => new TableRow({
        tableHeader: ri === 0,
        cantSplit: true,
        children: row.map((cell, ci) => new TableCell({
          width: { size: cols[ci], type: WidthType.DXA },
          shading: ri === 0 ? { type: ShadingType.CLEAR, fill: 'D9E2F3' } : undefined,
          margins: { top: 50, bottom: 50, left: 80, right: 80 },
          children: [new Paragraph({
            alignment: ri === 0 ? AlignmentType.LEFT : align[b.align[ci]],
            spacing: { after: 0, line: 240 },
            children: textRuns(cell, { size, bold: ri === 0 }),
          })],
        })),
      })),
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

const equation = (b) => new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 80, after: 120 },
  children: [...textRuns(b.runs, { math: true }), new TextRun({ text: `        (${b.number})`, font: FONT, size: 22 })],
});

let listCount = 0;
const listRefs = [];
function list(b) {
  const ref = b.ordered ? `num${listCount++}` : 'bullets';
  if (b.ordered) listRefs.push(ref);
  return b.items.map(it => new Paragraph({
    numbering: { reference: ref, level: 0 },
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 80, line: 276 },
    children: textRuns(it),
  }));
}

function title(b) {
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: textRuns(b.title, { size: 32, bold: true }) }),
    ...b.authors.map((a, k) => para(a, { align: AlignmentType.CENTER, after: k === b.authors.length - 1 ? 300 : 40, italics: k > 0 })),
  ];
}

const refs = (b) => b.items.map((it, k) => new Paragraph({
  alignment: AlignmentType.LEFT,
  spacing: { after: 100, line: 260 },
  indent: { left: 480, hanging: 480 },
  children: [new TextRun({ text: `[${k + 1}]\t`, font: FONT, size: 20 }), ...textRuns(it, { size: 20 })],
}));

// ── assemble ──────────────────────────────────────────────────────────
const body = [];
for (const b of blocks) {
  switch (b.type) {
    case 'title': body.push(...title(b)); break;
    case 'heading': body.push(heading(b)); break;
    case 'para': body.push(para(b.runs, { lead: b.lead })); break;
    case 'list': body.push(...list(b)); break;
    case 'table': body.push(...table(b)); break;
    case 'figure': body.push(...figure(b)); break;
    case 'equation': body.push(equation(b)); break;
    case 'refs': body.push(...refs(b)); break;
    case 'pagebreak': body.push(new Paragraph({ children: [new PageBreak()] })); break;
    default: throw new Error('unknown block type ' + b.type);
  }
}

const doc = new Document({
  creator: 'Smart Park Project Team',
  title: 'Per-Vehicle Two-Wheeler Parking Compliance from Instance and Neighbourhood Geometry',
  styles: { default: { document: { run: { font: FONT, size: 22 } } } },
  numbering: {
    config: [
      { reference: 'bullets', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] },
      ...listRefs.map(reference => ({ reference, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.',
        alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 340 } } } }] })),
    ],
  },
  sections: [{
    properties: { page: { margin: { top: 1418, bottom: 1418, left: 1134, right: 1134 } } },  // 2.5 cm, 2 cm
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log('wrote', OUT, (buf.length / 1024).toFixed(0) + ' KB');
});
