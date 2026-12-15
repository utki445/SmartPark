"""
Smart Park — Parse docs/latex/main.tex into a list of document blocks (JSON).

The LaTeX manuscript is the single source of the paper. This parser reads the
subset of LaTeX that manuscript uses and emits blocks that
scripts/build_report_docx.js renders as the Word version, so the two versions
cannot drift apart.

Handled: title and authors, abstract, numbered and starred sections down to
\\subsubsection, \\paragraph, itemize/enumerate, tables (tabular/tabularx with
booktabs rules), figures, numbered equations, \\cite (numbered by \\bibitem
order), \\ref and \\eqref (resolved in a first pass), thebibliography, and
inline maths converted to Unicode text with sub/superscripts.

Anything outside that subset raises an error instead of being dropped
silently, so a construct added to the LaTeX later cannot vanish from the
Word file unnoticed.

Usage:
    python scripts/latex_to_blocks.py docs/latex/main.tex build/paper_blocks.json
"""

import json
import re
import sys
from pathlib import Path

# ── inline maths → runs ───────────────────────────────────────────────

SYMBOLS = {
    "kappa": "κ", "theta": "θ", "sigma": "σ", "alpha": "α", "beta": "β", "delta": "δ",
    "pi": "π", "mu": "μ", "lambda": "λ", "Sigma": "Σ", "sum": "Σ",
    "cap": "∩", "cup": "∪", "lor": "∨", "land": "∧", "ge": "≥", "geq": "≥", "le": "≤",
    "leq": "≤", "times": "×", "cdot": "·", "rightarrow": "→", "to": "→", "infty": "∞",
    "circ": "°", "pm": "±", "neq": "≠", "approx": "≈", "top": "T",
    "log": "log", "max": "max", "min": "min", "exp": "exp", "arctan": "arctan",
    "sin": "sin", "cos": "cos", "tan": "tan", "arg": "arg", "argmax": "argmax",
    "argmin": "argmin", "det": "det", "dim": "dim",
    "qquad": "    ", "quad": "  ", ",": "\u2009", " ": " ", ";": " ", "!": "",
    "{": "{", "}": "}", "%": "%", "_": "_", "|": "‖",
    "left": "", "right": "", "Big": "", "big": "", "Bigg": "", "bigg": "",
}
HATS = {"hat": "\u0302", "tilde": "\u0303", "bar": "\u0304"}
FRACS = {("1", "2"): "½", ("1", "4"): "¼", ("3", "4"): "¾"}


class MathParser:
    def __init__(self, s):
        self.s, self.i = s, 0

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else ""

    def group(self):
        """Read one argument: {...} or a single token."""
        while self.peek() == " ":
            self.i += 1
        if self.peek() == "{":
            depth, j = 0, self.i
            while j < len(self.s):
                depth += {"{": 1, "}": -1}.get(self.s[j], 0)
                if depth == 0:
                    break
                j += 1
            inner = self.s[self.i + 1:j]
            self.i = j + 1
            return inner
        if self.peek() == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", self.s[self.i:])
            self.i += len(m.group(0))
            return m.group(0)
        ch = self.peek()
        self.i += 1
        return ch

    def parse(self, style=None):
        style = dict(style or {})
        runs = []
        while self.i < len(self.s):
            c = self.peek()
            if c == "\\":
                m = re.match(r"\\([A-Za-z]+|.)", self.s[self.i:])
                name = m.group(1)
                self.i += len(m.group(0))
                if name in ("frac", "tfrac", "dfrac"):
                    a, b = self.group(), self.group()
                    if (a.strip(), b.strip()) in FRACS:
                        runs.append(dict(t=FRACS[(a.strip(), b.strip())], **style))
                        continue
                    # Bracket a numerator/denominator only if it has a top-level
                    # + or -, ignoring signs inside sub/superscripts such as N_{-}.
                    top = lambda x: re.sub(r"[_^](\{[^}]*\}|.)", "", x)
                    wrap = lambda x: f"({x})" if re.search(r"[+\-]", top(x)) else x
                    runs += math_runs(wrap(a), style)
                    runs.append(dict(t=" / " if " " in a + b else "/", **style))
                    runs += math_runs(wrap(b), style)
                elif name in ("mathrm", "text", "operatorname", "textrm", "mbox"):
                    runs.append(dict(t=strip_braces(self.group()), **{**style, "i": False}))
                elif name == "mathbf":
                    runs += math_runs(self.group(), {**style, "b": True})
                elif name in HATS:
                    inner = math_runs(self.group(), style)
                    if inner:
                        inner[-1]["t"] += HATS[name]
                    runs += inner
                elif name in SYMBOLS:
                    sym = SYMBOLS[name]
                    if name == "top":
                        runs.append(dict(t="T", **{**style, "sup": True, "i": False}))
                    elif sym:
                        upright = len(sym) > 1 or not sym.isalpha()
                        runs.append(dict(t=sym, **{**style, "i": style.get("i", True) and not upright and name not in ("sum", "Sigma")}))
                else:
                    raise ValueError(f"unsupported maths command \\{name} in: {self.s}")
            elif c in "_^":
                self.i += 1
                key = "sub" if c == "_" else "sup"
                runs += math_runs(self.group(), {**style, key: True})
            elif c == "{":
                runs += math_runs(self.group(), style)
            elif c == "~":
                self.i += 1
                runs.append(dict(t=" ", **style))
            else:
                self.i += 1
                if c == "-":
                    c = "−"
                italic = c.isalpha() and style.get("i", True)
                runs.append(dict(t=c, **{**style, "i": italic}))
        return runs


def math_runs(s, style=None):
    return MathParser(s).parse(style or {"i": True})


# ── inline text → runs ────────────────────────────────────────────────

ACCENTS = {("'", "A"): "Á", ("'", "a"): "á", ("'", "c"): "ć", ("'", "e"): "é",
           ('"', "o"): "ö", ('"', "u"): "ü", ('"', "a"): "ä", ("'", "o"): "ó"}
TEXT_STYLES = {"textbf": {"b": True}, "emph": {"i": True}, "textit": {"i": True},
               "texttt": {"mono": True}, "attr": {"mono": True}, "url": {}}


def strip_braces(s):
    return re.sub(r"(?<!\\)[{}]", "", s)


class TextConverter:
    def __init__(self, labels, cites):
        self.labels, self.cites = labels, cites

    def runs(self, s, style=None):
        style = dict(style or {})
        out, i = [], 0
        buf = []

        def flush():
            if buf:
                out.append(dict(t="".join(buf), **style))
                buf.clear()

        while i < len(s):
            c = s[i]
            if c == "$":
                j = s.index("$", i + 1)
                flush()
                out += math_runs(s[i + 1:j], {**style, "i": True})
                i = j + 1
            elif c == "\\":
                m = re.match(r"\\([A-Za-z]+|.)", s[i:])
                name = m.group(1)
                i += len(m.group(0))
                if name in TEXT_STYLES or name in ("cite", "ref", "eqref", "label"):
                    arg, i = read_group(s, i)
                    if name == "label":
                        continue
                    flush()
                    if name in TEXT_STYLES:
                        out += self.runs(arg, {**style, **TEXT_STYLES[name]})
                    elif name == "cite":
                        nums = [self.cites[k.strip()] for k in arg.split(",")]
                        out.append(dict(t="[" + ", ".join(map(str, nums)) + "]", **style))
                    elif name == "ref":
                        out.append(dict(t=self.labels[arg], **style))
                    else:
                        out.append(dict(t="(" + self.labels[arg] + ")", **style))
                elif name in ("'", '"'):
                    letter, i = read_group(s, i)
                    buf.append(ACCENTS.get((name, strip_braces(letter)), strip_braces(letter)))
                elif name in ("%", "_", "&", "#", "{", "}", "$"):
                    buf.append(name)
                elif name == ",":
                    buf.append("\u2009")
                elif name in ("quad", "qquad"):
                    buf.append("    " if name == "qquad" else ", ")
                elif name in ("ldots", "dots"):
                    buf.append("\u2026")
                elif name in (" ", "\n"):
                    buf.append(" ")
                elif name in ("noindent", "medskip", "smallskip", "bigskip", "centering", "small",
                              "footnotesize", "par", "newline"):
                    pass
                elif name == "\\":
                    buf.append(" ")
                else:
                    raise ValueError(f"unsupported text command \\{name} near: {s[max(0, i - 40):i + 20]}")
            elif c == "~":
                buf.append("\u00a0"); i += 1
            elif s.startswith("---", i):
                buf.append("—"); i += 3
            elif s.startswith("--", i):
                buf.append("–"); i += 2
            elif s.startswith("``", i):
                buf.append("“"); i += 2
            elif s.startswith("''", i):
                buf.append("”"); i += 2
            elif c in "{}":
                i += 1
            elif c == "\n":
                buf.append(" "); i += 1
            else:
                buf.append(c); i += 1
        flush()
        # merge adjacent runs with identical style
        merged = []
        for r in out:
            if merged and {k: v for k, v in merged[-1].items() if k != "t"} == {k: v for k, v in r.items() if k != "t"}:
                merged[-1]["t"] += r["t"]
            else:
                merged.append(r)
        for r in merged:
            r["t"] = re.sub(r"[ \t]+", " ", r["t"])
        return merged


def read_group(s, i):
    """Read a {...} argument starting at s[i] (skipping spaces). Returns (inner, end)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s) or s[i] != "{":
        m = re.match(r"\\[A-Za-z]+|.", s[i:])
        return m.group(0), i + len(m.group(0))
    depth, j = 0, i
    while j < len(s):
        if s[j] == "\\":
            j += 2
            continue
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces near: " + s[i:i + 60])


# ── block structure ───────────────────────────────────────────────────

ENV_RE = re.compile(r"\\begin\{(\w+\*?)\}")


def find_end(s, env, start):
    """Index just after the \\end{env} matching a \\begin{env} that ends at `start`."""
    depth, i = 1, start
    pat = re.compile(r"\\(begin|end)\{" + re.escape(env) + r"\}")
    for m in pat.finditer(s, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.start(), m.end()
    raise ValueError(f"unclosed environment {env}")


def split_cells(row):
    cells, depth, cur, i = [], 0, [], 0
    while i < len(row):
        c = row[i]
        if c == "\\" and i + 1 < len(row):
            cur.append(row[i:i + 2]); i += 2; continue
        depth += {"{": 1, "}": -1}.get(c, 0)
        if c == "&" and depth == 0:
            cells.append("".join(cur)); cur = []
        else:
            cur.append(c)
        i += 1
    cells.append("".join(cur))
    return [c.strip() for c in cells]


def colspec_align(spec):
    spec = re.sub(r"@\{[^}]*\}", "", spec)
    spec = re.sub(r">\{[^}]*\}", "", spec)
    spec = re.sub(r"p\{[^}]*\}", "P", spec)
    return [{"l": "left", "c": "center", "r": "right"}.get(ch, "left") for ch in spec if ch in "lcrXLP"]


class Parser:
    def __init__(self, tex):
        self.tex = re.sub(r"(?<!\\)%[^\n]*", "", tex.replace("\r\n", "\n"))
        self.labels, self.cites = {}, {}

    def run(self):
        pre, rest = self.tex.split(r"\begin{document}", 1)
        body = rest.split(r"\end{document}", 1)[0]
        title = read_group(pre, pre.index(r"\title") + len(r"\title"))[0]
        author = read_group(pre, pre.index(r"\author") + len(r"\author"))[0]
        for n, k in enumerate(re.findall(r"\\bibitem\{([^}]+)\}", body), 1):
            self.cites[k] = n
        # pass 1 numbers labels; pass 2 emits blocks with resolved references
        self.walk(body, emit=False)
        self.conv = TextConverter(self.labels, self.cites)
        blocks = [dict(type="title", title=self.conv.runs(strip_cmd(title, "textbf")),
                       authors=[self.conv.runs(a) for a in re.split(r"\\\\(?:\[[^\]]*\])?", author)])]
        blocks += self.walk(body, emit=True)
        return blocks

    def walk(self, s, emit):
        self.counters = dict(sec=0, sub=0, subsub=0, table=0, figure=0, eq=0)
        blocks, paras, i = [], [], 0

        def flush_para():
            text = "".join(paras).strip()
            paras.clear()
            for chunk in re.split(r"\n\s*\n", text):
                if chunk.strip() and emit:
                    blocks.append(dict(type="para", runs=self.conv.runs(chunk.strip())))

        token = re.compile(r"\\((?:sub)*section\*?|paragraph|begin|maketitle|appendix|"
                           r"clearpage|addcontentsline|renewcommand)(?![A-Za-z])")
        while True:
            m = token.search(s, i)
            if not m:
                paras.append(s[i:]); break
            paras.append(s[i:m.start()])
            kind = m.group(1)
            j = m.end()
            if kind.startswith(("section", "subsection", "subsubsection")):
                flush_para()
                text, j = read_group(s, j)
                lab = re.match(r"\s*\\label\{([^}]+)\}", s[j:])
                star = kind.endswith("*")
                level = kind.rstrip("*").count("sub") + 1
                num = None
                if not star:
                    c = self.counters
                    if level == 1:
                        c["sec"] += 1; c["sub"] = c["subsub"] = 0; num = f"{c['sec']}"
                    elif level == 2:
                        c["sub"] += 1; c["subsub"] = 0; num = f"{c['sec']}.{c['sub']}"
                    else:
                        c["subsub"] += 1; num = f"{c['sec']}.{c['sub']}.{c['subsub']}"
                if lab:
                    self.labels[lab.group(1)] = num or ""
                    j += lab.end()
                if emit:
                    blocks.append(dict(type="heading", level=level, number=num, runs=self.conv.runs(text)))
            elif kind == "paragraph":
                flush_para()
                text, j = read_group(s, j)
                end = s.find("\n\n", j)
                end = len(s) if end < 0 else end
                if emit:
                    blocks.append(dict(type="para", lead=self.conv.runs(text), runs=self.conv.runs(s[j:end].strip())))
                j = end
            elif kind == "begin":
                env, j = read_group(s, j)
                inner_start = j
                if s[j:j + 1] == "[":
                    j = s.index("]", j) + 1
                if s[j:j + 1] == "{" and env in ("tabular", "tabularx", "thebibliography"):
                    pass
                end_start, end_end = find_end(s, env, inner_start)
                inner = s[j:end_start]
                flush_para()
                blocks += self.environment(env, inner, emit)
                j = end_end
            elif kind in ("maketitle", "appendix", "clearpage"):
                flush_para()
                if kind == "clearpage" and emit:
                    blocks.append(dict(type="pagebreak"))
            elif kind in ("addcontentsline", "renewcommand"):
                _, j = read_group(s, j)
                _, j = read_group(s, j)
                if kind == "addcontentsline":
                    _, j = read_group(s, j)
            i = j
        flush_para()
        return blocks

    def environment(self, env, inner, emit):
        c = self.counters
        if env == "abstract":
            out = [dict(type="heading", level=1, number=None, runs=[dict(t="Abstract")])] if emit else []
            for chunk in re.split(r"\n\s*\n", inner.strip()):
                if chunk.strip() and emit:
                    kw = re.match(r"\s*(?:\\medskip)?\s*(?:\\noindent)?\s*\\textbf\{([^}]*)\}(.*)", chunk, re.S)
                    if kw:
                        out.append(dict(type="para", lead=self.conv.runs(kw.group(1)), runs=self.conv.runs(kw.group(2).strip())))
                    else:
                        out.append(dict(type="para", runs=self.conv.runs(chunk.strip())))
            return out
        if env in ("itemize", "enumerate"):
            items = [x.strip() for x in re.split(r"\\item\b", inner)[1:]]
            return [dict(type="list", ordered=env == "enumerate", items=[self.conv.runs(x) for x in items])] if emit else []
        if env == "equation":
            c["eq"] += 1
            lab = re.search(r"\\label\{([^}]+)\}", inner)
            if lab:
                self.labels[lab.group(1)] = str(c["eq"])
            expr = re.sub(r"\\label\{[^}]+\}", "", inner).strip()
            return [dict(type="equation", number=c["eq"], runs=math_runs(expr))] if emit else []
        if env in ("table", "figure"):
            c[env] += 1
            lab = re.search(r"\\label\{([^}]+)\}", inner)
            if lab:
                self.labels[lab.group(1)] = str(c[env])
            if not emit:
                return []
            cap_at = inner.index(r"\caption") + len(r"\caption")
            caption = read_group(inner, cap_at)[0]
            prefix = "Table" if env == "table" else "Fig."
            cap_runs = [dict(t=f"{prefix} {c[env]}. ")] + self.conv.runs(caption)
            if env == "figure":
                g = re.search(r"\\includegraphics\[width=([\d.]+)\\textwidth\]\{([^}]+)\}", inner)
                return [dict(type="figure", file=g.group(2), width=float(g.group(1)), caption=cap_runs)]
            size = "footnotesize" if r"\footnotesize" in inner else "small"
            t = re.search(r"\\begin\{(tabularx?)\}", inner)
            k = t.end()
            if t.group(1) == "tabularx":
                _, k = read_group(inner, k)
            spec, k = read_group(inner, k)
            body = inner[k:inner.index(r"\end{" + t.group(1) + "}")]
            body = re.sub(r"\\(toprule|midrule|bottomrule)", "", body)
            rows = [split_cells(r) for r in re.split(r"\\\\", body) if r.strip()]
            align = colspec_align(spec)
            if any(len(r) != len(align) for r in rows):
                raise ValueError(f"table {c['table']}: row width does not match column spec {spec}")
            return [dict(type="table", caption=cap_runs, size=size, align=align,
                         rows=[[self.conv.runs(x) for x in r] for r in rows])]
        if env == "thebibliography":
            items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\Z)", inner, re.S)
            body = [dict(type="heading", level=1, number=None, runs=[dict(t="References")])] if emit else []
            if emit:
                body.append(dict(type="refs", items=[self.conv.runs(re.sub(r"^\{\d+\}\\small\s*", "", t.strip()))
                                                      for _, t in items]))
            return body
        raise ValueError(f"unsupported environment {env}")


def strip_cmd(s, cmd):
    m = re.fullmatch(r"\s*\\" + cmd + r"\{(.*)\}\s*", s, re.S)
    return m.group(1) if m else s


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    blocks = Parser(Path(src).read_text(encoding="utf-8")).run()
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text(json.dumps(blocks, ensure_ascii=False, indent=1), encoding="utf-8")
    kinds = {}
    for b in blocks:
        kinds[b["type"]] = kinds.get(b["type"], 0) + 1
    print("wrote", dst, kinds)
