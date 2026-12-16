#!/usr/bin/env python3
"""Show what changed in the handbook, rendered, as one HTML page.

Compares a git revision with the working tree (uncommitted and untracked files
included), or two revisions. For every changed Markdown page it renders the
page block by block: added text is green, removed text is red and struck
through, and unchanged blocks fold away. A sidebar lists the changed pages and,
under each, the sections that changed.

Usage (from the repository root, with the docs environment):
  .venv-docs/bin/python scripts/handbook_diff.py              # HEAD vs working tree
  .venv-docs/bin/python scripts/handbook_diff.py origin/main  # a rev vs working tree
  .venv-docs/bin/python scripts/handbook_diff.py A..B         # two revisions
  options: -o OUT.html (default handbook-diff.html), --open
"""
import argparse
import difflib
import html
import re
import subprocess
import sys
import webbrowser
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
PAGES = re.compile(r"^(handbook/.*\.md|examples/.*\.md|skills/.*\.md|README\.md|AUDIT\.md|suite/.*\.md)$")
SKIP = re.compile(r"^handbook/skills/")          # a build copy of skills/
MD_EXT = ["admonition", "attr_list", "md_in_html", "tables", "footnotes", "def_list",
          "pymdownx.details", "pymdownx.superfences", "pymdownx.betterem", "pymdownx.tabbed"]


# ----------------------------------------------------------------------------- git
def git(*args, check=True):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(r.stderr.strip())
    return r.stdout


def changed_files(old, new):
    """[(status, path)] for files that differ. new=None means the working tree."""
    if new is None:
        out = git("diff", "--name-status", "-M", old)
        untracked = git("ls-files", "--others", "--exclude-standard").split()
    else:
        out = git("diff", "--name-status", "-M", old, new)
        untracked = []
    files = []
    for line in out.splitlines():
        parts = line.split("\t")
        st = parts[0][0]
        files.append((st, parts[-1], parts[1] if st == "R" else parts[-1]))
    files += [("A", p, p) for p in untracked]
    return files


def read(rev, path):
    if rev is None:
        p = ROOT / path
        return p.read_text(encoding="utf-8") if p.exists() else ""
    r = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


# ----------------------------------------------------------------------------- blocks
def blocks(text):
    """Split Markdown into blocks: paragraphs, list items' runs, tables, fenced code,
    admonitions with their indented body, and raw <figure>/<div> HTML."""
    out, cur, lines, i = [], [], text.splitlines(), 0
    def flush():
        if cur:
            out.append("\n".join(cur))
            cur.clear()
    while i < len(lines):
        ln = lines[i]
        fence = re.match(r"^\s*(```+|~~~+)", ln)
        if fence:
            flush()
            mark = fence.group(1)
            cur.append(ln)
            i += 1
            while i < len(lines):
                cur.append(lines[i])
                if lines[i].strip().startswith(mark):
                    break
                i += 1
            flush(); i += 1
            continue
        tag = re.match(r"^<(figure|div|details|table)\b", ln)
        if tag and not cur:
            name, depth = tag.group(1), 0
            while i < len(lines):
                cur.append(lines[i])
                depth += len(re.findall(rf"<{name}\b", lines[i])) - len(re.findall(rf"</{name}>", lines[i]))
                i += 1
                if depth <= 0:
                    break
            flush()
            continue
        if ln.startswith("#"):
            flush(); out.append(ln); i += 1
            continue
        if not ln.strip():
            # an indented line after the blank continues the block (admonition body, list item)
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if cur and j < len(lines) and re.match(r"^ {2,}\S", lines[j]) and not cur[0].startswith("|"):
                cur.extend([""] * (j - i)); i = j
                continue
            flush(); i += 1
            continue
        cur.append(ln); i += 1
    flush()
    return out


def kind(b):
    if re.match(r"^\s*(```|~~~)", b):
        return "code"
    if b.startswith("#"):
        return "heading"
    if b.startswith("|"):
        return "table"
    if re.match(r"^<(figure|div|details|table)\b", b):
        return "html"
    return "text"


def heading_text(b):
    t = re.sub(r"\{#[^}]*\}", "", b.lstrip("#")).strip()
    return t, len(b) - len(b.lstrip("#"))


# ----------------------------------------------------------------------------- rendering
_md = markdown.Markdown(extensions=MD_EXT)


def render(src):
    _md.reset()
    return _md.convert(src)


def render_block(b):
    k = kind(b)
    if k == "html":
        body = html.escape(b)
        first = html.escape(b.splitlines()[0][:120])
        return f'<details class="raw"><summary>HTML block: <code>{first}</code></summary><pre>{body}</pre></details>'
    return render(b)


TOKEN = re.compile(r"\[[^\]]*\]\([^)]*\)|`[^`]*`|\*\*|\{#[^}]*\}|[A-Za-z0-9_]+(?:[.'’-][A-Za-z0-9_]+)*|\s+|.", re.S)


def word_diff(a, b):
    """Markdown with <ins>/<del> around changed runs. Links and code spans are atomic."""
    ta, tb = TOKEN.findall(a), TOKEN.findall(b)
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            out.append("".join(ta[i1:i2]))
            continue
        if i2 > i1:
            out.append(wrap("del", "".join(ta[i1:i2])))
        if j2 > j1:
            out.append(wrap("ins", "".join(tb[j1:j2])))
    return "".join(out), sm.ratio()


def cells(row):
    return [c.strip() for c in row.strip().strip("|").split("|")]


def table_diff(a, b):
    """One table: added rows in <ins>, removed rows in <del>, edited rows diffed cell by cell."""
    ra, rb = a.splitlines(), b.splitlines()
    out = rb[:2]                                   # the new header and its rule
    ra, rb = ra[2:], rb[2:]
    sm = difflib.SequenceMatcher(None, ra, rb, autojunk=False)
    row = lambda cs: "| " + " | ".join(cs) + " |"
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            out += rb[j1:j2]
            continue
        olds, news = ra[i1:i2], rb[j1:j2]
        for k in range(max(len(olds), len(news))):
            o = olds[k] if k < len(olds) else None
            n = news[k] if k < len(news) else None
            if o is not None and n is not None and difflib.SequenceMatcher(None, o, n).quick_ratio() >= 0.5:
                co, cn = cells(o), cells(n)
                co += [""] * (len(cn) - len(co))
                out.append(row([word_diff(x, y)[0] if x != y else y for x, y in zip(co, cn)]))
                continue
            if o is not None:
                out.append(row([f"<del>{c}</del>" if c else c for c in cells(o)]))
            if n is not None:
                out.append(row([f"<ins>{c}</ins>" if c else c for c in cells(n)]))
    return "\n".join(out)


def wrap(tag, s):
    # keep the line structure (list markers, admonition indents) outside the tags
    parts = s.split("\n")
    return "\n".join(f"<{tag}>{p}</{tag}>" if p.strip() else p for p in parts)


def diff_page(old, new):
    """Return (html, sections) for one page. sections: [(heading, added, removed)]."""
    A, B = blocks(old), blocks(new)
    sm = difflib.SequenceMatcher(None, A, B, autojunk=False)
    parts, sections = [], {}
    cur = ["(top of page)"]

    def note(sec, add=0, rem=0):
        s = sections.setdefault(sec, [0, 0])
        s[0] += add; s[1] += rem

    def emit_heading(b, cls=""):
        t, lvl = heading_text(b)
        if lvl <= 3:
            cur[0] = t
        anchor = "sec-" + str(abs(hash((t, len(parts)))))
        return f'<div class="blk {cls}" id="{anchor}">{render(b)}</div>', anchor

    anchors = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            run = B[j1:j2]
            inner = []
            for b in run:
                if kind(b) == "heading":
                    h, a = emit_heading(b)
                    anchors.setdefault(cur[0], a)
                    inner.append(h)
                else:
                    inner.append(f'<div class="blk">{render_block(b)}</div>')
            n = sum(1 for b in run if kind(b) != "heading")
            parts.append(f'<div class="same" data-n="{n}">{"".join(inner)}</div>')
            continue
        olds, news = A[i1:i2], B[j1:j2]
        # pair similar blocks for a word-level diff; the rest are whole removals or additions
        used = set()
        for nb in news:
            best, bi = 0.0, None
            for k, ob in enumerate(olds):
                if k in used or kind(ob) != kind(nb) or kind(nb) in ("code", "html"):
                    continue
                r = difflib.SequenceMatcher(None, ob, nb, autojunk=False).quick_ratio()
                if r > best:
                    best, bi = r, k
            if bi is not None and best >= 0.5:
                # removals that come before the paired block
                for k in range(len(olds)):
                    if k < bi and k not in used:
                        used.add(k)
                        parts.append(f'<div class="blk del-blk">{render_block(olds[k])}</div>')
                        note(cur[0], rem=1)
                used.add(bi)
                ob = olds[bi]
                if kind(nb) == "heading":
                    h, a = emit_heading(nb, "chg")
                    anchors.setdefault(cur[0], a)
                    parts.append(h.replace(render(nb), render(word_diff(ob, nb)[0])))
                elif kind(nb) == "table":
                    parts.append(f'<div class="blk chg">{render(table_diff(ob, nb))}</div>')
                else:
                    parts.append(f'<div class="blk chg">{render(word_diff(ob, nb)[0])}</div>')
                note(cur[0], add=1, rem=1)
            else:
                if kind(nb) == "heading":
                    h, a = emit_heading(nb, "ins-blk")
                    anchors.setdefault(cur[0], a)
                    parts.append(h)
                else:
                    parts.append(f'<div class="blk ins-blk">{render_block(nb)}</div>')
                note(cur[0], add=1)
        for k, ob in enumerate(olds):
            if k not in used:
                parts.append(f'<div class="blk del-blk">{render_block(ob)}</div>')
                note(cur[0], rem=1)
    secs = [(s, a, r, anchors.get(s, "")) for s, (a, r) in sections.items()]
    return "".join(parts), secs


# ----------------------------------------------------------------------------- page
CSS = """
:root{--bg:#fff;--ins:#e6ffec;--ins-b:#2da44e;--del:#ffebe9;--del-b:#cf222e;--chg:#bf8700;--fg:#1f2328;--mut:#656d76;--bd:#d0d7de}
@media (prefers-color-scheme:dark){:root{--ins:#12361f;--del:#4a1d1f;--fg:#e6edf3;--mut:#9198a1;--bd:#3d444d;--bg:#0d1117}}body{background:var(--bg)}
*{box-sizing:border-box}body{margin:0;font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;color:var(--fg)}
#side{position:fixed;top:0;left:0;bottom:0;width:300px;overflow:auto;border-right:1px solid var(--bd);padding:14px;font-size:13px}
#main{margin-left:300px;padding:20px 36px;max-width:1040px}
h1.top{font-size:20px;margin:0 0 4px}.mut{color:var(--mut)}
.ctl{margin:10px 0;display:flex;gap:6px;flex-wrap:wrap}.ctl button{font:inherit;font-size:12px;padding:3px 9px;border:1px solid var(--bd);border-radius:6px;background:none;color:inherit;cursor:pointer}
.ctl button.on{background:var(--fg);color:#fff}@media (prefers-color-scheme:dark){.ctl button.on{color:#000}}
.f{margin:8px 0}.f>a{font-weight:600;color:inherit;text-decoration:none;word-break:break-all}
.st{display:inline-block;width:16px;font-weight:700}.A{color:var(--ins-b)}.D{color:var(--del-b)}.M,.R{color:var(--chg)}
.secs{margin:2px 0 0 16px;padding:0;list-style:none}.secs a{color:var(--mut);text-decoration:none}.secs a:hover{color:var(--fg)}
.n{font-variant-numeric:tabular-nums;font-size:11px}.n .a{color:var(--ins-b)}.n .r{color:var(--del-b)}
.page{border:1px solid var(--bd);border-radius:8px;margin:0 0 28px;padding:0 22px 12px}
.page>header{position:sticky;top:0;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--bd);margin-bottom:8px;z-index:2;backdrop-filter:blur(6px)}
.page>header code{font-size:14px}
.blk{padding:0 10px;border-left:3px solid transparent;margin:2px 0}
.ins-blk{background:var(--ins);border-left-color:var(--ins-b)}.del-blk{background:var(--del);border-left-color:var(--del-b);text-decoration:line-through;opacity:.8}
.chg{border-left-color:var(--chg)}
ins{background:var(--ins);text-decoration:none;outline:1px solid var(--ins-b);outline-offset:-1px;border-radius:2px}
del{background:var(--del);color:var(--del-b);border-radius:2px}
.same{display:none}.same+.fold{display:block}
.fold{color:var(--mut);font-size:12px;cursor:pointer;padding:2px 10px;margin:4px 0;border:1px dashed var(--bd);border-radius:6px;text-align:center}
body.ctx .same{display:block}body.ctx .fold{display:none}
table{border-collapse:collapse;margin:8px 0;font-size:14px}td,th{border:1px solid var(--bd);padding:3px 8px;vertical-align:top}
pre{background:rgba(127,127,127,.1);padding:8px;overflow:auto;font-size:12.5px}code{font-size:.92em}
.admonition{border-left:4px solid var(--chg);padding:2px 12px;margin:8px 0;background:rgba(191,135,0,.06)}.admonition-title{font-weight:600;margin:6px 0}
details.raw summary{cursor:pointer;color:var(--mut);font-size:13px}
.hide{display:none!important}
@media (max-width:980px){#side{position:static;width:auto;border-right:0;border-bottom:1px solid var(--bd)}#main{margin-left:0;padding:14px}}
.other{font-size:13px}.other li{margin:2px 0}
"""

JS = """
document.querySelectorAll('.same').forEach(s=>{const n=+s.dataset.n;if(!n&&!s.querySelector('h1,h2,h3,h4'))return;
 const f=document.createElement('div');f.className='fold';f.textContent=n?`··· ${n} unchanged block${n>1?'s':''} ···`:'···';
 f.onclick=()=>{s.style.display='block';f.remove()};s.after(f)});
const btn=(id,fn)=>document.getElementById(id).onclick=fn;
btn('ctx',e=>{document.body.classList.toggle('ctx');e.target.classList.toggle('on')});
function lang(l){document.querySelectorAll('[data-lang]').forEach(x=>x.classList.toggle('hide',l!=='all'&&x.dataset.lang!==l));
 document.querySelectorAll('.lang').forEach(b=>b.classList.toggle('on',b.dataset.l===l))}
document.querySelectorAll('.lang').forEach(b=>b.onclick=()=>lang(b.dataset.l));
"""


def build(spec, out):
    if ".." in spec:
        old, new = spec.split("..", 1)
        label = f"{old} → {new}"
    else:
        old, new = spec, None
        label = f"{old} → working tree"
    files = changed_files(old, new)
    pages, others = [], []
    order = lambda f: (0 if f[1].startswith("handbook/") else 1, f[1].replace(".zh.md", ".md~"))
    for st, path, oldpath in sorted(files, key=order):
        if PAGES.match(path) and not SKIP.match(path):
            pages.append((st, path, oldpath))
        else:
            others.append((st, path))
    side, main = [], []
    for idx, (st, path, oldpath) in enumerate(pages):
        a = "" if st == "A" else read(old, oldpath)
        b = "" if st == "D" else read(new, path)
        body, secs = diff_page(a, b)
        lang = "zh" if path.endswith(".zh.md") else "en"
        pid = f"p{idx}"
        add = sum(s[1] for s in secs); rem = sum(s[2] for s in secs)
        sec_html = "".join(
            f'<li><a href="#{s[3] or pid}">{html.escape(s[0])}</a> '
            f'<span class="n"><span class="a">+{s[1]}</span> <span class="r">−{s[2]}</span></span></li>'
            for s in secs)
        side.append(f'<div class="f" data-lang="{lang}"><span class="st {st}">{st}</span>'
                    f'<a href="#{pid}">{html.escape(path)}</a> '
                    f'<span class="n"><span class="a">+{add}</span> <span class="r">−{rem}</span></span>'
                    f'<ul class="secs">{sec_html}</ul></div>')
        ren = f" (renamed from <code>{html.escape(oldpath)}</code>)" if st == "R" else ""
        main.append(f'<section class="page" id="{pid}" data-lang="{lang}"><header><span class="st {st}">{st}</span> '
                    f'<code>{html.escape(path)}</code>{ren}</header>{body}</section>')
    if others:
        items = "".join(f'<li><span class="st {st}">{st}</span><code>{html.escape(p)}</code></li>' for st, p in others)
        main.append(f'<section class="page" id="other"><header>Other changed files (not rendered)</header>'
                    f'<ul class="other">{items}</ul></section>')
        side.append(f'<div class="f"><a href="#other">Other files ({len(others)})</a></div>')
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Handbook diff: {html.escape(label)}</title>
<style>{CSS}</style></head><body>
<nav id="side"><h1 class="top">Handbook diff</h1><div class="mut">{html.escape(label)}<br>{len(pages)} pages, {len(others)} other files</div>
<div class="ctl"><button class="lang on" data-l="all">All</button><button class="lang" data-l="en">English</button><button class="lang" data-l="zh">中文</button><button id="ctx">Show unchanged</button></div>
<div class="mut" style="font-size:12px">Green: added. Red, struck: removed. Amber bar: a block edited in place. Counts are blocks.</div>
{''.join(side)}</nav><main id="main">{''.join(main) or '<p>No changes.</p>'}</main><script>{JS}</script></body></html>"""
    Path(out).write_text(doc, encoding="utf-8")
    return len(pages), len(others)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rev", nargs="?", default="HEAD", help="REV (vs working tree) or A..B")
    ap.add_argument("-o", "--out", default=str(ROOT / "handbook-diff.html"))
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    n, m = build(args.rev, args.out)
    print(f"{args.out}: {n} pages, {m} other files")
    if args.open:
        webbrowser.open(Path(args.out).resolve().as_uri())


if __name__ == "__main__":
    main()
