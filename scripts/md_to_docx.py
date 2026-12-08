#!/usr/bin/env python3
"""把三份 md 合并转成带真实格式的 .docx 与 .html, 供云文档导入/富文本粘贴。

用法: python3 md_to_docx.py
产物: docs/计算化学-后训练-完整版.docx / .html
云文档不解析 markdown 粘贴, 用"导入 Word"或浏览器打开 html 后复制粘贴。
"""
import html
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

DOCS = Path("/mnt/oss/yza/chem-cal/dft-agent-bench/docs")
SRC = DOCS / "实习生学习手册-DFT基础与9B后训练.md"
CASES = DOCS / "轨迹案例精讲-实习生讲解.md"
SUMMARY = Path("/mnt/oss/yza/chem-cal/dft-agent-bench/评测结果汇总.md")
OUT_DOCX = DOCS / "计算化学-后训练-完整版.docx"
OUT_HTML = DOCS / "计算化学-后训练-完整版.html"


def read_parts():
    """返回 [(part_title, md_text, offset)]; offset 使章标题落在 H2。"""
    parts = [("第一部分 实习生学习手册", SRC.read_text(encoding="utf-8"), 1)]
    c = CASES.read_text(encoding="utf-8")
    c = re.sub(r"^# .*轨迹案例精讲.*$", "## 10. 轨迹案例精讲:五个真实评测案例", c, flags=re.M)
    parts.append(("第二部分 轨迹案例精讲", c, 0))
    s = SUMMARY.read_text(encoding="utf-8")
    s = re.sub(r"^# .*$", "", s, count=1, flags=re.M)
    s = re.sub(r"^## (\d+)\. ", lambda m: f"### 11.{m.group(1)} ", s, flags=re.M)
    s = re.sub(r"^### (?!\d)", "#### ", s, flags=re.M)
    # §11 内部的 ### 子节降为 ####, 避免与 11.x 编号冲突
    head, sep, tail = s.partition("### 11.11 ")
    if sep:
        tail = re.sub(r"^### ", "#### ", tail, flags=re.M)
        s = head + sep + tail
    parts.append(("第三部分 评测结果汇总", s, 0))
    return parts


MATH_MAP = [
    (r"\(n(\mathbf{r})\)", "n(r)"),
    (r"\(n(\mathbf{r})\)", "n(r)"),
    (r"\(V_{\text{xc}}\)", "V_xc"),
    (r"\(n_{k+1} = F(n_k)\)", "n_(k+1) = F(n_k)"),
]
KS_BLOCK = "[ −(1/2)∇² + V_ext + V_H[n] + V_xc[n] ] ψ_i = ε_i ψ_i"


def clean_math(text: str) -> str:
    for a, b in MATH_MAP:
        text = text.replace(a, b)
    text = text.replace(r"\(n(\mathbf{r})\)", "n(r)")
    text = re.sub(r"\\\((.*?)\\\)", lambda m: m.group(1).replace(r"\mathbf{r}", "r").replace(r"\text{", "").replace("}", ""), text)
    return text


INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def add_runs(par, text, code=False):
    text = clean_math(text)
    if code:  # 代码块整体等宽, 不解析内联标记
        r = par.add_run(text.replace("**", ""))
        r.font.name = "Consolas"
        return
    for seg in INLINE_RE.split(text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**"):
            r = par.add_run(seg[2:-2])
            r.bold = True
        elif seg.startswith("`") and seg.endswith("`"):
            r = par.add_run(seg[1:-1])
            r.font.name = "Consolas"
            r.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
        else:
            par.add_run(seg)


def parse_blocks(md: str):
    """yield (kind, payload): heading/list/quote/code/table/para/hr"""
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            lang = ln.strip()[3:]
            buf = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            yield ("code", "\n".join(buf))
            continue
        if re.match(r"^#{1,6} ", ln):
            yield ("heading", (len(ln) - len(ln.lstrip("#")), ln.lstrip("# ").strip()))
            i += 1
            continue
        if ln.strip() in ("---", "***", "___"):
            yield ("hr", None)
            i += 1
            continue
        if ln.startswith(">"):
            buf = [ln.lstrip("> ").strip()]
            i += 1
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i].lstrip("> ").strip())
                i += 1
            yield ("quote", " ".join(buf))
            continue
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            rows = []
            hdr = [c.strip() for c in ln.strip().strip("|").split("|")]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            yield ("table", (hdr, rows))
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
        if m:
            indent = len(m.group(1)) // 2
            ordered = not m.group(2) in ("-", "*")
            yield ("list", (indent, ordered, m.group(3)))
            i += 1
            continue
        if ln.strip() == "":
            i += 1
            continue
        if ln.strip() == r"\[":
            buf = []
            i += 1
            while i < len(lines) and lines[i].strip() != r"\]":
                buf.append(lines[i])
                i += 1
            i += 1
            yield ("code", KS_BLOCK)
            continue
        buf = [ln]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,6} |\||>|```|\s*([-*]|\d+\.)\s)", lines[i]):
            buf.append(lines[i])
            i += 1
        yield ("para", " ".join(x.strip() for x in buf))


def build_docx(parts):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    for lvl in range(1, 5):
        hs = doc.styles[f"Heading {lvl}"]
        hs.font.name = "Calibri"
        hs.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        hs.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
    t = doc.add_heading("计算化学-后训练:实习生学习手册 · 轨迹案例精讲 · 评测结果汇总", 0)
    p = doc.add_paragraph()
    add_runs(p, "更新日期:2026-12-09 · 适用对象:刚进组、有 ML/CS 背景但不熟悉 DFT 的实习生 · 本文件由 md 自动转换,云文档请用**导入 Word**方式打开,不要直接粘贴 md 源码。")
    for part_title, md, offset in parts:
        doc.add_page_break()
        doc.add_heading(part_title, 1)
        for kind, payload in parse_blocks(md):
            if kind == "heading":
                lvl, text = payload
                doc.add_heading(clean_math(text), min(lvl + offset, 4))
            elif kind == "para":
                add_runs(doc.add_paragraph(), payload)
            elif kind == "quote":
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Pt(18)
                add_runs(p, payload)
                for r in p.runs:
                    r.italic = True
                    if not r.bold:
                        r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            elif kind == "list":
                indent, ordered, text = payload
                base = "List Number" if ordered else "List Bullet"
                style = base if indent == 0 else f"{base} {min(indent+1,3)}"
                try:
                    p = doc.add_paragraph(style=style)
                except KeyError:
                    p = doc.add_paragraph(style=base)
                add_runs(p, text)
            elif kind == "code":
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Pt(12)
                r = p.add_run(payload.replace("**", ""))
                r.font.name = "Consolas"
                r.font.size = Pt(9)
                r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
            elif kind == "table":
                hdr, rows = payload
                tb = doc.add_table(rows=1, cols=len(hdr))
                tb.style = "Light Grid Accent 1"
                for j, h in enumerate(hdr):
                    cell = tb.rows[0].cells[j]
                    cell.text = ""
                    add_runs(cell.paragraphs[0], h)
                    for r in cell.paragraphs[0].runs:
                        r.bold = True
                for row in rows:
                    cells = tb.add_row().cells
                    for j in range(len(hdr)):
                        cells[j].text = ""
                        add_runs(cells[j].paragraphs[0], row[j] if j < len(row) else "")
            elif kind == "hr":
                doc.add_paragraph("─" * 60)
    # OSS 挂载盘不支持 zip seek 写入: 先存本地再拷贝
    tmp = Path("/tmp/计算化学-后训练-完整版.docx")
    doc.save(tmp)
    OUT_DOCX.write_bytes(tmp.read_bytes())
    return OUT_DOCX


def inline_html(text):
    text = clean_math(text)
    out = []
    for seg in INLINE_RE.split(text):
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**"):
            out.append(f"<strong>{html.escape(seg[2:-2])}</strong>")
        elif seg.startswith("`") and seg.endswith("`"):
            out.append(f"<code>{html.escape(seg[1:-1])}</code>")
        else:
            out.append(html.escape(seg))
    return "".join(out)


def build_html(parts):
    body = []
    for part_title, md, offset in parts:
        body.append(f"<h1>{html.escape(part_title)}</h1>")
        for kind, payload in parse_blocks(md):
            if kind == "heading":
                lvl, text = payload
                body.append(f"<h{min(lvl+offset,6)}>{inline_html(text)}</h{min(lvl+offset,6)}>")
            elif kind == "para":
                body.append(f"<p>{inline_html(payload)}</p>")
            elif kind == "quote":
                body.append(f"<blockquote>{inline_html(payload)}</blockquote>")
            elif kind == "list":
                indent, ordered, text = payload
                tag = "ol" if ordered else "ul"
                body.append(f"<{tag}><li style='margin-left:{indent*16}px'>{inline_html(text)}</li></{tag}>")
            elif kind == "code":
                body.append(f"<pre>{html.escape(payload.replace('**',''))}</pre>")
            elif kind == "table":
                hdr, rows = payload
                body.append("<table><thead><tr>" + "".join(f"<th>{inline_html(h)}</th>" for h in hdr) + "</tr></thead><tbody>")
                for row in rows:
                    body.append("<tr>" + "".join(f"<td>{inline_html(c)}</td>" for c in row) + "</tr>")
                body.append("</tbody></table>")
            elif kind == "hr":
                body.append("<hr>")
    css = ("body{font-family:'Microsoft YaHei',sans-serif;max-width:900px;margin:24px auto;line-height:1.65;font-size:14px}"
           "h1{color:#1f3b63;border-bottom:2px solid #1f3b63;padding-bottom:6px}h2{color:#1f3b63;margin-top:28px}"
           "pre{background:#f5f5f5;padding:10px;border-radius:4px;font-size:12px;overflow-x:auto}"
           "code{background:#f0f0f0;color:#c0392b;padding:1px 4px;border-radius:3px;font-size:12px}"
           "table{border-collapse:collapse;margin:10px 0}th,td{border:1px solid #bbb;padding:5px 9px;font-size:13px}"
           "th{background:#e8eef7}blockquote{color:#555;border-left:3px solid #ccc;margin-left:0;padding-left:14px}")
    OUT_HTML.write_text(f"<html><head><meta charset='utf-8'><title>计算化学-后训练</title><style>{css}</style></head><body>{''.join(body)}</body></html>", encoding="utf-8")
    return OUT_HTML


if __name__ == "__main__":
    parts = read_parts()
    print("docx:", build_docx(parts))
    print("html:", build_html(parts))
