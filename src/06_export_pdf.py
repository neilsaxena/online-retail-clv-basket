"""
06_export_pdf.py
Exports project_3/report/Online_Retail_II_Brief.md with all 8 300-DPI PNG figures
embedded as base64 data URIs into a clean A4 PDF via headless Google Chrome.
"""

import base64
import html
import re
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MD_PATH = BASE_DIR / "report" / "Online_Retail_II_Brief.md"
OUT_HTML = BASE_DIR / "report" / "_brief_print.html"
OUT_PDF = BASE_DIR / "report" / "Online_Retail_II_Brief.pdf"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def img_to_data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def clean_inline(text: str) -> str:
    t = text
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)
    return t


def md_to_html_body(md_text: str) -> str:
    lines = md_text.splitlines()
    out, in_ul, in_ol, in_table, table_rows = [], False, False, False, []
    fig_counter = 0

    def flush_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def flush_table():
        nonlocal in_table, table_rows
        if not in_table or not table_rows:
            return
        header = table_rows[0]
        body = [r for r in table_rows[1:] if not all(re.fullmatch(r"[:\-\s]+", c) for c in r)]
        out.append("<table><thead><tr>" + "".join(f"<th>{clean_inline(c.strip())}</th>" for c in header) + "</tr></thead><tbody>")
        for r in body:
            out.append("<tr>" + "".join(f"<td>{clean_inline(c.strip())}</td>" for c in r) + "</tr>")
        out.append("</tbody></table>")
        in_table, table_rows = False, []

    for line in lines:
        s = line.strip()
        if s.startswith("# Customer value, repeat buying, and return risk"):
            continue
        if s.startswith("Analytical brief using UCI Online Retail II"):
            continue
        if s == "---":
            flush_lists(); flush_table(); out.append('<hr class="rule">'); continue
        if s.startswith("|") and s.endswith("|"):
            flush_lists(); in_table = True; table_rows.append(s.strip("|").split("|")); continue
        elif in_table:
            flush_table()
        img_m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
        if img_m:
            flush_lists()
            cap, rel = img_m.group(1), img_m.group(2)
            abs_img = (MD_PATH.parent / rel).resolve()
            if abs_img.exists():
                num_m = re.search(r"fig(\d+)_", abs_img.name)
                fig_num = num_m.group(1) if num_m else str(fig_counter + 1)
                fig_counter += 1
                out.append(f'<figure class="fig"><img src="{img_to_data_uri(abs_img)}" alt="{html.escape(cap)}"><figcaption><strong>Figure {fig_num}.</strong> {html.escape(cap)}</figcaption></figure>')
            continue
        if s.startswith("## "):
            flush_lists(); out.append(f"<h2>{clean_inline(s[3:])}</h2>")
        elif s.startswith("### "):
            flush_lists(); out.append(f"<h3>{clean_inline(s[4:])}</h3>")
        elif s.startswith("- "):
            if in_ol: out.append("</ol>"); in_ol = False
            if not in_ul: out.append("<ul>"); in_ul = True
            out.append(f"<li>{clean_inline(s[2:])}</li>")
        elif re.match(r"^\d+\.\s+", s):
            if in_ul: out.append("</ul>"); in_ul = False
            start_n = int(re.match(r"^(\d+)\.", s).group(1))
            if not in_ol: out.append(f'<ol start="{start_n}">'); in_ol = True
            out.append(f"<li>{clean_inline(re.sub(r'^\d+\.\s+', '', s))}</li>")
        elif s == "":
            flush_lists()
        else:
            flush_lists(); out.append(f"<p>{clean_inline(s)}</p>")
    flush_lists(); flush_table()
    return "\n".join(out)


TEMPLATE = """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><title>Online Retail II — Research Brief</title>
<style>
@page { size: A4; margin: 15mm 14mm 16mm 14mm;
  @bottom-left { content: "UCI Online Retail II (2009-2011) · Independent Research Brief"; font-family: -apple-system, Helvetica Neue, Arial, sans-serif; font-size: 7.4pt; color: #64748b; }
  @bottom-right { content: "Page " counter(page) " of " counter(pages); font-family: -apple-system, Helvetica Neue, Arial, sans-serif; font-size: 7.4pt; color: #64748b; }
}
@page :first { margin-top: 12mm; }
* { box-sizing: border-box; }
body { font-family: Georgia, "Times New Roman", serif; font-size: 9.2pt; line-height: 1.5; color: #1e293b; margin: 0; }
.masthead { border-top: 5px solid #1b365d; border-bottom: 1.5px solid #cbd5e1; padding: 12px 0 13px; margin-bottom: 13px; font-family: -apple-system, Helvetica Neue, Arial, sans-serif; }
.kicker { font-size: 7.4pt; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: #0f766e; margin-bottom: 5px; }
.masthead h1 { font-family: Georgia, serif; font-size: 17.2pt; line-height: 1.22; color: #0f172a; margin: 0 0 8px; }
.meta { font-size: 8.0pt; color: #475569; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 11px 0 13px; font-family: -apple-system, Helvetica Neue, Arial, sans-serif; page-break-inside: avoid; }
.kpi { background: #f8fafc; border: 1px solid #e2e8f0; border-left: 3.5px solid #1b365d; border-radius: 5px; padding: 8px 10px; }
.kpi.teal { border-left-color: #0f766e; } .kpi.coral { border-left-color: #c2410c; } .kpi.amber { border-left-color: #d97706; }
.kpi .k { font-size: 6.5pt; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; font-weight: 700; }
.kpi .v { font-size: 13.0pt; font-weight: 800; color: #0f172a; margin: 1px 0; }
.kpi .s { font-size: 6.8pt; color: #475569; }
h2 { font-family: -apple-system, Helvetica Neue, Arial, sans-serif; font-size: 11.4pt; font-weight: 700; color: #1b365d; border-bottom: 1.2px solid #e2e8f0; padding-bottom: 3px; margin: 14px 0 6px; page-break-after: avoid; }
h3 { font-family: -apple-system, Helvetica Neue, Arial, sans-serif; font-size: 9.7pt; font-weight: 700; color: #0f766e; margin: 10px 0 4px; page-break-after: avoid; }
p { margin: 0 0 6.5px; text-align: justify; hyphens: auto; } p:last-of-type { text-align: left; hyphens: none; }
ul, ol { margin: 4px 0 7px 17px; padding: 0; }
li { margin-bottom: 3.5px; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 8.1pt; background: #f1f5f9; padding: 1px 3.5px; border-radius: 3px; color: #0f172a; }
hr.rule { border: none; border-top: 1px solid #e2e8f0; margin: 10px 0; }
table { width: 100%; border-collapse: collapse; margin: 7px 0 10px; font-family: -apple-system, Helvetica Neue, Arial, sans-serif; font-size: 7.7pt; page-break-inside: avoid; }
th { background: #1b365d; color: #fff; font-weight: 600; text-align: left; padding: 4.5px 6px; border: 0.5px solid #1b365d; }
td { padding: 4px 6px; border: 0.5px solid #cbd5e1; color: #1e293b; }
tr:nth-child(even) td { background: #f8fafc; }
figure.fig { margin: 9px 0 11px; padding: 6px 6px 7px; border: 0.8px solid #e2e8f0; border-radius: 6px; background: #fff; page-break-inside: avoid; }
figure.fig img { width: 100%; height: auto; display: block; }
figure.fig figcaption { font-family: -apple-system, Helvetica Neue, Arial, sans-serif; font-size: 7.5pt; color: #475569; margin-top: 5px; line-height: 1.35; }
</style></head><body>
<div class="masthead">
  <div class="kicker">Independent Research Brief · Retail Transaction &amp; Customer Analytics</div>
  <h1>Customer value, repeat buying, and return risk in two years of UK online retail transactions</h1>
  <div class="meta">
    <span><strong>Data:</strong> UCI Online Retail II (Dec 2009 to Dec 2011, 1.07M rows)</span>
    <span><strong>Coverage:</strong> 5,852 identified buyers · 36,594 orders · 4,877 SKUs</span>
  </div>
</div>
<div class="kpis">
  <div class="kpi"><div class="k">Net Product Sales</div><div class="v">£18.93M</div><div class="s">£19.64M gross; 1.07M raw rows</div></div>
  <div class="kpi teal"><div class="k">Top 20% Net Share</div><div class="v">76.8%</div><div class="s">Net Gini = 0.737 (5,852 buyers)</div></div>
  <div class="kpi amber"><div class="k">BG/NBD Holdout Error</div><div class="v">-1.6%</div><div class="s">7,959 pred vs 8,092 actual days</div></div>
  <div class="kpi coral"><div class="k">Return Rate (Ex-Top 5)</div><div class="v">2.17%</div><div class="s">3.65% raw; 5 invoices = 40.5%</div></div>
</div>
__BODY__
</body></html>
"""


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = md_to_html_body(md_text)
    OUT_HTML.write_text(TEMPLATE.replace("__BODY__", body), encoding="utf-8")
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        str(OUT_HTML),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Chrome PDF export failed ({res.returncode}): {res.stderr}")
    size_mb = OUT_PDF.stat().st_size / (1024 * 1024)
    print(f"Exported PDF: {OUT_PDF} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
