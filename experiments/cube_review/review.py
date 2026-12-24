"""Build a static, offline-readable report with links to sibling evidence files."""

from pathlib import Path
import re
from markdown_it import MarkdownIt

ROOT = Path("docs/mh_peira/cube")


def main():
    body = (
        MarkdownIt("commonmark", {"html": False})
        .enable("table")
        .render((ROOT / "RESULTS.md").read_text())
    )
    for link in re.findall(r'(?:src|href)="(.*?)"', body):
        if not link.startswith("https://"):
            assert (ROOT / link).exists(), link
    assert body.count("<img ") == 14
    items = []

    def anchor(match):
        key = f"section-{len(items)}"
        title = match[1]
        items.append(f'<a href="#{key}">{title}</a>')
        return f'<h2 id="{key}">{title}</h2>'

    body = re.sub("<h2>(.*?)</h2>", anchor, body)
    body = body.replace("<table>", '<div class="scroll"><table>').replace(
        "</table>", "</table></div>"
    )
    page = (
        """<!doctype html>
<html lang="en"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cube | Object information research review</title>
<style>
body{margin:0;color:#172838;font:17px/1.58 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}
header{border-top:6px solid #24577e;border-bottom:1px solid #ccd8df;padding:15px 5%;font-size:14px;letter-spacing:.05em}
main{max-width:1040px;margin:0 auto;padding:12px 5% 65px}
h1,h2{line-height:1.15;letter-spacing:-.035em}h1{font-size:clamp(32px,4vw,49px)}h2{font-size:30px;border-top:1px solid #c4d2da;padding-top:30px;margin:40px 0 20px}
a{color:#155988;text-underline-offset:3px}img{max-width:100%;height:auto}
p,li{max-width:88ch}li{margin:.65em 0}p:has(img){max-width:none}
table{font-size:15px;font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%}
.scroll{overflow:auto;margin:1em 0}td,th{padding:9px;border-bottom:1px solid #d9e2e8}th{color:#1c4b6e;background:#edf3f7}tr:nth-child(even){background:#f7f9fa}
details{margin:10px 0;padding:12px 18px;background:#f4f7f9}summary{cursor:pointer;font-weight:bold}details a{display:block;margin:4px 0}
@media print{header,details{display:none}table,img{break-inside:avoid}h1,h2{break-after:avoid}body{font-size:11pt}.scroll{overflow:visible}}
</style><header>CUBE &nbsp; / &nbsp; RESEARCH REVIEW &nbsp; / &nbsp; 16 DEC 2026</header>
<main><details><summary>Contents</summary>"""
        + "".join(items)
        + "</details>"
        + body
        + "</main></html>\n"
    )
    (ROOT / "review.html").write_text(page)


if __name__ == "__main__":
    main()
