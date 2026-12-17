"""Offline manuscript, appendices and a per-goal comparator. No network dependencies."""

import csv, json, re
from pathlib import Path
from markdown_it import MarkdownIt
from html.parser import HTMLParser

ROOT = Path("docs/mh_peira/correspondence")
STYLE = """*{box-sizing:border-box}body{margin:0;color:#172d43;font:17px/1.62 system-ui,sans-serif}main{width:min(1120px,93%);margin:auto;padding-bottom:8rem}
nav{background:#122e41;display:flex;align-items:center;gap:1.3rem;flex-wrap:wrap;padding:.8rem 4%;font-size:14px}
nav a{color:white;text-decoration:none}nav b{color:#8be2cf;letter-spacing:.12em;font-size:12px;margin-right:auto}
h1,h2,h3{line-height:1.18;letter-spacing:-.027em}h1{max-width:26ch;font-size:clamp(32px,4vw,53px);margin-top:1em}
h2{font-size:28px;margin-top:1.65em;border-top:1px solid #cbd6df;padding-top:1em}
h3{font-size:21px;margin-top:1.8em}p,li{max-width:87ch}li{margin-bottom:.6em}p:has(img){max-width:none}img{max-width:100%;height:auto}
a{color:#086a70;text-underline-offset:.19em}pre{padding:1em;overflow:auto;background:#eef4f7;font-size:14px}code{font-size:.9em}
.scroll{overflow:auto}table{font-size:14px;width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
th,td{padding:.6em .72em;text-align:left;border-bottom:1px solid #dfe7ef}th{background:#e7f1f2;color:#114d52}
tr:nth-child(even){background:#f6f9fb}label{display:inline-flex;flex-direction:column;gap:4px;margin:0 1em 1em 0;font-size:14px}
select{padding:.55em;font-size:15px;background:white;border:1px solid #7892a3;border-radius:.3em;color:#172d43}
#explorer{border-top:4px solid #00796d;margin-top:4rem}#explorer h2{border:0;margin:.3em 0} #summary{font-weight:650;color:#006860}
@media print{nav, #explorer{display:none}body{font-size:11pt}h1{break-before:page;font-size:24pt}main{width:100%}pre{white-space:pre-wrap}img,tr{break-inside:avoid}table{font-size:8.3pt}.scroll{overflow:visible}h2,h3{break-after:avoid}}"""
EXPLORER = """<section id="explorer"><h2>Inspect the 35 movement goals</h2>
<p>Compare the same 12 seeds across planners for one target. A hit requires the first cube position within 4 cm. Group means include failed trials.</p>
<label>Target<select id="task"></select></label><label>Encoder<select id="enc"><option value="L">Late H1</option><option value="A">SVReg</option><option value="C">Shuffled</option><option value="E">Early H1</option><option value="S">Slow SVReg</option></select></label>
<p id="summary" aria-live="polite"></p><div class="scroll"><table><thead><tr><th>Planner</th><th>Hits / 12</th><th>Final error (cm)</th><th>Vertical error (cm)</th><th>Mean steps</th><th>Seeds with a hit</th></tr></thead><tbody id="results"></tbody></table></div>
<noscript>See goal_results.csv for every goal.</noscript>
<script>
const raw=DATA;
const get=id=>document.getElementById(id);
const task=get("task"),enc=get("enc");
const goals=[...new Set(raw.map(x=>x[0]))].sort((a,b)=>a-b);
for(const i of goals){const d=raw.find(x=>x[0]===i);task.add(new Option((d[1]>0?"Lift":"Lower")+" · goal "+i,i))}
task.value="11";
function update(){
 const rows=raw.filter(r=>r[0]===Number(task.value)&&r[2][1]===enc.value);
 get("summary").textContent="Requested vertical change "+rows[0][1].toFixed(2)+" cm";
 const body=get("results");body.replaceChildren();
 for(const [p,label] of [["P","Standard CEM"],["R","Retrieval alone"],["G","Guided CEM"]]){
 const values=rows.filter(r=>r[2][0]===p);
 const mean=j=>(values.reduce((s,r)=>s+r[j],0)/values.length).toFixed(2);
 const hits=values.filter(r=>r[4]).map(r=>r[3]);
 const row=body.insertRow();
 for(const v of [label,hits.length,mean(5),mean(6),mean(7),hits.join(", ")||"None"]) row.insertCell().textContent=v;
 }}
task.onchange=enc.onchange=update;update();</script></section>"""


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in {"href", "src"} and not v.startswith(("#", "https:")):
                assert (ROOT / v).exists(), v


def main():
    md = MarkdownIt().enable("table")
    sections = {
        "PAPER": "Paper",
        "THEORY": "Theory",
        "EVIDENCE": "Evidence",
        "REPRODUCE": "Reproduce",
    }
    page = (
        """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Predictive alignment and object state</title><style>"""
        + STYLE
        + "</style><nav><b>WORLD MODELS  /  RESEARCH REVIEW</b>"
    )
    page += (
        "".join(f'<a href="#{n}">{v}</a>' for n, v in sections.items())
        + '<a href="#explorer">Inspect goals</a></nav><main>'
    )
    for n in sections:
        s = md.render((ROOT / (n + ".md")).read_text())
        s = s.replace("<table>", '<div class="scroll"><table>').replace(
            "</table>", "</table></div>"
        )
        for k in sections:
            s = s.replace('href="' + k + '.md"', 'href="#' + k + '"')
        page += f'<article id="{n}">{s}</article>'
        if n == "PAPER":
            with (ROOT / "planner.csv").open() as f:
                data = [
                    [
                        int(r["task"]),
                        round(float(r["dz_cm"]), 4),
                        r["key"],
                        int(r["seed"]),
                        int(r["success"]),
                        float(r["error_cm"]),
                        float(r["vertical_cm"]),
                        int(r["steps"]),
                    ]
                    for r in csv.DictReader(f)
                    if r["moved"] == "True"
                ]
            assert len(data) == 6300 and len(set(r[0] for r in data)) == 35
            page += EXPLORER.replace("DATA", json.dumps(data, separators=(",", ":")))
    page += "</main></html>"
    Links().feed(page)
    assert page.count("<img ") == 5 and "PLACEHOLDER" not in page
    (ROOT / "review.html").write_text(page + "\n")


if __name__ == "__main__":
    main()
