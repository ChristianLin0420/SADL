"""Build a static review with a local browser for the endpoint estimates."""

from markdown_it import MarkdownIt
import json, re, csv
from .analysis import O

style = """body{margin:0;color:#172c3f;font:17px/1.6 system-ui,sans-serif}
header{border-top:6px solid #007667;padding:12px 5%;background:#edf5f5;color:#17605b;letter-spacing:.08em;font-size:13px}
main{margin:auto;max-width:1110px;padding:2em 5% 6em}
h1,h2,h3{line-height:1.17;letter-spacing:-.025em}h1{font-size:clamp(34px,5vw,54px);max-width:26ch}h2{font-size:29px;padding-top:1.2em;border-top:1px solid #c9d6e0;margin-top:2em}
p,li{max-width:90ch}p:has(img){max-width:none}img{max-width:100%;height:auto}a{color:#165e90;text-underline-offset:3px}nav{display:flex;flex-wrap:wrap;gap:.65em;font-size:14px}
nav a,summary{padding:.45em .75em;background:#ecf2f8;border-radius:5px} .scroll{overflow:auto;margin:16px 0}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.48;font-variant-numeric:tabular-nums}
th,td{padding:.72em .64em;border-bottom:1px solid #dce5ec;text-align:left}
th{background:#e8f2f2;color:#15534b}tr:nth-child(even){background:#f5f8fb}
label{display:inline-flex;flex-direction:column;font-size:14px;color:#406279;margin:0 1em .6em 0}
select,input{border:1px solid #9fb4c5;background:white;border-radius:4px;font-size:15px;color:#172c3f;padding:.5em;max-width:240px}
#status{color:#075d55;font-weight:600}#grid{max-height:62vh}#grid th{position:sticky;top:0}
@media print{header,nav,#filters,#grid,#status{display:none}body{font-size:11pt}tr,img{break-inside:avoid}h2,h3{break-after:avoid}.scroll{overflow:visible}table{font-size:9pt}}"""
controls = """<div id="filters">
<label>Environment<select id="env"></select></label>
<label>Method or paired change<select id="method"></select></label>
<label>Diagnostic<select id="signal"></select></label>
<label>Find outcome<input id="filter" type="search" placeholder="height, route, success"></label></div>
<p id="status" aria-live="polite"></p>
<div class="scroll" id="grid"><table><thead><tr><th>Method</th><th>Diagnostic</th><th>Outcome</th><th>Seeds</th><th>Unique X / Y</th><th>Pearson r [95%]</th><th>Spearman ρ [95%]</th></tr></thead><tbody id="matches"></tbody></table></div>
<noscript>Open correlations.csv to browse all results.</noscript>
<script>
const rows=DATA;
const $=id=>document.getElementById(id);
const arms={Synthetic:{A:"SVReg",H:"H1",M:"MH"},PushT:{A:"SVReg",E:"Early H1",M:"Matched lag 1",L:"Matched lag 2"},Cube:{A:"SVReg",E:"Early H1",L:"Late H1",S:"Slow SVReg"}};
const names={neg_energy:"Negative H1 energy",Z_rank:"Projected rank",effective_rank:"Effective rank",excitation:"Excitation",transmission:"Transmission",Z_agent:"Pusher XY",Z_block:"Block XY",Z_arm:"Gripper XYZ",Z_height:"Height",Z_free:"Free cube XY",Z_residual:"Residual height",Z_beyond_arm:"Height beyond time and arm",Z_rho:"Joint distance",Z_rho_full:"Joint distance",gain_Z_cube_error:"Cube route gain",gain_Z_agent_error:"Pusher route gain",gain_Z_block_error:"Block route gain",gain_Z_arm_error:"Gripper route gain",cem_all:"Success · all",cem_movement:"Success · movement",cem_lift:"Success · lift",object_r2:"Object R²",arm_r2:"Arm R²",arm_distance_rho:"Arm distance",lambda_min1:"Smallest eigenvalue · lag 1"};
const pretty=k=>names[k]||k.replace("align","Alignment · lag ");
const label=k=>[...k].map(a=>arms[$("env").value][a]).join(" − ");
function set(id,vals,fn){const s=$(id);s.replaceChildren();for(const k of new Set(vals))s.add(new Option(k?fn(k):"All",k))}
function change(){const r=rows.filter(x=>x.study===$("env").value);set("method",["",...r.map(x=>x.key)],label);set("signal",["",...r.map(x=>x.signal)],pretty);$("filter").value="";render()}
function render(){const s=$("env").value,k=$("method").value,m=$("signal").value,q=$("filter").value.trim().toLowerCase();
const show=rows.filter(x=>x.study===s&&(!k||x.key===k)&&(!m||x.signal===m)&&(pretty(x.target)+" "+x.target).toLowerCase().includes(q));
$("status").textContent=show.length+" matching estimates";$("matches").replaceChildren();
for(const x of show){const tr=document.createElement("tr");
function fmt(b){const f=n=>x[n]?Number(x[n]).toFixed(3):"—"; return f(b)+" ["+f(b+"_lo")+", "+f(b+"_hi")+"]"}
for(const v of [label(x.key),pretty(x.signal),pretty(x.target),x.n,x.x_unique+" / "+x.y_unique,fmt("pearson"),fmt("spearman")]){const cell=document.createElement("td");cell.textContent=v;tr.appendChild(cell)}$("matches").appendChild(tr)}}
set("env",["Cube","PushT","Synthetic"],x=>x);$("env").onchange=change;$("signal").onchange=render;$("method").onchange=render;$("filter").oninput=render;change();$("method").value="LA";$("signal").value="neg_energy";render()
</script>"""


def main():
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    content = md.render((O / "RESULTS.md").read_text())
    nav = []

    def anchor(m):
        i = len(nav) + 1
        nav.append(
            f'<a href="#s{i}">{i} · '
            + [
                "Evidence",
                "Spectra",
                "Energy",
                "Timing",
                "Controls",
                "Planning",
                "Decision",
                "Explore",
            ][i - 1]
            + "</a>"
        )
        return f'<h2 id="s{i}">{m[1]}</h2>'

    content = re.sub("<h2>(.*?)</h2>", anchor, content)
    content = content.replace("<table>", '<div class="scroll"><table>').replace(
        "</table>", "</table></div>"
    )
    with (O / "correlations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 652 and content.count("<img ") == 10
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Object information · Cross-environment review</title><style>'
        + style
        + "</style><header>WORLD MODELS &nbsp; / &nbsp; RESEARCH REVIEW &nbsp; / &nbsp; 17 DEC 2026</header><main><nav>"
        + "".join(nav)
        + "</nav>"
        + content
        + controls.replace("DATA", json.dumps(rows, separators=(",", ":")))
        + "</main></html>\n"
    )
    for link in re.findall(r'(?:src|href)="(.*?)"', page):
        assert link.startswith("#") or (O / link).is_file(), link
    (O / "review.html").write_text(page)


if __name__ == "__main__":
    main()
