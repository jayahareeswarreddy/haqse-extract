"""Build the static results explorer: one HTML page, no server, no external files.

    python explorer/build.py results/v3 explorer_out/index.html

For every hand-written test message it shows the correct answer next to what the untuned model, v2 and
v3 returned, with mistakes marked. It displays recorded results; it does not run the model.
The results folder holds base.json, v2.json and v3.json written by evaluate.py.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import lenient_parse  # noqa: E402
from schema import FIELDS  # noqa: E402

SETS = (("test_v3", "Final test (50)"), ("test_final", "Development set B (32)"), ("test", "Development set A (37)"))
MODELS = (("untuned", "base"), ("v2", "v2"), ("v3", "v3"))


def load(folder, name):
    return json.loads((Path(folder) / f"{name}.json").read_text(encoding="utf-8"))["results"]


def build(results_dir, out_path):
    runs = {key: load(results_dir, name) for key, name in MODELS}
    cases = []
    for split, title in SETS:
        examples = {key: runs[key][split]["examples"] for key, _ in MODELS}
        for i, first in enumerate(examples["untuned"]):
            row = {"id": first["id"], "set": title, "lang": first["lang"], "probe": first["probe"], "text": first["text"], "gold": first["gold"]}
            for key, _ in MODELS:
                assert examples[key][i]["id"] == first["id"]
                row[key] = lenient_parse(examples[key][i]["output"]) or {f: "unreadable" for f in FIELDS}
            cases.append(row)
    summary = {split: {key: runs[key][split]["summary"] for key, _ in MODELS} for split, _ in SETS}
    html = TEMPLATE.replace("__DATA__", json.dumps({"cases": cases, "summary": summary, "fields": FIELDS,
                                                   "sets": [t for _, t in SETS], "headline": SETS[0][0]}, ensure_ascii=False))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(html, encoding="utf-8")
    print(f"wrote {out_path}: {len(cases)} cases")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HaqSe-Extract results explorer</title>
<style>
:root{--ink:#1d2430;--mute:#667085;--line:#e3e6ea;--bg:#f7f8f5;--ok:#1f7a4d;--okbg:#e8f4ee;--bad:#b3261e;--badbg:#fbeceb;--acc:#1f5f8b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 20px 64px}h1{font-size:28px;margin:0 0 6px}
.lead{color:var(--mute);margin:0 0 20px;max-width:70ch}.note{background:#fff;border:1px solid var(--line);border-left:4px solid var(--acc);padding:12px 14px;border-radius:6px;margin:0 0 20px;font-size:14px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:0 0 24px}
.stat{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 14px}.stat b{display:block;font-size:26px}.stat span{color:var(--mute);font-size:13px}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 16px}button{font:inherit;border:1px solid var(--line);background:#fff;border-radius:999px;padding:6px 14px;cursor:pointer}
button[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px;margin:0 0 14px}.text{font-size:17px;margin:0 0 6px}
.tags{font-size:12px;color:var(--mute);margin:0 0 10px}table{width:100%;border-collapse:collapse;font-size:14px;table-layout:fixed}
th,td{text-align:left;padding:5px 8px;border-top:1px solid var(--line);vertical-align:top;overflow-wrap:anywhere}th{color:var(--mute);font-weight:600;border-top:0}
td.f{color:var(--mute)}.ok{background:var(--okbg);color:var(--ok)}.bad{background:var(--badbg);color:var(--bad);font-weight:600}.null{color:#98a2b3;font-style:italic}
.flag{font-size:11px;text-transform:uppercase;letter-spacing:.04em;margin-left:6px}.legend{font-size:13px;color:var(--mute);margin:0 0 16px}
.sc{font-size:13px;color:var(--mute);margin:8px 0 0}@media(max-width:620px){th:nth-child(3),td:nth-child(3){display:none}}th:first-child,td:first-child{width:23%}
</style></head><body><main>
<h1>HaqSe-Extract results explorer</h1>
<p class="lead">A fine-tuned model reads a short message in English or Hindi and returns the facts the person <em>states</em>, leaving out everything the message does not say. Pick any hand-written test message to see the correct answer next to what the untuned model, the previous version (v2) and the current one (v3) returned.</p>
<div class="note"><b>These are recorded results, not a live model.</b> They come from the evaluation runs in the project repository. The model itself is a small adapter you can run on your own machine.</div>
<div class="stats" id="stats"></div>
<div class="bar" id="bar"></div>
<p class="legend"><span class="ok">&nbsp;correct&nbsp;</span> &nbsp; <span class="bad">&nbsp;wrong&nbsp;</span> &nbsp; <i class="null">not stated</i> = null. "INVENTED" means the model filled in a value the message never states.</p>
<div id="list"></div>
</main>
<script>
const D=__DATA__;
const pct=x=>(100*x).toFixed(1)+"%";
const H=D.summary[D.headline];
const stat=(label,key)=>`<div class="stat"><span>${label}</span><b>${pct(H.v3[key])}</b><span>v2: ${pct(H.v2[key])} · untuned: ${pct(H.untuned[key])}</span></div>`;
document.getElementById("stats").innerHTML=
 stat("all fields right (final test, 50 messages)","exact_match")+stat("individual fields right","field_accuracy")+
 stat("invented a value (lower is better)","hallucination_rate")+stat("reply is valid JSON, known keys only","strict_valid_rate");
const sets=["All",...D.sets],langs=["Any language","en","hi"];
let st={set:"All",lang:"Any language"};
function bar(){const h=document.getElementById("bar");h.innerHTML="";
 let first=true;for(const [k,opts] of [["set",sets],["lang",langs]]){if(!first){const g=document.createElement("span");g.style.width="18px";h.appendChild(g);}first=false;for(const o of opts){const b=document.createElement("button");b.textContent=o==="en"?"English":o==="hi"?"Hindi":o;
  b.setAttribute("aria-pressed",st[k]===o);b.onclick=()=>{st[k]=o;bar();list()};h.appendChild(b);}}}
const show=v=>v===null||v===undefined?'<span class="null">not stated</span>':String(v);
function cell(g,p){const okv=g===p||(g!==null&&p!==null&&String(g)===String(p));
 if(okv)return `<td class="ok">${show(p)}</td>`;
 const inv=g===null&&p!==null;return `<td class="bad">${show(p)}${inv?'<span class="flag">invented</span>':''}</td>`;}
function list(){const el=document.getElementById("list");el.innerHTML="";
 for(const c of D.cases){if(st.set!=="All"&&c.set!==st.set)continue;if(st.lang!=="Any language"&&c.lang!==st.lang)continue;
  const rows=D.fields.map(k=>`<tr><td class="f">${k}</td><td>${show(c.gold[k])}</td>${cell(c.gold[k],c.untuned[k])}${cell(c.gold[k],c.v2[k])}${cell(c.gold[k],c.v3[k])}</tr>`).join("");
  el.insertAdjacentHTML("beforeend",`<div class="card"><p class="text" lang="${c.lang}">${c.text.replace(/</g,"&lt;")}</p><p class="tags">${c.set} · ${c.lang==="hi"?"Hindi":"English"} · tests: ${c.probe}</p>
  <table><tr><th>field</th><th>correct answer</th><th>untuned</th><th>v2</th><th>v3</th></tr>${rows}</table></div>`);}}
bar();list();
</script></body></html>
"""

if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
