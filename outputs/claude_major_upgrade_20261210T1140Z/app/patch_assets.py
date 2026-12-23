"""Copy the app assets into app/assets and add the upgrade profile + person-state panel."""
import json, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
cfg = json.loads((dst.parent / "upgrade_config.json").read_text(encoding="utf-8"))
shutil.copytree(src, dst, dirs_exist_ok=False, ignore=shutil.ignore_patterns("__pycache__"))
html = (dst / "index.html").read_text(encoding="utf-8")
opts = "".join(f'\n            <option value="{k}">{v["label"]}</option>' for k, v in cfg["app_profiles"].items())
html = html.replace('<option value="dino">Grounding DINO</option>', '<option value="dino">Grounding DINO</option>' + opts, 1)
html = html.replace('<div id="labels" class="labels"></div>',
                    '<div id="labels" class="labels"></div>\n          <div id="persons" class="labels" hidden></div>', 1)
assert opts in html and 'id="persons"' in html
(dst / "index.html").write_text(html, encoding="utf-8")
js = (dst / "app.js").read_text(encoding="utf-8")
anchor = "  const timings = byId(\"timings\");"
add = """  const persons = byId("persons");
  persons.replaceChildren();
  const states = prediction.person_ppe_states || null;
  persons.hidden = !states;
  if (states) {
    const vi = {has_ppe: "có", missing_candidate: "nghi thiếu, cần xác nhận", insufficient_evidence: "chưa đủ bằng chứng"};
    const head = document.createElement("p");
    head.textContent = "Trạng thái PPE theo người (" + states.length + " người):";
    persons.append(head);
    states.forEach((p, i) => {
      const item = document.createElement("span");
      const pr = (s) => s.priority === "high" ? " (ưu tiên)" : "";
      item.textContent = "Người " + (i + 1) + " · mũ: " + vi[p.hardhat.state] + pr(p.hardhat) + " · áo: " + vi[p.vest.state] + pr(p.vest);
      item.title = "mũ: " + p.hardhat.reason + " | áo: " + p.vest.reason;
      if (p.hardhat.state === "missing_candidate" || p.vest.state === "missing_candidate") item.classList.add("review");
      persons.append(item);
    });
  }
"""
assert js.count(anchor) == 1
js = js.replace(anchor, add + anchor)
js = js.replace('["Detection", t.detector_ms],', '["Detection", t.detector_ms], ["Trạng thái theo người", t.person_state_ms || 0],')
(dst / "app.js").write_text(js, encoding="utf-8")
print("assets patched")
