"""Drive the real page through the SSH tunnel: choose image -> pick profile/SAM 2 -> analyze ->
view result tab -> download JPEG and JSON. Records the page's own browser timing (upload->JSON)."""
import json, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:17071/"
inp, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
cases = [("pictor_ff5e64491aa95360.jpg", "llmdet_ft_person", False),              # cold load, small persons
         ("pictor_ff5e64491aa95360.jpg", "llmdet_ft_person", True),               # + SAM 2
         ("construction_ppe_9fc6602d3dc966d30a70.jpg", "llmdet_ft_person", True), # bent pose (known failure)
         ("construction_ppe_1737e64eb88a6a54b15d.jpg", "llmdet_ft_person", False),# small workers, excavator
         ("construction_ppe_2ab8e13b465cc1e218d1.jpg", "llmdet_ft_person", False),# GT: 4 persons without vest
         ("construction_ppe_17ab503c62fd8388f42a.jpg", "llmdet_ft_person", False),# crop check removed a false no-vest
         ("css_811798d1e0b228b7.jpg", "llmdet_ft_person", False),                 # empty corridor
         ("css_811798d1e0b228b7.jpg", "llmdet_person", False),                    # base model, comparison
         ("pictor_ff5e64491aa95360.jpg", "adaptive", False),                      # fast default unchanged
         ("css_811798d1e0b228b7.jpg", "adaptive", True)]
log = []
with sync_playwright() as p:
    b = p.chromium.launch(); page = b.new_page(accept_downloads=True, viewport={"width": 1400, "height": 1000})
    page.goto(URL)
    opts = page.eval_on_selector_all("#profile option", "els => els.map(e => [e.value, e.textContent])")
    log.append({"profile_options": opts, "default_profile": page.eval_on_selector("#profile", "e => e.value")})
    for k, (img, prof, masks) in enumerate(cases):
        page.set_input_files("#photo", str(inp / img))
        page.select_option("#profile", prof)
        if page.is_checked("#masks") != masks: page.click("#masks")
        t = time.perf_counter(); page.click("#analyze")
        page.wait_for_selector("#output:not([hidden])", timeout=180000)
        page.wait_for_function("() => !document.getElementById('analyze').disabled", timeout=180000)
        wall = (time.perf_counter() - t) * 1000
        status = page.inner_text("#status")
        row = {"case": k + 1, "image": img, "profile": prof, "sam2": masks, "wall_ms_playwright": round(wall),
               "status": status, "boxes": page.inner_text("#detection-count"), "masks": page.inner_text("#mask-count"),
               "review": page.inner_text("#review-count"), "labels": page.inner_text("#labels"),
               "persons": page.inner_text("#persons") if page.is_visible("#persons") else None,
               "timings": page.inner_text("#timings")}
        page.click("#result-tab")
        stem = f"{k + 1:02d}_{prof}_{'sam2' if masks else 'nomask'}_{Path(img).stem}"
        page.screenshot(path=str(out / f"{stem}_page.png"), full_page=True)
        with page.expect_download() as d1: page.click("#download-image")
        d1.value.save_as(out / f"{stem}.jpg")
        with page.expect_download() as d2: page.click("#download-json")
        d2.value.save_as(out / f"{stem}.json")
        j = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))
        pred = j.get("prediction", j)
        row.update({"json_detector": pred.get("detector"), "json_boxes": len(pred["detections"]),
                    "json_masks": len(pred["masks"]), "mask_ids_link_ok": {m["detection_id"] for m in pred["masks"]} <= {d["detection_id"] for d in pred["detections"]},
                    "json_person_states": len(pred.get("person_ppe_states") or []),
                    "vest_crop_check": pred.get("vest_crop_check"),
                    "states": [(q["hardhat"]["state"], q["vest"]["state"], q["vest"].get("crop_p_vest")) for q in (pred.get("person_ppe_states") or [])],
                    "server_timing": j.get("timing"),
                    "jpeg_bytes": (out / f"{stem}.jpg").stat().st_size})
        log.append(row); print(json.dumps(row, ensure_ascii=False)[:600], flush=True)
    b.close()
(out / "ui_test_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
