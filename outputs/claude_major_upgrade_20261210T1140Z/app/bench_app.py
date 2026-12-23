"""End-to-end latency of the image flow (decode -> detector -> [SAM 2] -> person states -> render)
through the same analyzer object the app uses, without HTTP. Fixed 30-image sample (10 per
source, chosen by SHA-256 of record_id), 3 warm-up calls per (profile, masks) excluded,
each measured image once, one model load per profile. Also records the detector-only time.
"""
import argparse, hashlib, json, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2])); sys.path.insert(0, str(HERE))
import torch  # noqa: E402
from upgrade_app import UpgradeAnalyzer  # noqa: E402


def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists(): raise SystemExit("exists")
    val = json.loads((a.dataset / "annotations/instances_val.json").read_text())
    by = {}
    for im in val["images"]:
        by.setdefault(im["source"], []).append(im)
    sample = []
    for src in sorted(by):
        sample += sorted(by[src], key=lambda i: hashlib.sha256(i["record_id"].encode()).hexdigest())[:10]
    bodies = [(im["record_id"], (a.dataset / im["file_name"]).read_bytes()) for im in sample]
    warm = bodies[:3]
    res = {"sample": [r for r, _ in bodies], "gpu": torch.cuda.get_device_name(0), "runs": {}}
    for prof in a.profiles:
        an = UpgradeAnalyzer("cuda:0")
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter(); first = an.process(warm[0][1], prof, False)
        res["runs"][f"{prof}|first_call"] = {"server_work_ms": first["timing"]["server_work_ms"],
                                             "includes_model_load": True}
        for masks in (False, True):
            for _, b in warm: an.process(b, prof, masks)
            torch.cuda.reset_peak_memory_stats()
            T = [an.process(b, prof, masks)["timing"] for _, b in bodies]
            key = f"{prof}|sam2={'on' if masks else 'off'}"
            res["runs"][key] = {k: {"median": statistics.median([t[k] for t in T]), "p95": pct([t[k] for t in T], .95)}
                                for k in ("detector_ms", "segmenter_ms", "server_work_ms", "decode_ms", "render_ms")}
            res["runs"][key]["n"] = len(T)
            res["runs"][key]["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2 ** 20
            res["runs"][key]["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2 ** 20
            print(key, json.dumps(res["runs"][key]), flush=True)
        del an; torch.cuda.empty_cache()
    a.output.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
