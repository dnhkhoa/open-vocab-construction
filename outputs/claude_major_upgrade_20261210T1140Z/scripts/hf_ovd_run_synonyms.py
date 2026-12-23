"""Same runner as hf_ovd_run.py, but with UNSEEN wordings for the positive classes (no_* prompts unchanged).
Checks whether fine-tuning tied the model to the exact training phrases (loss of open-vocabulary
behaviour) or whether it still responds to synonyms. VAL only; evaluated with eval_runs.py."""
import dataclasses, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_ovd_run as H  # noqa: E402

SYN = {"person": "worker", "hardhat": "hard hat", "vest": "high-visibility vest", "mask": "face mask",
       "gloves": "work gloves", "boots": "work boots", "goggles": "protective eyewear",
       "safety_cone": "orange traffic cone", "machinery": "excavator or heavy equipment", "vehicle": "truck or car"}
_orig = H.load_prompts


def load_prompts(version):
    ps = _orig(version)
    return dataclasses.replace(ps, entries=tuple(dataclasses.replace(p, text=SYN.get(p.label, p.text)) for p in ps.entries))


H.load_prompts = load_prompts
if __name__ == "__main__":
    print({p.label: p.text for p in load_prompts("v3").entries}, flush=True)
    H.main()
