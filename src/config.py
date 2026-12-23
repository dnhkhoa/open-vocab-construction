import json
from pathlib import Path

from .contracts import Prompt, PromptSet

ROOT = Path(__file__).resolve().parents[1]


def load_prompts(version):
    if version not in {"v2", "v3"}:
        raise ValueError(f"Unsupported prompt set: {version}")
    config = json.loads((ROOT / "configs/taxonomy.json").read_text())
    overrides = config["prompt_v3_overrides"] if version == "v3" else {}
    return PromptSet(version, tuple(Prompt(key, label, overrides.get(str(key), text), eligible)
                                    for key, label, text, eligible in config["categories"] if text))
