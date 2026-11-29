"""Keep an Optuna config only when it clearly beat its default on inner CV.

Optuna tunes on two inner folds, which is noisy. If the best trial is within
0.0008 of the enqueued default trial we keep the default (simpler, less
selection noise). Writes the surviving overrides to experiments/zoo_params.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

MIN_GAIN = 0.0008


def main() -> None:
    kept: dict[str, dict] = {}
    for path in sorted(C.EXPERIMENTS.glob("tuning_optuna_*.json")):
        obj = json.loads(path.read_text())
        name = obj["model"]
        best = obj["best_value"]
        default = None
        for t in obj["trials"]:
            if t.get("number") == 0:
                default = t.get("value")
                break
        if default is None:
            print(f"{name}: no default trial value, skipping")
            continue
        gain = float(default) - float(best)
        if gain > MIN_GAIN:
            kept[name] = obj["best_params"]
            print(f"{name}: keep tuned (gain {gain:+.5f}) {obj['best_params']}")
        else:
            print(f"{name}: keep default (tuned gain only {gain:+.5f})")
    path = C.EXPERIMENTS / "zoo_params.json"
    path.write_text(json.dumps(kept, indent=2))
    print(f"\nwrote {path} with {len(kept)} overrides")


if __name__ == "__main__":
    main()
