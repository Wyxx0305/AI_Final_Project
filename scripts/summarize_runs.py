"""Collect every run in outputs/runs/ into one table (outputs/results.csv + printed markdown).

Usage: python scripts/summarize_runs.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plantshift.utils import OUTPUT_ROOT, load_json  # noqa: E402


def main():
    rows = []
    for run_dir in sorted((OUTPUT_ROOT / "runs").iterdir()):
        if not (run_dir / "summary.json").exists():
            continue
        cfg, s = load_json(run_dir / "config.json"), load_json(run_dir / "summary.json")
        lab, field = s["plantvillage_test"], s["plantdoc_test"]
        rows.append({
            "run": run_dir.name,
            "train_data": (f"PlantDoc {cfg['fewshot']}-shot" if cfg.get("fewshot") else
                           f"PV {cfg['variant']}" + (" (leaf split)" if cfg.get("pv_split") == "leaf" else "")),
            "init": Path(cfg["init"]).parent.name if cfg.get("init") else "imagenet",
            "finetune": (("head" if cfg.get("freeze_backbone") else "full") + (", BN fixed" if cfg.get("bn_eval") else "")
                         if cfg.get("fewshot") else ""),
            "aug": cfg["aug"],
            "seed": cfg["seed"],
            "lab_acc": round(lab["accuracy"], 4),
            "field_acc": round(field["accuracy"], 4),
            "field_macro_f1": round(field["macro_f1"], 4),
            "gap": round(lab["accuracy"] - field["accuracy"], 4),
        })
    if not rows:
        sys.exit("No finished runs yet.")

    with open(OUTPUT_ROOT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")


if __name__ == "__main__":
    main()
