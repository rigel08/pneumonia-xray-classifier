"""Collect every run's metrics.json into one table.

    python -m src.summarize

Writes results/summary.csv (one row per run) and results/summary.md (the tables behind the README):
the main model as mean ± standard deviation over seeds, each ablation next to the seed-42 main
model it differs from by exactly one setting, and the shortcut tests for every run that has them.
"""
import glob
import json

import pandas as pd


def load_runs():
    rows = []
    for path in sorted(glob.glob("results/runs/*/metrics.json")):
        m = json.load(open(path))
        chosen, default = m["test_at_chosen_threshold"], m["test_at_default_threshold"]
        rows.append({
            "run": m["run_name"], "arch": m["arch"], "pretrained": m["pretrained"],
            "class_weight": m["class_weight"], "size": m["image_size"], "seed": m["seed"],
            "best_epoch": m["best_epoch"], "val_auc": m["val_auc"], "test_auc": m["test_auc"],
            "threshold": chosen["threshold"],
            "sensitivity": chosen["sensitivity"], "specificity": chosen["specificity"],
            "fn": chosen["fn"], "fp": chosen["fp"],
            "sensitivity@0.5": default["sensitivity"], "specificity@0.5": default["specificity"],
        })
    return pd.DataFrame(rows)


def load_shortcut():
    """One row per run that has a shortcut.json: what happens when image regions are hidden."""
    rows = []
    for path in sorted(glob.glob("results/runs/*/shortcut.json")):
        r = json.load(open(path))
        m = r["masking"]
        rows.append({
            "run": path.split("/")[-2],
            "auc": m["base"]["auc"], "auc_border_masked": m["border"]["auc"],
            "auc_centre_masked": m["center"]["auc"],
            "spec_border_masked": m["border"]["specificity"],
            "sens_centre_masked": m["center"]["sensitivity"],
            "gradcam_border_share_pneumonia": r["gradcam_border_share_mean"]["pneumonia images"],
            "occlusion_border_share_tp": r["occlusion_border_share_of_positive_drop"]["true positives"],
        })
    return pd.DataFrame(rows)


def main():
    df = load_runs()
    df.to_csv("results/summary.csv", index=False)
    metrics = ["test_auc", "sensitivity", "specificity", "fn", "fp", "threshold"]

    seeds = df[df.run.str.match(r"resnet18_seed\d+$")]
    seed_table = seeds.set_index("run")[["seed", "val_auc"] + metrics]
    spread = pd.DataFrame({"mean": seeds[["val_auc"] + metrics].mean(),
                           "sd": seeds[["val_auc"] + metrics].std(ddof=1),  # sample SD
                           "min": seeds[["val_auc"] + metrics].min(),
                           "max": seeds[["val_auc"] + metrics].max()})

    ablation_names = {"resnet18_seed42": "Main: ResNet18, pretrained, pos_weight, 224px",
                      "resnet18_scratch": "No ImageNet pretraining",
                      "resnet18_noweight": "No class weighting (pos_weight = 1)",
                      "resnet18_size128": "128px instead of 224px",
                      "efficientnet_b0": "EfficientNet-B0 instead of ResNet18"}
    ablations = df[df.run.isin(ablation_names)].set_index("run").loc[
        [r for r in ablation_names if r in set(df.run)]]
    ablations.insert(0, "change", [ablation_names[r] for r in ablations.index])
    ablation_table = ablations[["change", "best_epoch", "val_auc"] + metrics]

    with open("results/summary.md", "w") as f:
        f.write(f"## Seed variability ({len(seeds)} seeds, chosen threshold)\n\n")
        f.write(seed_table.round(4).to_markdown() + "\n\n")
        f.write(spread.round(4).to_markdown() + "\n\n")
        f.write("## Ablations (seed 42, chosen threshold)\n\n")
        f.write(ablation_table.round(4).to_markdown() + "\n")
    shortcut = load_shortcut()
    if len(shortcut):
        with open("results/summary.md", "a") as f:
            f.write(f"\n## Shortcut tests across seeds ({len(shortcut)} runs of src.shortcut)\n\n")
            f.write(shortcut.set_index("run").round(3).to_markdown() + "\n\n")
            numbers = shortcut.drop(columns="run")
            f.write(pd.DataFrame({"mean": numbers.mean(), "min": numbers.min(),
                                  "max": numbers.max()}).round(3).to_markdown() + "\n")
    print(open("results/summary.md").read())


if __name__ == "__main__":
    main()
