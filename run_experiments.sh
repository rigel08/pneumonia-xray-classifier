#!/usr/bin/env bash
# Reproduces every experiment in the README: 5 seeds of the main model + 4 ablations.
# About 80-90 minutes on an Apple M2. Each run: train, then evaluate on the test set.
#   bash run_experiments.sh
set -euo pipefail

run() {  # run <run-name> [extra train.py flags...]
  local name=$1; shift
  if [[ -f "results/runs/$name/metrics.json" ]]; then echo "== $name: already done, skipping"; return; fi
  echo "== $name"
  python -m src.train --run-name "$name" "$@" 2>&1 | grep -v Warning | tee "results/runs_$name.log"
  mkdir -p "results/runs/$name" && mv "results/runs_$name.log" "results/runs/$name/train_log.txt"
  python -m src.evaluate --run-name "$name" 2>&1 | grep -v Warning
}

# Main model, 5 random seeds: how much do results move just from randomness?
for seed in 42 0 1 2 3; do
  run "resnet18_seed$seed" --seed "$seed"
done

# Ablations (seed 42): change one thing at a time and measure what it was worth.
run resnet18_scratch    --no-pretrained     # no ImageNet pretraining
run resnet18_noweight   --no-class-weight   # no pos_weight for class imbalance
run resnet18_size128    --size 128          # smaller images
run efficientnet_b0     --arch efficientnet_b0

# Shortcut tests (occlusion and masking) on each seed, about 4 minutes each
for seed in 42 0 1 2 3; do python -m src.shortcut --run-name "resnet18_seed$seed"; done
python -m src.gradcam

python -m src.summarize
