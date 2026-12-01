# LEARN.md: how this project works, file by file

Read the code in this order. Each section says what the file does, the reasoning behind every
design choice, and what would break if you changed it. The numbers quoted here come from
`results/` (main model: `resnet18_seed42`).

1. [`src/data.py`](#1-srcdatapy): getting images in
2. [`src/model.py`](#2-srcmodelpy): the network
3. [`src/train.py`](#3-srctrainpy): learning
4. [`src/evaluate.py`](#4-srcevaluatepy): judging it like a clinician would
5. [`src/gradcam.py`](#5-srcgradcampy): where it looks
6. [`src/shortcut.py`](#6-srcshortcutpy): is it cheating?
7. [`run_experiments.sh` + `src/summarize.py`](#7-run_experimentssh-and-srcsummarizepy): seeds and ablations
8. [`app.py`](#8-apppy), [`tests/`](#9-tests-and-ci)
9. [Exercises](#exercises)

---

## 1. `src/data.py`

**What it does.** Downloads PneumoniaMNIST (224 x 224 greyscale) via the `medmnist` package and
wraps it in PyTorch `DataLoader`s.

**`Grayscale(num_output_channels=3)`.** ResNet18's first conv layer was pretrained on RGB, so it
has weights shaped `(64, 3, 7, 7)`. Copying the grey channel three times lets us reuse those
weights unchanged. *If removed:* the model crashes with a channel mismatch (1 vs 3).

**ImageNet normalisation** (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). The
pretrained filters expect inputs on that scale. *If you used raw [0, 1] pixels:* training still
works, but the first epochs are spent re-adapting batch-norm statistics, and transfer is weaker.

**Augmentation: `RandomAffine(degrees=10, translate=0.05, scale=0.05)`, training only.**
Real X-rays vary in patient position and distance to the detector. Small random versions of
these make the model less sensitive to exact positioning, which is a form of regularisation.
*Why no horizontal flip:* the heart sits on the left. A flipped X-ray shows a condition
(dextrocardia) that is rare, so flipping teaches the model on unrealistic images. *Why only in
training:* evaluation must see each image exactly once, unchanged, or test numbers become random.

**`shuffle=True` only for training.** Shuffling stops each batch from being all one class.
Validation and test order does not matter, and a fixed order keeps `test_predictions.csv` row
`i` aligned with test image `i`.

**`num_workers=0`.** Data loads in the main process. The whole dataset is a 214 MB numpy array
already in memory, so extra worker processes would add start-up cost on macOS (which uses
`spawn`) for little gain.

## 2. `src/model.py`

**Transfer learning.** `resnet18(weights=IMAGENET1K_V1)` starts from weights learned on 1.2M
natural images. Early layers detect edges, blobs and textures, which are also useful for
X-rays. We replace only the last layer, `fc: 512 -> 1000`, with `512 -> 1`.

**One output, not two.** For a binary task, one logit `z` with `p = sigmoid(z)` is equivalent
to two-class softmax and makes the threshold story simpler: one number per image.

**Why ResNet18.** It is small (11M parameters, 45 MB), so it trains in about 10 minutes on an M2.
Residual connections (`output = F(x) + x`) let gradients flow through deep networks.
EfficientNet-B0 is included as an ablation (see `results/summary.md`).

**`get_device()`.** MPS = Apple-silicon GPU; CUDA = NVIDIA (Colab); otherwise CPU. The same code
runs everywhere.

## 3. `src/train.py`

**Loss: `BCEWithLogitsLoss(pos_weight=n_normal/n_pneumonia ≈ 0.347)`.**
Binary cross-entropy on the raw logit (more numerically stable than `sigmoid` followed by `BCELoss`).
Training has 3,494 pneumonia and 1,214 normal images. Without weighting, the loss is dominated by
pneumonia, and the model can lower it by leaning towards "pneumonia" for everything.
`pos_weight` multiplies the pneumonia term so both classes carry equal total weight.

*The obvious interview question:* "Missing pneumonia is worse, so why down-weight pneumonia?"
Because there are two separate jobs. **Training** should produce a good *ranking* (high AUC),
which means not ignoring either class. **The clinical preference** for sensitivity is applied
afterwards, explicitly, by choosing the threshold. Mixing the two makes both harder to reason about.
The ablation `resnet18_noweight` measures what the weighting is actually worth here.

**Optimiser: AdamW, lr 1e-4, weight decay 1e-4.** Adam adapts the step size per parameter;
the "W" means weight decay is applied directly to the weights rather than through the gradient,
which is the correct form for Adam. A small learning rate *fine-tunes* the pretrained weights.
*With lr 1e-2* you would wreck the pretrained features in the first few hundred steps.

**`model.train(training)` vs eval mode.** Batch-norm layers use the current batch's statistics
in training and the stored running averages in evaluation. *If you forgot `model.eval()`:*
test predictions would depend on which other images happened to share the batch.

**`torch.set_grad_enabled(training)`.** No gradient bookkeeping during validation: faster and
less memory.

**Best-epoch checkpointing on validation AUC.** Validation AUC peaked at epoch 8 and then dipped
(the training curves show the validation loss getting noisier). Saving only on improvement is
early stopping without stopping. *Why AUC, not loss or accuracy:* AUC does not depend on a
threshold, and we choose the threshold later.

**Seeds.** `set_seed` fixes Python, NumPy and PyTorch randomness (initial weights of the new
layer, shuffling, augmentation). MPS is still not bit-for-bit deterministic, which is why we run
five seeds and report the spread instead of trusting one run. The spread: test AUC
0.991 ± 0.002, specificity 0.932 ± 0.009, and a threshold anywhere from 0.73 to 0.97.

## 4. `src/evaluate.py`

**`predict` with `@torch.no_grad()`.** One sigmoid probability per image.

**The metrics** (`metrics_at_threshold`):

| Metric | Formula | Clinical question |
|---|---|---|
| Sensitivity (recall, TPR) | TP / (TP + FN) | Of the children with pneumonia, how many did we flag? |
| Specificity (TNR) | TN / (TN + FP) | Of the healthy children, how many did we correctly clear? |
| PPV (precision) | TP / (TP + FP) | If flagged, how likely is pneumonia? Depends on prevalence. |
| NPV | TN / (TN + FN) | If cleared, how likely is the child healthy? |
| ROC-AUC | area under TPR vs FPR | Probability that a random pneumonia image scores above a random normal one. Threshold-free. |

PPV and NPV change with prevalence: the test set is 62.5% pneumonia, while a real clinic might see
10%. Sensitivity and specificity do not depend on prevalence, which is why they are the headline
numbers.

**Choosing the threshold (`pick_threshold`).** `roc_curve` gives sensitivity for every possible
threshold. We take the **highest** threshold whose **validation** sensitivity is ≥ 0.95.
Highest, because raising the threshold only ever removes positives, so the highest threshold
that still meets the sensitivity target has the best specificity. `drop_intermediate=False`
keeps every candidate threshold; the unit test caught that sklearn's default can skip the exact
one we want.

*Why validation, never test:* if you tune the threshold on test, the test numbers measure how
well you fit the test set, not how the model will do on new patients.

*Why the threshold ended up at 0.922, not below 0.5:* the model is very confident. Nearly all
pneumonia images score close to 1.0, so the threshold can rise a long way before any of them
drop below it. Compared with 0.5, it removes about half the false alarms on test for 2 more
missed cases.

**Bootstrap confidence intervals.** Resample the 624 test images *with replacement* 1,000
times, recompute each metric, and take the 2.5th and 97.5th percentiles. This shows how much the
number could move with a different sample of patients. Specificity's interval is wide because
it rests on only 234 normal images.

## 5. `src/gradcam.py`

**Grad-CAM in four lines** (inside `__call__`):
1. Forward pass; a *forward hook* on `layer4` saves its output `A`: 512 feature maps of 7 x 7.
2. `logit.backward()`; a *tensor hook* saves `dlogit/dA`, the same shape.
3. `weights = gradients.mean(dim=(2, 3))`: one importance number per feature map
   (global-average-pooled gradient).
4. `cam = ReLU(sum_k weights_k * A_k)`, upsampled to 224 x 224 and scaled to [0, 1].

*Why `layer4`:* the deepest conv layer has the most class-specific features while still keeping
a spatial grid. *Why ReLU:* we only want regions that push towards pneumonia; negative values
argue against it. *Limitation:* 7 x 7 is coarse; each cell covers 32 x 32 pixels.

**`pick_examples`** shows the most confident example from each confusion-matrix cell, so the
figure includes failures. Showing only successes is the most common way explainability figures
mislead.

## 6. `src/shortcut.py`

The Grad-CAM figure showed heat on ECG electrodes for two hand-picked images. Two images prove
nothing, so this file measures the question on the **whole** test set, and we ran it on several
seeds (README table):

* **Occlusion map.** Grey out each 32 x 32 cell in turn and record the drop in the *logit*.
  Logits, because probabilities near 1.0 barely move even when the evidence changes a lot.
  In true positives, 71% to 86% of the positive evidence comes from inner cells.
* **Grad-CAM border share.** On pneumonia images, 36% to 40% of the heat lies in the border,
  below the 49% an even spread would give.
* **Masking test.** Grey out the outer border (49% of the area) or a central square of equal area.
  With the border greyed, specificity falls to between 0.11 and 0.36 in all five seeds: the model
  calls most normals pneumonia. With the centre greyed it ranges from 0.08 to 0.99. AUC with the
  border greyed is 0.870 to 0.968; with the centre greyed, 0.929 to 0.967.

*The honest reading:* the first two tests point to the lungs, the third says the borders matter
about as much as the centre, or more. They disagree because they ask different questions: one
small patch removes little information, while half the image removes a lot and creates an
unnatural input (large flat grey can look like opacity). So the conclusion is **fragility**, not
a proven shortcut.

*What one seed would have told you:* seed 42 alone showed a dramatic centre-versus-border gap in
sensitivity that the other seeds did not repeat. Repeat an analysis before you build a story on it.

## 7. `run_experiments.sh` and `src/summarize.py`

**Seeds.** The main model is trained five times with different seeds. The spread
(`results/summary.md`) tells you which differences between models are real. If two settings
differ by less than the seed-to-seed spread, you cannot claim one is better.

**What came out.** Only removing pretraining fell clearly outside the seed spread (AUC 0.977,
specificity 0.868). The other three changes did not.

**Ablations.** Each one changes exactly one thing from the main model: pretraining off, class
weight off, 128 px instead of 224 px, EfficientNet-B0 instead of ResNet18. Changing two things
at once would make it impossible to say which caused the difference.

## 8. `app.py`

A Gradio interface: upload an image, then greyscale → resize → the same eval transform → model →
probability, the decision at the chosen threshold, and a Grad-CAM overlay. The threshold is read
from `metrics.json`, so the demo uses the same operating point as the README.

## 9. `tests/` and CI

`pytest -q` runs 12 tests with no data download. One loads the committed demo weights and checks
the decision on each example X-ray; the others need no weights: hand-counted
confusion-matrix metrics, the threshold rule, bootstrap intervals bracketing the estimate,
transform shapes, model output shapes, Grad-CAM heatmap shape and range, and the mask areas.
`.github/workflows/tests.yml` runs them on every push. The threshold test found a real bug,
described in section 4.

---

## Exercises

Exercises 3 and 4 overwrite files in `results/runs/resnet18_seed42/`. Rerun the command without
your change afterwards to restore them.

1. **Flip on.** Add `transforms.RandomHorizontalFlip()` to training, retrain with a new
   `--run-name`, and compare with the seed spread. *Likely:* a change smaller than the seed spread. That makes
   it a domain-knowledge choice, not a performance one, and you should be able to say so.
2. **Tune the threshold on test (then undo it).** Call `pick_threshold(test_labels, test_probs, 0.95)`.
   *Expect:* test sensitivity lands at about 0.95 exactly, and specificity looks better than
   the honest number. That optimism is exactly the leak you avoided.
3. **Change the target.** `python -m src.evaluate --target-sensitivity 0.99`, then 0.90. Track FN
   and FP. *Expect:* each step trades missed cases for false alarms. Write down which you would
   choose for a triage tool and why.
4. **Blur instead of grey.** In `shortcut.py`, replace the grey fill with a heavily blurred copy
   of the image. *Check:* do the masking results change? If specificity stops collapsing, the grey fill
   itself was causing much of the effect.
5. **Prevalence.** Using `test_predictions.csv`, subsample the pneumonia rows to 10% prevalence
   and recompute PPV. *Expect:* sensitivity and specificity stay the same, but PPV drops sharply.
   This is why a flag's meaning depends on the clinic.
