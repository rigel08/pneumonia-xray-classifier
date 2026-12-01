# ShortcutCheck

**A 0.991-AUC child pneumonia detector, stress-tested: some heatmaps land on ECG electrode stickers,
and hiding the image border wrecks its specificity.**

![Left: test AUC across five seeds and four ablations. Right: specificity falls from about 0.93 to 0.11-0.36 in every seed when the image border is greyed out.](results/headline.png)

A paediatric chest X-ray pneumonia classifier (PyTorch, ImageNet-pretrained ResNet18) built to
answer a harder question than "how accurate is it?": **what is it actually relying on?**

| Mean of 5 seeds, 624 held-out test images | |
|---|---:|
| ROC-AUC | **0.991** (SD 0.002) |
| Sensitivity | **0.981** |
| Specificity | **0.932** |
| Specificity with the image border greyed out | **0.11 to 0.36** |

**What this shows, and what it does not.** On a few confident cases Grad-CAM lights up ECG electrode
stickers. Sicker children are more likely to wear monitoring leads, so this is a plausible
**shortcut**. It is a suspicion, not a proven fact: averaged over all test images the heatmaps and
small-patch occlusion mostly point to the central lung region, no electrode labels exist to measure
the link, and greying the *centre* also collapses specificity in some seeds. What is established is
that the models are **fragile** to what happens around the lungs. [Details](#does-the-model-use-shortcuts).

> **Not for clinical use.** A research and learning project, not a medical device.
> See the [model card](MODEL_CARD.md).

## Demo

```bash
bash demo.sh
```

Needs Python 3.11+. The first run creates `.venv` and installs the requirements; the model weights
and four example X-rays are in the repo, so no training or data download is needed. Pick an example
or upload an image, and you get the decision, the score and a Grad-CAM overlay.

![The demo flagging a pneumonia X-ray, with Grad-CAM heat over the electrode stickers](docs/demo.png)

## The problem

Pneumonia is a leading cause of death in children under five. Reading chest X-rays needs a
radiologist, and in many places there are not enough of them. A model could **triage**: flag
likely-pneumonia images for priority review.

The two errors do not cost the same. A **missed pneumonia** can mean a sick child is sent home; a
**false alarm** costs a clinician an extra look. So the model is judged mainly on **sensitivity**,
with **specificity** kept high enough for the flags to stay useful.

## Data

[PneumoniaMNIST](https://medmnist.com/) (MedMNIST v2), 224 x 224 greyscale, built from the
Kermany et al. (2018) dataset from Guangzhou Women and Children's Medical Center (ages 1 to 5).
It downloads automatically, with no account.

| Split | Images | Normal | Pneumonia | % pneumonia |
|---|---:|---:|---:|---:|
| Train | 4,708 | 1,214 | 3,494 | 74.2 |
| Validation | 524 | 135 | 389 | 74.2 |
| Test | 624 | 234 | 390 | 62.5 |

*Optional upgrade:* the full-resolution
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
dataset on Kaggle (free account needed).

## Method

| Choice | What and why |
|---|---|
| Model | ResNet18 pretrained on ImageNet, final layer replaced with one output (pneumonia logit). |
| Input | Greyscale copied to 3 channels, ImageNet normalisation, matching the pretrained weights. |
| Augmentation | Rotation up to 10 degrees, 5% shift, 5% zoom. **No horizontal flip**: it would move the heart to the wrong side. |
| Imbalance | `BCEWithLogitsLoss(pos_weight = n_normal / n_pneumonia ≈ 0.35)`. |
| Training | AdamW, lr 1e-4, weight decay 1e-4, batch 32, 10 epochs, all layers fine-tuned; keep the best epoch by validation ROC-AUC. |
| Threshold | Chosen on **validation** only: the highest threshold with sensitivity ≥ 0.95. |
| Uncertainty | Bootstrap 95% intervals on test (1,000 resamples) and spread over 5 seeds. |
| Explainability | Grad-CAM implemented from scratch, plus occlusion and region-masking tests on all test images. |

## Results

### Five seeds

| Seed | Test AUC | Threshold | Sensitivity | Specificity | Missed (of 390) | False alarms (of 234) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.9885 | 0.922 | 0.987 | 0.919 | 5 | 19 |
| 0 | 0.9936 | 0.974 | 0.985 | 0.936 | 6 | 15 |
| 1 | 0.9925 | 0.961 | 0.974 | 0.936 | 10 | 15 |
| 2 | 0.9912 | 0.944 | 0.977 | 0.940 | 9 | 14 |
| 3 | 0.9906 | 0.732 | 0.979 | 0.927 | 8 | 17 |
| **Mean ± SD** | **0.991 ± 0.002** | 0.91 ± 0.10 | **0.981 ± 0.005** | **0.932 ± 0.009** | 7.6 | 16 |

Ranking quality is stable across seeds. **The threshold is not**: it ranges from 0.73 to 0.97, so
it belongs to one trained model and has to be re-chosen after every retraining.

### One model in detail (seed 42)

Seed 42 was fixed as the main model before the other seeds were run. It happens to have the lowest
test AUC of the five. Test ROC-AUC 0.988 (95% CI 0.980 to 0.996).

| Metric | Threshold 0.5 | Threshold 0.922 (chosen on validation) |
|---|---:|---:|
| Sensitivity | 0.992 | **0.987** (CI 0.975 to 0.997) |
| Specificity | 0.825 | **0.919** (CI 0.884 to 0.951) |
| PPV | 0.904 | 0.953 |
| NPV | 0.985 | 0.977 |
| Accuracy | 0.929 | 0.962 |
| Missed pneumonia | 3 | 5 |
| False alarms | 41 | 19 |

<p>
<img src="results/runs/resnet18_seed42/confusion_matrix.png" width="62%">
<img src="results/runs/resnet18_seed42/roc_curve.png" width="34%">
</p>

The chosen threshold is **higher** than 0.5 because the rule asks for the best specificity that
still keeps 95% sensitivity, and the model scores nearly all pneumonia cases close to 1.0. It
cuts false alarms from 41 to 19 for 2 more missed cases. Whether that trade is right is a clinical
decision; the point is that it is made explicitly, on validation data.

On validation the same threshold gives specificity 1.000, against 0.919 on test: validation was a
poor guide to test performance, even within one hospital.

![Probability histogram](results/runs/resnet18_seed42/probability_histogram.png)

Scores cluster at 0 and 1, so the model is **over-confident**. Treat outputs as rankings, not
probabilities.

### Ablations (seed 42, one change at a time)

| Setting | Test AUC | Sensitivity | Specificity |
|---|---:|---:|---:|
| Main: ResNet18, pretrained, class-weighted, 224 px | 0.9885 | 0.987 | 0.919 |
| **No ImageNet pretraining** | **0.9768** | 0.985 | **0.868** |
| No class weighting | 0.9889 | 0.985 | 0.944 |
| 128 px input | 0.9926 | 0.974 | 0.936 |
| EfficientNet-B0 | 0.9932 | 0.977 | 0.940 |

The main setting's five seeds span AUC 0.9885 to 0.9936. Read the table against that spread:

* **Pretraining matters.** From scratch is below every pretrained seed in AUC and specificity.
* **No measurable winner otherwise.** EfficientNet-B0 and 128 px fall inside the seed range, and
  removing class weighting changes AUC by 0.0004. Each ablation is a single run, so none of these
  is evidence of being better.

### Does the model use shortcuts?

![Grad-CAM examples: the most confident case from each confusion-matrix cell](results/runs/resnet18_seed42/gradcam.png)

Grad-CAM on a few confident cases shows heat on **ECG electrodes** and image corners. Because a
handful of images proves nothing, `src/shortcut.py` tests all 624 test images with all five seeds.
The border is the outer 32 pixels (49% of the area); the centre mask is a square of the same area.

| Seed | AUC | AUC, border greyed | AUC, centre greyed | Specificity, border greyed | Specificity, centre greyed |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.988 | 0.870 | 0.929 | 0.25 | 0.99 |
| 0 | 0.994 | 0.968 | 0.967 | 0.30 | 0.44 |
| 1 | 0.992 | 0.945 | 0.955 | 0.36 | 0.30 |
| 2 | 0.991 | 0.932 | 0.957 | 0.11 | 0.68 |
| 3 | 0.991 | 0.952 | 0.953 | 0.22 | 0.08 |

![Shortcut tests (seed 42)](results/runs/resnet18_seed42/shortcut.png)

* **Greying the border collapses specificity in every seed** (0.11 to 0.36): the model then calls
  most normal images pneumonia.
* **Greying the centre is erratic** (specificity 0.08 to 0.99), so the collapse is not unique to
  the border. Large grey areas push most of these models towards "pneumonia".
* **For ranking (AUC), losing the border costs about as much as losing the centre, or more.**
* **Small patches say something different.** Occluding one 32 px cell at a time, 71% to 86% of the
  positive evidence in true positives comes from inner cells, and Grad-CAM puts only 36% to 40% of
  its heat on pneumonia images in the border (an even spread would be 49%).
* **Conclusion: not settled.** A large grey region is an unnatural input that can look like
  opacity. These tests show that the models are **fragile** and use information outside the central
  lung region, not that a particular artefact carries the label. That is reason enough not to trust
  them at another hospital without testing there.

## Limitations

* **Not for clinical use.** No prospective or clinician validation.
* **One hospital, children only.** Performance on adults, other sites or scanners is unknown and
  likely lower. The test set shares the training data's source, so these results are an upper bound.
* **Possible shortcut learning**, as above.
* **Uncalibrated scores**; thresholds that vary between retrains.
* **Labels** come from radiologist grading; bacterial and viral pneumonia are merged.
* **Small test set** (234 normals), and no subgroup information (sex, ethnicity, scanner).
* **Ablations use one seed each.** MPS training is not bit-for-bit reproducible.
* The test set was looked at for every run reported here. Nothing was tuned on it, and the main
  model was not picked by its test score.

## Next steps

External validation on another hospital's data; inpaint devices and markers and re-test;
temperature scaling; repeat ablations over several seeds.
<!-- When the companion project xray-safety-audit is on GitHub and its lung-cropping experiment
     has results, link it here. -->

## How to run

```bash
git clone https://github.com/rigel08/pneumonia-xray-classifier.git && cd pneumonia-xray-classifier
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.train                  # main model (downloads data and weights)
python -m src.evaluate               # test metrics and plots
python -m src.gradcam                # Grad-CAM figure
python -m src.shortcut               # occlusion and masking tests
bash run_experiments.sh              # everything: all seeds and ablations (hours on an 8 GB M2)
pytest -q                            # unit tests
jupyter notebook notebooks/walkthrough.ipynb
bash demo.sh                         # local Gradio demo
python scripts/make_figure.py        # headline figure
```

To put the demo online with Hugging Face Spaces, follow [DEPLOY.md](DEPLOY.md).

Runs on Apple Silicon (MPS), NVIDIA GPUs (CUDA, for example free Google Colab) or CPU.

**macOS SSL error** (`CERTIFICATE_VERIFY_FAILED`): Python from python.org does not use the Mac's
certificates. Run its installer once (adjust the version):
`open "/Applications/Python 3.11/Install Certificates.command"`.

## Project structure

```
src/data.py         dataset, transforms, class counts
src/model.py        ResNet18 / EfficientNet-B0, device choice, checkpoint loading
src/train.py        training loop, class-weighted loss, best-epoch checkpoint
src/evaluate.py     threshold choice on validation, test metrics, bootstrap CIs, plots
src/gradcam.py      Grad-CAM from scratch
src/shortcut.py     occlusion, masking and Grad-CAM border tests
src/summarize.py    collects all runs into results/summary.md
app.py              Gradio demo (local and Hugging Face Spaces)
scripts/            build_space.py (demo weights, examples, upload folder), make_figure.py
weights/            16-bit export of the main model (22 MB), used by the demo
examples/           four test X-rays for the demo (CC BY 4.0)
docs/               demo screenshot
deploy/             the Space's README and requirements
tests/              unit tests (run in GitHub Actions)
notebooks/          walkthrough with outputs
results/runs/       one folder per training run: metrics, plots, log
MODEL_CARD.md       intended use, performance, risks
LEARN.md            guided tour of the code
INTERVIEW.md        questions and answers about the project
DECISIONS.md        judgement calls made while polishing the project
```

## References

* Kermany, D. S. et al. (2018). Identifying medical diagnoses and treatable diseases by
  image-based deep learning. *Cell*, 172(5).
* Yang, J. et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical
  image classification. *Scientific Data*, 10.
* He, K. et al. (2016). Deep residual learning for image recognition. *CVPR*.
* Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via
  gradient-based localization. *ICCV*.

Data: PneumoniaMNIST, CC BY 4.0.
