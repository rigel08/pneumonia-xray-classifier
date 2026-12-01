# Model card: ShortcutCheck, a paediatric chest X-ray pneumonia classifier

## Model

| | |
|---|---|
| Architecture | ResNet18, ImageNet-pretrained, one output (pneumonia logit) |
| Checkpoint | `resnet18_seed42` (best validation ROC-AUC, epoch 8 of 10) |
| Input | 224 x 224 greyscale chest X-ray, repeated to 3 channels, ImageNet normalisation |
| Output | Score in [0, 1]. **Not a calibrated probability.** |
| Decision threshold | 0.922, chosen on validation for sensitivity ≥ 0.95 |
| Framework | PyTorch / torchvision (versions in `requirements.txt`) |

## Intended use

Research and teaching: a worked example of transfer learning, threshold selection,
uncertainty reporting and explainability on a public medical imaging benchmark.

## Out of scope (do not use for)

* **Any clinical decision** about a real patient, including triage.
* Adults, or children outside the 1 to 5 age range of the source data.
* Images from other hospitals, scanners, views (for example lateral) or countries, which were
  never tested.
* Detecting any finding other than pneumonia. A "no pneumonia flagged" result says nothing about
  tuberculosis, effusion, pneumothorax, heart disease or anything else.
* Treating the score as a risk estimate.

## Data

PneumoniaMNIST (MedMNIST v2, CC BY 4.0), derived from Kermany et al. (2018): paediatric chest
X-rays from Guangzhou Women and Children's Medical Center. Train 4,708 (74.2% pneumonia),
validation 524 (74.2%), test 624 (62.5%). Sex, ethnicity, scanner and acquisition settings are
not provided, so **performance across subgroups could not be assessed**.

## Performance (test set, 624 images)

| Metric | Value | 95% bootstrap CI |
|---|---:|---|
| ROC-AUC | 0.988 | 0.980 to 0.996 |
| Sensitivity at 0.922 | 0.987 | 0.975 to 0.997 |
| Specificity at 0.922 | 0.919 | 0.884 to 0.951 |
| PPV / NPV at 0.922 | 0.953 / 0.977 | |
| Missed pneumonia / false alarms | 5 / 19 | |

These intervals cover sampling of test images only. Training randomness is reported separately
across five seeds: AUC 0.991 ± 0.002, sensitivity 0.981 ± 0.005, specificity 0.932 ± 0.009,
threshold 0.73 to 0.97 (see `results/summary.md`).

On the **validation** set the same threshold gives specificity 1.000. Test specificity is 0.919.
Validation performance was a poor guide to test performance here, even within one hospital.

PPV and NPV depend on prevalence. In a setting where pneumonia is much rarer than 62.5%, PPV will
be substantially lower.

## Known failure modes and risks

* **Fragile at the image borders.** Greying out the outer 49% of each image lowered this model's
  test AUC from 0.988 to 0.870 and specificity from 0.919 to 0.248
  (`results/runs/resnet18_seed42/shortcut.json`). Other seeds also lost most of their specificity,
  with smaller AUC drops. Borders contain markers, devices and
  collimation edges that can differ by site.
* **Attention on devices.** Some confident predictions have Grad-CAM heat on ECG electrodes.
* **Over-confidence.** Scores cluster near 0 and 1, including on mistakes.
* **Distribution shift.** Not tested. Performance is expected to drop at other sites.

## Ethical considerations

A model like this could cause harm if its internal test score were taken as evidence that it
works elsewhere. Before any clinical study it would need external and prospective validation on
the intended population, subgroup analysis, calibration, clinician oversight and regulatory
review (in India, CDSCO treats such software as a medical device).
