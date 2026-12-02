# ShortcutCheck

[![tests](https://github.com/rigel08/pneumonia-xray-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/rigel08/pneumonia-xray-classifier/actions/workflows/tests.yml)

**[▶ Try it live](https://rigel08.github.io/portfolio-site/demos/pneumonia/)**: the classifier runs in your browser, so no X-ray is uploaded. Includes the one-click border-greying test.

**A 0.991-AUC child pneumonia detector, stress-tested: some heatmaps land on ECG electrode stickers,
and hiding the image border wrecks its specificity.**

![Left: test AUC across five seeds and four ablations. Right: specificity falls from about 0.93 to 0.11-0.36 in every seed when the image border is greyed out.](results/headline.png)

![Demo: click an example X-ray, get the pneumonia flag and a Grad-CAM heatmap](assets/demo.gif)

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
that the models are **fragile** to what happens around the lungs. [Full analysis](docs/DETAILS.md#does-the-model-use-shortcuts).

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

## How it works

| | |
|---|---|
| Data | [PneumoniaMNIST](https://medmnist.com/): children's chest X-rays from one hospital; 4,708 train, 524 validation, 624 test |
| Model | ImageNet-pretrained ResNet18, fine-tuned in PyTorch |
| Decision threshold | Chosen on validation data only, to keep sensitivity at 95% or more (a missed pneumonia costs more than a false alarm) |
| Rigour | 5 seeds, 4 ablations, bootstrap confidence intervals, unit tests in CI |
| Explainability | Grad-CAM written from scratch, plus occlusion and region masking on all test images |

Training without ImageNet pretraining lowered AUC to 0.977; the other three ablations showed no
clear difference beyond seed-to-seed variation (one run each).

## Limitations

* Trained and tested on children aged 1 to 5 from **one hospital**; never tested elsewhere.
* The models are fragile to large masked regions, and heatmaps raise a possible shortcut.
* Scores are not calibrated probabilities, and the threshold ranges from 0.73 to 0.97 across seeds.

## More

* [Details](docs/DETAILS.md): method, full results, shortcut analysis, how to reproduce
* [Model card](MODEL_CARD.md) · [Walkthrough notebook](notebooks/walkthrough.ipynb) · [Deploying the demo](docs/DEPLOY.md)

Data and example images: PneumoniaMNIST (Yang et al., 2023; Kermany et al., 2018),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
