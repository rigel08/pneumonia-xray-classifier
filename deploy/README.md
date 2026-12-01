---
title: Paediatric Chest X-ray Pneumonia Classifier
emoji: 🩻
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12.12"
app_file: app.py
pinned: false
---

# ShortcutCheck: paediatric chest X-ray pneumonia classifier (research demo)

> **Not for clinical use.** Not a medical device. Do not upload images of real patients.

Upload a chest X-ray or pick an example. The demo shows the model's score, whether it crosses the
flag threshold (0.922, chosen on validation data to favour sensitivity), and a Grad-CAM heatmap.

**Model:** ImageNet-pretrained ResNet18, fine-tuned on PneumoniaMNIST at 224 px. This demo runs one
model (seed 42), exported with 16-bit weights.

**Test results for this model (624 images):** ROC-AUC 0.988, sensitivity 0.987, specificity 0.919.

**Limitations:** trained and tested on children aged 1 to 5 from a single hospital; never tested on
other hospitals or adults. The score is not a calibrated probability. Greying out the image border
makes the model call most normal images pneumonia, so it is fragile to changes outside the lungs.
It returns an answer for any picture, even one that is not an X-ray.

## Data and attribution

The model was trained on, and the images in `examples/` are taken from the test split of,
**PneumoniaMNIST** (MedMNIST v2), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images are distributed there as
224 x 224 greyscale versions of the originals; they are saved here as PNG files without other changes.

* Yang, J. et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical
  image classification. *Scientific Data*, 10. https://medmnist.com/
* Kermany, D. S. et al. (2018). Identifying medical diagnoses and treatable diseases by
  image-based deep learning. *Cell*, 172(5).
