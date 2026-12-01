# Decisions

Judgement calls made while polishing the project, and why.

| Decision | Why |
|---|---|
| Name: **ShortcutCheck** | The distinctive part of the project is testing what the model relies on, not the classifier itself. |
| The tagline says "**some** heatmaps land on ECG electrode stickers" | The electrode observation comes from a few confident Grad-CAM examples. There are no electrode labels, whole-test-set tests mostly point to the lungs, and centre masking also breaks specificity in some seeds. "The model learned electrodes" would overstate the evidence. |
| Headline numbers are **5-seed means** | The main demo model (seed 42) has the lowest AUC of the five; a single run is not representative. |
| Seed 42 stays the demo model | It was fixed before the other seeds were run. Switching to the best-scoring seed would be picking on test results. |
| Commit a 16-bit model (`weights/model.pt`, 22 MB) | `bash demo.sh` then works from a fresh clone. It makes the same decision as the full model on all 624 test images (checked by `scripts/build_space.py`). |
| Gradio flagging is off | The demo should not save visitors' uploaded images. |
| `RESUME.md` is git-ignored | It is personal job-application material, not part of the public project. |
| One `requirements.txt` for training, demo and tests | Simplest to reproduce. CI installs only the pinned subset the tests need. |
| No new training for the polish | Every number comes from the recorded runs in `results/`. |
