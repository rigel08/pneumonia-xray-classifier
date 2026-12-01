# Deploying the demo to Hugging Face Spaces

You do these steps yourself, on your own account. Nothing here has been uploaded.

## Check this first: what a free account can do

According to Hugging Face's [Spaces overview](https://huggingface.co/docs/hub/spaces-overview) and
[ZeroGPU page](https://huggingface.co/docs/hub/spaces-zerogpu), read on 30 November 2026:

| Option | Cost | Condition |
|---|---|---|
| **ZeroGPU** (recommended) | Free | Verified email **and account older than 30 days**; up to 2 such Spaces. Visitors have a daily GPU quota (2 minutes without signing in, 5 with a free account). |
| CPU Basic | Needs a paid PRO plan to create a Gradio Space | The hardware itself is listed as free. |

These rules change, so check the pages before you start. The app runs on both: on ZeroGPU it
borrows a GPU for each prediction, elsewhere it runs on the CPU.

**If your account is new**, create it now so the 30 days start, and meanwhile show the demo from
your laptop with `bash demo.sh` (a screenshot or short screen recording in the README works well).

## Steps

1. **Build the upload folder** (in this project):

   ```bash
   source .venv/bin/activate && python scripts/build_space.py
   ```

   It writes `hf_space/` and first checks that the smaller 16-bit model makes the same decision as
   the original on all 624 test images.

2. **Create your account** at <https://huggingface.co/join> and verify your email.

3. **Create the Space** at <https://huggingface.co/new-space>:
   * Name: `chest-xray-pneumonia`
   * SDK: **Gradio**, blank template
   * Hardware: **ZeroGPU** (or CPU Basic if you have PRO)
   * Visibility: **Public**
   * Licence: your choice, or leave empty. The data's CC BY 4.0 attribution is already in the
     Space's README.

4. **Upload the contents of `hf_space/`** (the files inside it, not the folder itself). On the
   Space page open **Files**, then **Add file → Upload files**, and drag in `app.py`, `model.pt`,
   `README.md`, `requirements.txt`, `src/` and `examples/`. Let it replace the template's
   `README.md`. Commit.
   * Check that the paths on the Space are `src/model.py` and `examples/....png`, not flattened.
   * If the web upload rejects `model.pt` (about 22 MB), use git with Git LFS or Xet, following the
     instructions Hugging Face shows on the Space page.

5. **Wait for the build** (a few minutes the first time). Watch the **Logs** tab.

6. **Test it:** click each example and compare with the table below.

| Example file | Expected result |
|---|---|
| `pneumonia_caught_...` | Flagged |
| `normal_cleared_...` | Not flagged |
| `pneumonia_MISSED_...` | Not flagged (a real mistake of the model) |
| `normal_FALSE_ALARM_...` | Flagged (a real mistake of the model) |

7. **Add the link** to the top of this project's `README.md`, to your resume and to your outreach
   messages.

## If the build fails

* **Dependency error:** read the first error in the Logs tab. The versions in `README.md`
  (`sdk_version`, `python_version`) and `requirements.txt` are the things to adjust. ZeroGPU lists
  the Python and PyTorch versions it supports on its documentation page.
* **"No module named src":** the `src/` folder was flattened during upload.

## What has and has not been tested

The contents of `hf_space/` were run on this Mac **on the CPU** (all four examples over the local
web server, before the app title was changed and flagging turned off). The requirements were checked to resolve for Linux with Python 3.12. The Space itself
has **not** been built on Hugging Face, and the ZeroGPU path has not been run.
