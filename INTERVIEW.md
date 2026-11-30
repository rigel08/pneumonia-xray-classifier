# Interview preparation

Try answering each question aloud before reading the answer. The answers are short on purpose:
say the core point, then stop and let the interviewer dig.

---

**1. Walk me through the project in one minute.**

I trained an ImageNet-pretrained ResNet18 to flag pneumonia on paediatric chest X-rays
(PneumoniaMNIST). I chose the decision threshold on validation data to keep sensitivity at 95% or
more. Across five seeds the test AUC was 0.991, sensitivity 0.981 and specificity 0.932. Then I
checked what the model relies on, and found it is fragile to changes at the image borders, where
electrodes and markers sit. So I do not claim it would work at another hospital.

**2. You say missed pneumonia is worse, but `pos_weight` is 0.35, which down-weights pneumonia. Why?**

The weight corrects the 3:1 class imbalance so training does not neglect the normal class. The
aim of training is a good ranking. The clinical preference is applied afterwards through the
threshold, where it is explicit and can be changed without retraining.

**3. Your safety-first threshold is 0.92, higher than 0.5. Explain.**

The rule is the highest threshold that still reaches 95% sensitivity on validation, which gives
the best specificity under that constraint. The model is very confident, so almost all pneumonia
scores sit near 1. On test, moving from 0.5 to 0.92 cut false alarms from 41 to 19 and raised
missed cases from 3 to 5. If a clinician said those two extra misses were unacceptable, I would
raise the sensitivity target.

**4. Why choose the threshold on validation and not test?**

Anything chosen using test data is fitted to it, so the test numbers would be optimistic. Test is
used once, to estimate performance on unseen patients.

**5. Validation specificity was 1.00 and test specificity 0.92. What does that tell you?**

The validation set was an easier, more similar sample than the test set (it also has a different
class ratio: 74% vs 62.5% pneumonia). Even within one hospital, performance moved noticeably, so
across hospitals I would expect more, and I would re-check the threshold on local data.

**6. How does Grad-CAM work, and what are its limits?**

Take the last convolutional layer's feature maps, average the gradient of the pneumonia logit over
each map to get a weight, take the weighted sum, apply ReLU and upsample. It is coarse (7 x 7),
and shows what correlates with the score, not why. That is why I backed it with occlusion and
masking tests over all 624 test images.

**7. Is your model using shortcuts?**

I could not rule it out. Some Grad-CAM maps highlight ECG electrodes. Over the test set,
single-patch occlusion and Grad-CAM mostly point to the central lung region, but greying out the
whole border drops specificity to between 0.11 and 0.36 in all five seeds, and hurts AUC about as
much as greying the centre, or more. Greying the centre also collapses specificity in some seeds,
and large grey masks are unnatural inputs, so I call it fragility, not proof. Next I would inpaint
the devices and compare.

**8. How confident are you in your AUC?**

Across five seeds it was 0.991 with a standard deviation of 0.002. For one model, the bootstrap
interval from test sampling is 0.980 to 0.996. Neither covers the biggest risk, which is a
different population or hospital. I also noticed the chosen threshold ranged from 0.73 to 0.97
between seeds, so it must be re-set after every retraining.

**9. Why transfer learning? Does ImageNet even help on X-rays?**

I tested it. From scratch, AUC was 0.977 and specificity 0.868, below all five pretrained seeds
(0.989 to 0.994, and 0.919 to 0.940). That is one run with the same 10-epoch budget, so with
longer training the gap might shrink. Published work (Raghu et al., 2019, "Transfusion") found
small benefits on large medical datasets, and mine is small, so the result fits.

**10. What would you need before this touched a patient?**

External validation at the target sites, calibration, subgroup analysis (age, sex, scanner),
a prospective study with clinicians, a defined workflow for false positives and negatives,
monitoring for drift, and regulatory approval.
