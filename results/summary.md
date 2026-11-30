## Seed variability (5 seeds, chosen threshold)

| run             |   seed |   val_auc |   test_auc |   sensitivity |   specificity |   fn |   fp |   threshold |
|:----------------|-------:|----------:|-----------:|--------------:|--------------:|-----:|-----:|------------:|
| resnet18_seed0  |      0 |    0.9991 |     0.9936 |        0.9846 |        0.9359 |    6 |   15 |      0.9735 |
| resnet18_seed1  |      1 |    0.9995 |     0.9925 |        0.9744 |        0.9359 |   10 |   15 |      0.9615 |
| resnet18_seed2  |      2 |    0.9992 |     0.9912 |        0.9769 |        0.9402 |    9 |   14 |      0.9437 |
| resnet18_seed3  |      3 |    0.9992 |     0.9906 |        0.9795 |        0.9274 |    8 |   17 |      0.7316 |
| resnet18_seed42 |     42 |    0.9989 |     0.9885 |        0.9872 |        0.9188 |    5 |   19 |      0.9219 |

|             |    mean |     sd |     min |     max |
|:------------|--------:|-------:|--------:|--------:|
| val_auc     |  0.9992 | 0.0002 |  0.9989 |  0.9995 |
| test_auc    |  0.9913 | 0.0019 |  0.9885 |  0.9936 |
| sensitivity |  0.9805 | 0.0053 |  0.9744 |  0.9872 |
| specificity |  0.9316 | 0.0085 |  0.9188 |  0.9402 |
| fn          |  7.6    | 2.0736 |  5      | 10      |
| fp          | 16      | 2      | 14      | 19      |
| threshold   |  0.9065 | 0.0996 |  0.7316 |  0.9735 |

## Ablations (seed 42, chosen threshold)

| run               | change                                        |   best_epoch |   val_auc |   test_auc |   sensitivity |   specificity |   fn |   fp |   threshold |
|:------------------|:----------------------------------------------|-------------:|----------:|-----------:|--------------:|--------------:|-----:|-----:|------------:|
| resnet18_seed42   | Main: ResNet18, pretrained, pos_weight, 224px |            8 |    0.9989 |     0.9885 |        0.9872 |        0.9188 |    5 |   19 |      0.9219 |
| resnet18_scratch  | No ImageNet pretraining                       |            7 |    0.9964 |     0.9768 |        0.9846 |        0.8675 |    6 |   31 |      0.8474 |
| resnet18_noweight | No class weighting (pos_weight = 1)           |            9 |    0.9993 |     0.9889 |        0.9846 |        0.9444 |    6 |   13 |      0.9965 |
| resnet18_size128  | 128px instead of 224px                        |            8 |    0.9993 |     0.9926 |        0.9744 |        0.9359 |   10 |   15 |      0.8334 |
| efficientnet_b0   | EfficientNet-B0 instead of ResNet18           |            5 |    0.9998 |     0.9932 |        0.9769 |        0.9402 |    9 |   14 |      0.821  |

## Shortcut tests across seeds (5 runs of src.shortcut)

| run             |   auc |   auc_border_masked |   auc_centre_masked |   spec_border_masked |   sens_centre_masked |   gradcam_border_share_pneumonia |   occlusion_border_share_tp |
|:----------------|------:|--------------------:|--------------------:|---------------------:|---------------------:|---------------------------------:|----------------------------:|
| resnet18_seed0  | 0.994 |               0.968 |               0.967 |                0.303 |                0.997 |                            0.395 |                       0.174 |
| resnet18_seed1  | 0.992 |               0.945 |               0.955 |                0.363 |                0.997 |                            0.374 |                       0.141 |
| resnet18_seed2  | 0.991 |               0.932 |               0.957 |                0.107 |                0.977 |                            0.356 |                       0.155 |
| resnet18_seed3  | 0.991 |               0.952 |               0.953 |                0.222 |                1     |                            0.396 |                       0.174 |
| resnet18_seed42 | 0.988 |               0.87  |               0.929 |                0.248 |                0.392 |                            0.373 |                       0.286 |

|                                |   mean |   min |   max |
|:-------------------------------|-------:|------:|------:|
| auc                            |  0.991 | 0.988 | 0.994 |
| auc_border_masked              |  0.933 | 0.87  | 0.968 |
| auc_centre_masked              |  0.952 | 0.929 | 0.967 |
| spec_border_masked             |  0.249 | 0.107 | 0.363 |
| sens_centre_masked             |  0.873 | 0.392 | 1     |
| gradcam_border_share_pneumonia |  0.379 | 0.356 | 0.396 |
| occlusion_border_share_tp      |  0.186 | 0.141 | 0.286 |
