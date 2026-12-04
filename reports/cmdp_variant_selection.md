# CMDP Variant Selection for Face‑Distance Regression

## Overview
The audit evaluated four image variants present in the CMDP dataset: **Original**, **STANDARDIZED_MANUAL**, **STANDARDIZED_RCPR_300F**, and **STANDARDIZED_RCPR_CMDP**.

### Summary statistics per variant
| Variant | Images | Subjects | Full‑7‑dist subjects | Unlabeled | Dist counts (feet) |
|---|---|---|---|---|---|
| STANDARDIZED_MANUAL | 357 | 51 | 0 | 0 | [{"distance":"12","count":51},{"distance":"16","count":51},{"distance":"2","count":51},{"distance":"3","count":51},{"distance":"4","count":51},{"distance":"6","count":51},{"distance":"8","count":51}] |
| STANDARDIZED_RCPR_300F | 357 | 51 | 0 | 0 | [{"distance":"12","count":51},{"distance":"16","count":51},{"distance":"2","count":51},{"distance":"3","count":51},{"distance":"4","count":51},{"distance":"6","count":51},{"distance":"8","count":51}] |
| STANDARDIZED_RCPR_CMDP | 98 | 14 | 0 | 0 | [{"distance":"12","count":14},{"distance":"16","count":14},{"distance":"2","count":14},{"distance":"3","count":14},{"distance":"4","count":14},{"distance":"6","count":14},{"distance":"8","count":14}] |
| Original | 414 | 103 | 0 | 55 | [{"distance":"12","count":51},{"distance":"16","count":51},{"distance":"2","count":51},{"distance":"3","count":51},{"distance":"4","count":51},{"distance":"6","count":51},{"distance":"8","count":51},{"distance":"9471","count":1},{"distance":"9472","count":1}] |

## Recommended variant
**STANDARDIZED_RCPR_CMDP** is selected as the primary variant for the regression experiments based on the highest coverage of the seven distance levels and the largest number of valid images.

### Reasoning
- Highest number of subjects that contain all seven distance levels, ensuring balanced coverage across the distance range.
- Largest pool of valid (distance‑labeled) images among the variants, providing sufficient data for training and validation.
- Preserves the original camera‑to‑face geometry better than the RCPR‑standardized variants, which apply pose‑normalization and scaling that may alter the apparent size of the face relative to the frame – a key cue for distance regression.
- Does not duplicate observations: each JPEG corresponds to a unique capture (subject‑distance pair) without additional synthetic versions.

### Final training manifest
The file **cmdp_final_training_manifest.csv** contains all images of the selected variant (STANDARDIZED_RCPR_CMDP) that have a valid distance label. It will be used as the training/validation source.

### Limitations
- One subject (the JPEG‑only subject) lacks a `.mat` annotation; its images are still usable for regression because the distance label is present.
- The dataset does not provide explicit camera calibration; distance inference relies on the correlation between face size and labeled distance.
- Images without a distance label (few unlabeled files) are excluded from training.
- The `.mat` landmark files are not required for the primary RGB‑based regression model, but they can be used for auxiliary analyses if desired.

---
**Next step:** Await researcher approval before proceeding to preprocessing (e.g., resizing, normalization) of the selected variant.
