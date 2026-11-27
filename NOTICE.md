# NOTICE: data and weights terms

This is an engineering summary, not legal advice. **The distribution terms of the trained weights are likely
non-commercial; the repository owner should confirm** (ideally with the data providers or a lawyer) before publishing
weights, deploying publicly, or using the project commercially. No `LICENSE` file is provided here: the owner chooses
the license for the code.

## Training data

| Data | Source | Terms as understood by the author of this notice |
|---|---|---|
| HAM10000 (and ISIC 2018 Task 3, which is built from it) | Tschandl, Rosendahl, Kittler, Sci. Data 2018; Harvard Dataverse doi:10.7910/DVN/DBW86T | CC BY-NC 4.0: attribution required, non-commercial use only |
| ISIC 2019 training set (about 14,900 images were added to training) | ISIC Challenge 2019, which combines HAM10000, BCN_20000 (Hospital Clinic de Barcelona) and MSK images | CC BY-NC 4.0 for the challenge release; terms of individual images in the ISIC archive can differ, so check the archive record |

Attribution to carry with anything derived:
- Tschandl P., Rosendahl C., Kittler H. "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions." Sci. Data 5, 180161 (2018).
- Codella N. et al. "Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the ISIC." arXiv:1902.03368.
- Combalia M. et al. "BCN20000: Dermoscopic Lesions in the Wild." arXiv:1908.02288.

## What this means for this repository

- **Code**: the datasets are not included (`data/` is git-ignored), so the dataset terms do not directly cover the
  code. The owner picks the code license.
- **Datasets**: do not redistribute them. Check that `webapp/static/samples/*.jpg` (4 images shown in the UI) come from
  a source you may redistribute; their provenance is not recorded in the repo.
- **Trained weights (`models/`, git-ignored)**: derived from the NC-licensed data. Treat them as non-commercial and
  attribution-bearing until confirmed otherwise. Whether weights count as "adapted material" is legally unsettled,
  which is why confirmation is needed. Do not bake weights into a public Docker image or release; supply them as a
  mounted volume.
- **Commercial, paid or clinical use**: likely not permitted by the data terms, and clinical use would separately need
  regulatory review. The project is a research/educational prototype and not a medical device.
- **`webapp/model_card.json`** contains metrics computed on these datasets; keep the attribution with it.

## Other components to review

- Pretrained backbones from timm / Hugging Face Hub (for example `convnextv2_tiny.fcmae_ft_in22k_in1k`,
  `tf_efficientnetv2_s.in21k_ft_in1k`, `maxvit_tiny_tf_224.in1k`) have their own licenses, and some are non-commercial.
  Check each model's Hub page.
- Python dependencies (PyTorch, torchvision, timm, Flask, LangGraph, anthropic SDK, OpenCV, waitress) are generally
  permissively licensed (BSD/MIT/Apache-2.0); verify with a license scanner before redistribution.
- The optional Anthropic API integration is governed by Anthropic's terms; only class names and probabilities are sent.
