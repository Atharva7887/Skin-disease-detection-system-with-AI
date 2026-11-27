---
title: Skin Spot Screening
emoji: 🔬
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Research prototype that screens skin-spot photos. Not a medical device.
---

# Skin spot screening (research prototype)

Three image models (ConvNeXt-V2, EfficientNetV2-S, MaxViT) compare a close-up skin-spot photo with seven
lesion types, and a fixed rule in code decides when a clinician should look. **Not a medical device and not a
diagnosis.** A "Not flagged" result is not reassurance.

On 1,511 unseen ISIC 2018 test images the ensemble reached 87.0% accuracy and 0.812 macro-F1, and flagged
89.5% of melanomas. It was trained on dermoscopy images, so phone photos are expected to score worse.

Photos are read in memory and never saved. Source, tests and model card:
https://github.com/Atharva7887/Skin-disease-detection-system-with-AI

This Space runs on a free CPU, so a check takes a few seconds instead of the 0.2 s measured on a GPU.
The optional "Ask about this result" box needs an `ANTHROPIC_API_KEY` secret in the Space settings;
without it, that box stays hidden and everything else works.
