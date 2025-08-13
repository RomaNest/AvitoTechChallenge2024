# AvitoTech ML Cup 2024 – Ad Recommendation Challenge 8th Place Solution

This repository contains my solo solution for the [Avito Tech ML Cup 2024](https://ods.ai/competitions/avitotechmlcup2024). The task is to rank daily ad impressions so that the first user click appears as early as possible (evaluated with Mean Reciprocal Rank).

---

## Scores (Public LB)

| Model                                  | Feature Engineering | MRR       |
| -------------------------------------- | ------------------- | --------- |
| DeepFM                                 | –                   | 0.578     |
| FFM                                    | –                   | 0.603     |
| CatBoost Ranker                        | ✓                   | 0.610     |
| Stacked Ensemble (FFM + DeepFM + GBMs) | mixed               | 0.613     |
| Final blend of several submissions     | mixed               | **0.615** |

---

## Method Overview

* **Models**: Field‑Aware FM, DeepFM, LightGBM and CatBoost rankers.
* **Feature engineering**: rolling CTRs, hashed click history, interaction counts, recency features.
* **Ensembling**: out‑of‑fold predictions from base models are stacked with a LightGBM ranker.
* **Sampling**: higher weight for user‑day pairs containing both clicked and non‑clicked ads.

---

## Lessons Learned

* Users with no historical clicks should be fully removed (I only excluded extreme cases).
* Generating all pair/triplet combinations for rolling CTRs would let GBMs pick the best interactions automatically.

---

## Repository Contents

* `deepfm.ipynb`, `deepfm.py`  – minimal DeepFM implementation.
* `ffm.ipynb`                  – Field‑Aware FM example.
* `lgb.ipynb`                  – LightGBM ranker on blended dataset.
* `utils.py`                   – helper utilities and `create_features()`.

---

**Contact:** open an issue or reach me on LinkedIn if you have questions.
