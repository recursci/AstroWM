# Guidelines for the benchmark

📊 Reproduce the scores of 21 baselines across four forecasting tasks. The saved predictions include the reference values, so you can run the evaluation without downloading the survey data or model weights.

## Contents

- [Step 1. Get the predictions](#-step-1-get-the-predictions)
- [Step 2. Evaluate the baselines](#-step-2-evaluate-the-baselines)

## 📥 Step 1. Get the predictions

Download the [predictions](https://drive.google.com/drive/folders/1mgQI5UkfNCYBtl2VgrI6GflLi1eDDKhe?usp=drive_link) of the models you want to evaluate and organise them under `cache/benchmark/` as follows.

```text
cache/benchmark/
├── StageI/
│   └── <model>/test_pred.npz
├── StageII-Peak/
│   └── <model>/test_pred.npz
├── StageII-Window/
│   └── <model>/test_pred.npz
└── StageII-Color/
    └── <model>/test_pred.npz
```

## 📊 Step 2. Evaluate the baselines

Follow the [installation guide](./guideline-for-AstroWM.md) and run the corresponding evaluation script from the repository root.

```bash
# Future flux forecasting
bash scripts/benchmark/stage1.sh

# Time-to-peak prediction
bash scripts/benchmark/stage2_peak.sh

# Detectability window estimation
bash scripts/benchmark/stage2_window.sh

# Color evolution forecasting
bash scripts/benchmark/stage2_color.sh
```

Each script evaluates all downloaded models for the corresponding task and saves the results in `cache/log/`.

For AstroWM inference and evaluation, please refer to [Using AstroWM](./guideline-for-AstroWM.md).