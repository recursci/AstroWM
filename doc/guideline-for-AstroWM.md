# Guidelines for AstroWM

<p align="center">
    <video src="../cache/examples/architecture.mp4" width="100%" controls autoplay loop muted playsinline></video> <br />
    <em>
    Figure 1: Architecture of AstroWM.
    </em>
</p>

🌌 This page is the complete workflow of AstroWM: installation, inference and evaluation with the released weights, and training.

## Contents

- [Guidelines for AstroWM](#guidelines-for-astrowm)
  - [Contents](#contents)
  - [🗂️ File tree](#️-file-tree)
- [🏁 Installation guide](#-installation-guide)
  - [💯 Inference and evaluation](#-inference-and-evaluation)
  - [🚅 Training](#-training)
    - [STEP-I: World model pretraining](#step-i-world-model-pretraining)
    - [STEP-II: Downstream task heads](#step-ii-downstream-task-heads)

## 🗂️ File tree

Please organise your files as below before running anything. The code comes with the repository; the `data/` and `checkpoint/` folders are filled by following 🔗 [doc/guideline-for-data.md](./guideline-for-data.md).

```text
AstroWM/
    └── cache/
        ├── data/
        │   ├── images/
        │   ├── StageI/                      
        │   └── StageII/                 
        ├── checkpoint/                      
        ├── results/  
        ├── benchmark/  
        └── log/           
    ├── astrowm/
    ├── metrics/
    ├── configs/
    ├── scripts/
```

## 🏁 Installation guide

- Clone the repository and enter it.
- Create a Conda environment and activate it. 
    ```shell
    conda create -n astrowm python=3.12 -y
    conda activate astrowm
    pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cu126
    pip install -e .
    ```
- Prepare the data and the weights. Please follow 🔗 [doc/guideline-for-data.md](./guideline-for-data.md), and check the result against the [file tree](#️-file-tree) above.

## 💯 Inference and evaluation

Each script below does both steps in one go: it predicts the test set with a checkpoint, then scores the prediction.
```shell
# world model pretraining
bash scripts/infer_eval/stage1.sh

# time-to-peak prediction
bash scripts/infer_eval/stage2_peak.sh
# detectability window estimation
bash scripts/infer_eval/stage2_window.sh
# color evolution forecasting
bash scripts/infer_eval/stage2_color.sh
```

## 🚅 Training

AstroWM is trained in two steps. STEP-I pretrains the world model. STEP-II freezes it and trains one small head per downstream task.

Before you start, you can adjust the lines at the top of each script:

- `CUDA_VISIBLE_DEVICES`: the GPU to use.
- `S1_OUTPUT_FILE` / `S2_OUTPUT_FILE`: the name of the run. Weights go to `cache/checkpoint/<name>/`.
- The data paths point to `cache/data` and need no change if you followed the data guideline.

### STEP-I: World model pretraining

```shell
bash scripts/train/stage1.sh
```

> **Note.** The released weights use the same folder name `AstroWM-StageI`. If you downloaded them, set another `S1_OUTPUT_FILE` so that your run is kept apart.


### STEP-II: Downstream task heads

Pick one of the three tasks. Each script trains the head on the frozen pretrained model.

```shell
# time-to-peak prediction
bash scripts/train/stage2_peak.sh
# detectability window estimation
bash scripts/train/stage2_window.sh
# color evolution forecasting
bash scripts/train/stage2_color.sh
```

By default the scripts start from the released pretrained model, `cache/checkpoint/AstroWM-StageI`. To start from your own STEP-I run, set `S1_CKPT` at the top of the script.