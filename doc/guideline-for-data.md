# Guidelines for data and weights

🌌 This guide explains how to obtain the observations and weights for AstroWM and where to put them.

## Contents

- [Guidelines for data and weights](#guidelines-for-data-and-weights)
  - [Contents](#contents)
  - [📥 Step 1: Get the data](#-step-1-get-the-data)
  - [🤖 Step 2: Get the weights](#-step-2-get-the-weights)
  - [🗂️ Step 3: Organise the files](#️-step-3-organise-the-files)

## 📥 Step 1: Get the data

Download the [official data splits (CSV)](https://drive.google.com/file/d/187rbfcCUvkorG0JJeWc67n_FPdeK9Iqf/view?usp=sharing) and obtain the observations directly from the providers below. This release does not include the raw observations, processed datasets or preprocessing pipeline.

  | Dataset | Provider |
  |---|---|
  | ZTF Bright Transient Survey catalog | [BTS Sample Explorer](https://sites.astro.caltech.edu/ztf/bts/explorer.php) |
  | ZTF public alerts | [ALeRCE](https://alerce.science/) |
  | Pan-STARRS1 images | [PS1 image cutout service](https://ps1images.stsci.edu) |
  | ZTF forced photometry | [IPAC forced-photometry service](https://ztfweb.ipac.caltech.edu/cgi-bin/requestForcedPhotometry.cgi) |
  | ZTF exposure records | [IRSA ZTF archive](https://irsa.ipac.caltech.edu/ibe) |

- Get our data split tables from Google [Drive](https://drive.google.com/file/d/187rbfcCUvkorG0JJeWc67n_FPdeK9Iqf/view?usp=sharing).
- Process the downloads into sequence files like the case below: one entry per transient, with its alerts in time order.

    ```json
    {
      "object_id": "ZTF18aadlaxo",
      "events": [
        {
          "observation_jd": 2459253.737581,
          "band": 0,
          "flux": 15.8519,
          "uncertainty": 1.9434,
          "image": "../images/Train_Val/fda68e79....float32.bin",
          "targets": [
            {"observation_jd": 2459257.7235532, "flux": 38.1278, "uncertainty": 2.6339}
          ]
        }
      ],
      "host": "../images/Train_Val/66bf23d2....float32.bin"
    }
    ```

## 🤖 Step 2: Get the weights

Download the [released checkpoints](https://drive.google.com/drive/folders/1laXoZkePfEdw_NRNy1I0j_Oz6Oq1z2Xs?usp=drive_link) and extract them under `cache/checkpoint/`. You can skip this step if you train AstroWM from scratch.

## 🗂️ Step 3: Organise the files

Put the data in `cache/data/` and the weights in `cache/checkpoint/`.

```text
AstroWM/
    └── cache/
        ├── data/
        │   ├── images/
        │   ├── StageI/                      
        │   └── StageII/                 
        └── checkpoint/
            ├── AstroWM-StageI/
            ├── AstroWM-StageII-Peak/
            ├── AstroWM-StageII-Window/
            └── AstroWM-StageII-Color/                 
        ├── results/  
        ├── benchmark/  
```

Continue to [Using AstroWM](./guideline-for-AstroWM.md) for training and inference. To score saved predictions, go directly to the [benchmark guide](./guideline-for-benchmark.md).
