<h1 align="center">
 🌌 AstroWM —— Astronomical World Modeling
</h1>

- 📝 **AstroWM: Recursive World Modeling for Astronomical Transient Forecasting**
- 👥 Members: Jingyi Liu, [Ge-Peng Ji](https://scholar.google.com/citations?user=oaxKYKUAAAAJ&hl=en), [Yulian Wu](https://scholar.google.com/citations?user=10E7OtIAAAAJ&hl=en), [Chong-Chong He](https://scholar.google.com/citations?user=I1f-p1gAAAAJ&hl=en), [Salman Khan](https://scholar.google.com/citations?hl=en&user=M59O9lkAAAAJ), [Fahad Shahbaz Khan](https://scholar.google.com/citations?user=zvaeYnUAAAAJ&hl=en), [Rao Muhammad Anwer](https://scholar.google.com/citations?hl=en&user=_KlvMVoAAAAJ)
- 📄 Paper link: https://arxiv.org/abs/2612.24370
- 🌐 Project page: https://www.recursci.com/astrowm

## 📢 Updates

- *[Dec/2026]* 🎉 We release the code, the data splits and the checkpoints of the paper.

## 🎬 Watch our video -- pressing the fast-forward on the universe

https://github.com/user-attachments/assets/45d6a67b-56b3-45c9-bdc8-e14e7eb52a3d

## 🔥 Architecture of AstroWM

AstroWM is built on a recursive update–predict loop. To sustain this loop, we propose three key designs:

- 🔁 **Action conditioning for astronomy.** The loop is conditioned on elapsed time and observing configuration, so the model can be asked about any future time under any observing setup.
- 🧠 **Memory reconfiguration.** A transient's history keeps growing, so we keep a bounded memory and reconfigure it whenever a new observation arrives. *Short-term buffering* keeps the recent records. *Long-term consolidation* preserves a summary of the past through a surprise-gated writing policy and a time-aware forgetting policy.
- 🎯 **Dynamics self-consistency.** *Next-hop prediction* aligns the predicted state with the next observation-updated state. *Multi-hop invariance* encourages a direct forecast and a composed forecast, started from the same state, to agree at the same future time.

<img width="1650" height="520" alt="architecture" src="https://github.com/user-attachments/assets/e39fbea7-6207-48ac-83ac-d75928e8da79" />

## 💯 Benchmark results

We establish a transient forecasting benchmark with four tasks. The tables below are taken from the paper; lower is better for every metric.

<p align="center">
    <img src="./cache/examples/table_pretraining.png" width="100%"/> <br />
    <em>
    Table I: World model pretraining. Future flux forecasting on all test transients and on three subsets by peak magnitude.
    </em>
</p>

<table align="center">
    <tr>
        <td align="center"><img src="./cache/examples/table_peak.png" width="100%"/></td>
        <td align="center"><img src="./cache/examples/table_window.png" width="100%"/></td>
        <td align="center"><img src="./cache/examples/table_color.png" width="100%"/></td>
    </tr>
</table>

## 🚀 Getting started

Everything you need to run AstroWM is in three guidelines:

- 🌌 [**Data and weights**](./doc/guideline-for-data.md): where to obtain the data and apply our official splits, and how to organise the folders.
- 🤖 [**Using AstroWM**](./doc/guideline-for-AstroWM.md): installation, inference and evaluation, and training, each with one command.
- 📊 [**Benchmark**](./doc/guideline-for-benchmark.md): Reproduce the scores for the baselines from saved predictions.

## 🙏 Acknowledgement

<p class="prose">We thank the <a href="https://www.ztf.caltech.edu/">Zwicky Transient Facility</a> team for the alert stream and the <a href="https://sites.astro.caltech.edu/ztf/bts/">Bright Transient Survey</a> team for the transient sample. <a href="https://alerce.science/">ALeRCE</a> made the ZTF alerts publicly available, and <a href="https://outerspace.stsci.edu/display/PANSTARRS/">Pan-STARRS1</a> provided images and catalog data for the host galaxies. We are grateful to the developers of <a href="https://github.com/KellerJordan/Muon">Muon</a>, the optimizer we used to pretrain AstroWM. We thank Dr. Joahan Castaneda Jaimes for helping us access the survey data.</p>


## 👍 Citation

Please use the following reference if you find this project useful for your research:

```bibtex
@article{liu2026astrowm,
  title={AstroWM: Recursive World Modeling for Astronomical Transient Forecasting},
  author={Jingyi Liu and Ge-Peng Ji and Yulian Wu and Chong-Chong He and Salman Khan and Fahad Shahbaz Khan and Rao Muhammad Anwer},
  journal={arXiv preprint arXiv:2612.24370},
  year={2026}
}
```
