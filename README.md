<h1 align="center">
    AstroWM: Recursive World Modeling for Astronomical Transient Forecasting
</h1>

<div align="center">
    <p align="center">
        📄 <b>Paper</b> (🔗 <a href="https://arxiv.org/abs/2612.24370">PDF</a>) |
        🌐 <b>Project page</b> (🔗 <a href="https://www.recursci.com/astrowm/">recursci.com/AstroWM</a>) |
    </p>
</div>

<p align="center">
    <video src="./cache/examples/teaser_figure.mp4" width="100%" controls autoplay loop muted playsinline></video> <br />
    <a href="./cache/examples/teaser_figure.mp4"></a><br />
</p>

----

https://github.com/user-attachments/assets/45d6a67b-56b3-45c9-bdc8-e14e7eb52a3d



## Updates

- *[Dec/2026]* We release the code, the data splits and the checkpoints of the paper.

## 🔥 Research Highlights

<p align="center">
    <video src="./cache/examples/architecture.mp4" width="100%" controls autoplay loop muted playsinline></video> <br />
    <em>
    Figure 1: Architecture of AstroWM. [Center] The recursive update–predict loop updates the latent state from newly arriving observations and forecasts future evolution. [Left] Memory reconfiguration under two timescales. [Right] Dynamics regularization under two self-consistency principles.
    </em>
</p>

Sustaining the update–predict loop relies on three key designs:

- 🔁 **Action conditioning for astronomy.** The loop is conditioned on elapsed time and observing configuration, so the model can be asked about any future time under any observing setup.
- 🧠 **Memory reconfiguration.** A transient's history keeps growing, so we keep a bounded memory and reconfigure it whenever a new observation arrives. *Short-term buffering* keeps the recent records. *Long-term consolidation* preserves a summary of the past through a surprise-gated writing policy and a time-aware forgetting policy.
- 🎯 **Dynamics self-consistency.** *Next-hop prediction* aligns the predicted state with the next observation-updated state. *Multi-hop invariance* encourages a direct forecast and a composed forecast, started from the same state, to agree at the same future time.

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
@misc{liu2026astrowm,
  title         = {{AstroWM}: Recursive World Modeling for Astronomical Transient Forecasting},
  author        = {Jingyi Liu and Ge-Peng Ji and Yulian Wu and Chong-Chong He and Salman Khan and Fahad Shahbaz Khan and Rao Muhammad Anwer},
  year          = {2026},
  eprint        = {2612.24370},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM},
  url           = {https://arxiv.org/abs/2612.24370}
}
```
