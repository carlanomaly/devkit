<div align="center">

# CarlAnomaly Dev Kit

**Load the CarlAnomaly dataset and evaluate your anomaly detector on it.**

[![arXiv](https://raw.githubusercontent.com/carlanomaly/devkit/main/assets/badges/arxiv.svg)](https://arxiv.org/abs/2612.06583)
[![WACV 2027](https://raw.githubusercontent.com/carlanomaly/devkit/main/assets/badges/wacv-2027.svg)](#citation)
[![Website](https://raw.githubusercontent.com/carlanomaly/devkit/main/assets/badges/website.svg)](https://carlanomaly.de)
[![Docs](https://raw.githubusercontent.com/carlanomaly/devkit/main/assets/badges/docs.svg)](https://docs.carlanomaly.de)
[![CI](https://github.com/carlanomaly/devkit/actions/workflows/ci.yml/badge.svg)](https://github.com/carlanomaly/devkit/actions/workflows/ci.yml)
[![Python 3.10+](https://raw.githubusercontent.com/carlanomaly/devkit/main/assets/badges/python-3.10.svg)](https://www.python.org/)
[![License: MIT](https://raw.githubusercontent.com/carlanomaly/devkit/main/assets/badges/code-mit.svg)](https://github.com/carlanomaly/devkit/blob/main/LICENSE)
[![Data: CC BY 4.0](https://raw.githubusercontent.com/carlanomaly/devkit/main/assets/badges/data-cc-by.svg)](https://creativecommons.org/licenses/by/4.0/)

<img src="https://raw.githubusercontent.com/carlanomaly/devkit/main/assets/evaluation-levels.png" alt="CarlAnomaly evaluates anomaly detectors at four levels: samples (pixels or LiDAR points), sensors, timesteps and whole scenarios" width="100%">

</div>

## What is this?

[CarlAnomaly](https://carlanomaly.de) is a large-scale benchmark for multimodal anomaly detection in
autonomous driving, recorded in the CARLA simulator: cameras, LiDAR, depth, segmentation, GNSS, IMU,
weather, collisions and driver controls, for normal drives and drives with anomalies such as debris
on the road, flickering traffic lights, erratic drivers or sudden weather changes.

This package is the `carlanomaly` Python library. It gives you

- **PyTorch datasets** for every modality, which line up index for index, so `rgb[i]` and `lidar[i]`
  are the same moment of the same drive;
- **the official evaluators** for the four levels in the figure above: sample (pixel or LiDAR point),
  sensor, timestep and scenario;
- **a downloader** that fetches only the parts of the dataset you need.

## Install

```bash
pip install git+https://github.com/carlanomaly/devkit
```

Python 3.10 or newer and PyTorch.

## Get the data

The dataset is split into parts, so you only download what you use. Start with `base` (front camera,
vehicle data and the anomaly labels):

```bash
carlanomaly-download --list                              # what is available
carlanomaly-download --root /data/carlanomaly            # base part, train + test
carlanomaly-download --root /data/carlanomaly --parts lidar --splits test
```

Alternatively, pass `download=True` to a dataset and it fetches the parts it needs on first use.
Archives you downloaded and extracted yourself from the
[download page](https://carlanomaly.de/download/) are recognised and not fetched again.

## Quick start

Load the front camera of the test split:

```python
from carlanomaly.datasets import RGBDataset, WithIdentifiers

test = WithIdentifiers(RGBDataset("/data/carlanomaly", split="test"))
item = test[0]
item["data"]         # (1, 3, 1080, 1920) float tensor in [0, 1]
item["scenario_id"]  # which drive it comes from
item["timesteps"]    # which timestep(s)
```

Score every frame and evaluate at the timestep level:

```python
from torch.utils.data import DataLoader
from carlanomaly.evaluator import TimestepEvaluator

evaluator = TimestepEvaluator()
for batch in DataLoader(test, batch_size=8, num_workers=8):
    scores = my_detector(batch["data"][:, 0])  # (B, 3, H, W) -> (B,), higher = more anomalous
    evaluator.update(scores, batch["scenario_id"], batch["timesteps"][:, 0])

print(evaluator.compute())  # AUROC, AP, FPR95, ... overall and per anomaly type
```

| Level    | One score per …                | Evaluator                          |
|----------|--------------------------------|------------------------------------|
| Sample   | pixel or LiDAR point           | `PixelEvaluator`, `PointEvaluator` |
| Sensor   | sensor reading                 | `SensorEvaluator`                  |
| Timestep | timestep (all sensors jointly) | `TimestepEvaluator`                |
| Scenario | whole drive                    | `ScenarioEvaluator`                |

To compare with the paper, evaluate on the whole `test` split and tune nothing on it. The
[documentation](https://docs.carlanomaly.de) covers every dataset, the evaluation protocol and the
metrics; the [baselines](https://github.com/carlanomaly/baselines) repository has complete training
and evaluation scripts for the detectors in the paper.

## Citation

```bibtex
@misc{kirchheim2026carlanomaly,
  title         = {CarlAnomaly: A Large-Scale Multimodal Anomaly Detection Benchmark for Autonomous Driving},
  author        = {Konstantin Kirchheim and Theo Langer and Max Peter Ronecker and Benjamin Noack and Daniel Watzenig and Frank Ortmeier},
  year          = {2026},
  eprint        = {2612.06583},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.06583}
}
```

## License

The code is released under the [MIT License](https://github.com/carlanomaly/devkit/blob/main/LICENSE). The CarlAnomaly dataset is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
