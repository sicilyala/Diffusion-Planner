<div align="center">
<img src="./assets/img/diffusion_planner.png" width=100% style="vertical-align: bottom;">
<h3>Diffusion-Based Planning for Autonomous Driving with Flexible Guidance</h3>

[Yinan Zheng](https://github.com/ZhengYinan-AIR)\*, [Ruiming Liang](https://github.com/LRMbbj)\*, Kexin Zheng\*, [Jinliang Zheng](https://github.com/2toinf), Liyuan Mao, [Jianxiong Li](https://facebear-ljx.github.io/), Weihao Gu, Rui Ai, [Shengbo Eben Li](https://scholar.google.com/citations?user=Dxiw1K8AAAAJ&hl=zh-CN), [Xianyuan Zhan](https://zhanzxy5.github.io/zhanxianyuan/), [Jingjing Liu](https://air.tsinghua.edu.cn/en/info/1046/1194.htm)


[**[Arxiv]**](https://arxiv.org/pdf/2501.15564) [**[Project Page]**](https://zhengyinan-air.github.io/Diffusion-Planner/)

International Conference on Learning Representation (ICLR), 2025

🌟 **Oral Presentation (Notable-top-2%)**
</div>

The official implementation of **Diffusion Planner**, which **represents a pioneering effort in fully harnessing the power of diffusion models for high-performance motion planning, without overly relying on refinement**. Checkout our latest work [**Flow Planner (NeurIPS 2025)**](https://github.com/DiffusionAD/Flow-Planner), a learning-based framework with advanced interactive behavior modeling. Also checkout [**Hyper Diffusion Planner**](https://github.com/ZhengYinan-AIR/Hyper-Diffusion-Planner), where we unleash the potential of diffusion models for real vehicle deployment. When properly designed and trained, diffusion models can serve as effective and scalable solutions for complex real-world autonomous driving tasks.

<div style="display: flex; justify-content: center; align-items: center; gap: 2%;">

  <img src="./assets/gif/near_ped.gif" width="32%" alt="Video 1">

  <img src="./assets/gif/unprotect_turn.gif" width="32%" alt="Video 2">

  <img src="./assets/gif/multiple_vehicle.gif" width="32%" alt="Video 3">

</div>

## Table of Contents

- [Methods](#methods)
- [Closed-loop Performance on nuPlan](#closed-loop-performance-on-nuplan)
   - [Learning-based Methods](#learning-based-methods)
   - [Rule-based / Hybrid Methods](#rule-based-hybrid-methods)
   - [Qualitative Results](#qualitative-results)
- [Getting Started](#getting-started)
  - [Closed-loop Evaluation](#closed-loop-evaluation)
  - [Training](#training)


## Methods

**Diffusion Planner** leverages the expressive and flexible diffusion model to enhance autonomous planning:
* DiT-based architecture focusing on the fusion of noised future vehicle trajectories and conditional information
* Joint modeling of key participants' statuses, unifying motion prediction and closed-loop planning as future trajectory generation
* Fast inference during diffusion sampling, achieving around 20Hz for real-time performance

<image src="assets/img/architecture.png" width=100%>

## Closed-loop Performance on nuPlan
### Learning-based Methods


| Methods                            | Val14 (NR) | Val14 \(R\) | Test14-hard (NR) | Test14-hard \(R\) | Test14 (NR) | Test14 \(R\) |
| ---------------------------------- | ---------- | ----------- | ---------------- | ----------------- | ----------- | ------------ |
| PDM-Open*                          | 53.53      | 54.24       | 33.51            | 35.83             | 52.81       | 57.23        |
| UrbanDriver                        | 68.57      | 64.11       | 50.40            | 49.95             | 51.83       | 67.15        |
| GameFormer w/o refine.             | 13.32      | 8.69        | 7.08             | 6.69              | 11.36       | 9.31         |
| PlanTF                             | 84.72      | 76.95       | 69.70            | 61.61             | 85.62       | 79.58        |
| PLUTO w/o refine.*                 | 88.89      | 78.11       | 70.03            | 59.74             | **89.90**   | 78.62        |
| Diffusion-es w/o LLM               | 50.00      | -           | -                | -                 | -           | -            |
| STR2-CPKS-800M w/o refine.*        | 65.16      | -           | 52.57            | -                 | 68.74       | -            |
| Diffusion Planner (ours)           | **89.87**  | **82.80**   | **75.99**        | **69.22**         | **89.19**   | **82.93**    |

*: Using pre-searched reference lines or additional proposals as model inputs provides prior knowledge.

---

### Rule-based / Hybrid Methods

| Methods                              | Val14 (NR) | Val14 \(R\) | Test14-hard (NR) | Test14-hard \(R\) | Test14 (NR) | Test14 \(R\) |
| ------------------------------------ | ---------- | ----------- | ---------------- | ----------------- | ----------- | ------------ |
| **Expert (Log-replay)**              | 93.53      | 80.32       | **85.96**        | 68.80             | 94.03       | 75.86        |
| IDM                                  | 75.60      | 77.33       | 56.15            | 62.26             | 70.39       | 74.42        |
| PDM-Closed                           | 92.84      | 92.12       | 65.08            | 75.19             | 90.05       | 91.63        |
| PDM-Hybrid                           | 92.77      | 92.11       | 65.99            | 76.07             | 90.10       | 91.28        |
| GameFormer                           | 79.94      | 79.78       | 68.70            | 67.05             | 83.88       | 82.05        |
| PLUTO                                | 92.88      | 76.88       | 80.08            | 76.88             | 92.23       | 90.29        |
| Diffusion-es                         | 92.00      | -           | -                | -                 | -           | -            |
| STR2-CPKS-800M                       | 93.91      | 92.51       | 77.54            | **82.02**         | -           | -            |
| Diffusion Planner w/ refine (ours)   | **94.26**  | **92.90**   | 78.87            | **82.00**         | **94.80**   | **91.75**    |

---

###  Qualitative Results

<image src="assets/img/quality.png" width=100%>

**Future trajectory generation visualization**. A frame from a challenging narrow road turning scenario in the closed-loop test, including the **future planning** of the ego vehicle (*PlanTF* and *PLUTO w/o refine.* showing multiple **candidate trajectories**), **predictions** for neighboring vehicles, and the **ground truth** ego trajectory.


## Getting Started

- Setup the nuPlan dataset following the [offiical-doc](https://nuplan-devkit.readthedocs.io/en/latest/dataset_setup.html)
- Setup conda environment
```
conda create -n diffusion_planner python=3.9
conda activate diffusion_planner

# install nuplan-devkit
git clone https://github.com/motional/nuplan-devkit.git && cd nuplan-devkit
pip install -e .
pip install -r requirements.txt

# setup diffusion_planner
cd ..
git clone https://github.com/ZhengYinan-AIR/Diffusion-Planner.git && cd Diffusion-Planner
pip install -e .
pip install -r requirements_torch.txt
```

### Project Layout

```text
config/
  normalization.json                        # State and observation normalization
  nuplan_train.json                         # nuPlan training log selection
script/
  data_processing/data_process.sh           # Preprocess nuPlan training data
  training/torch_run.sh                      # Launch distributed training
  simulation/sim_diffusion_planner_runner.sh # Evaluate the planner
  simulation/sim_guidance_demo.sh            # Run the guidance demo
src/
  data_processing/data_process.py            # Data preprocessing entry point
  training/train_predictor.py                # Model training entry point
  main.py                                   # Initial project entry point
  diffusion_planner/
    data_process/                           # Agent, ego, map and scenario processing
    model/                                  # Network, diffusion and guidance modules
    planner/                                # nuPlan planner integration
    config/                                 # Hydra planner and scenario configurations
    utils/                                  # Dataset, normalization and training utilities
    loss.py                                 # Training loss
    train_epoch.py                          # Training epoch implementation
setup.py                                    # Package installation entry point
```

The installed package remains `diffusion_planner`; Python imports and Hydra
`pkg://diffusion_planner.config` paths are unchanged. Reinstall the editable
package after updating an existing checkout so it points to `src/`. Installation
includes the planner's subpackages and YAML configurations.

Run the commands below from the repository root with the project environment
activated. The Shell launchers set their working directory to the repository
root and add `src/` to `PYTHONPATH`. Relative data, checkpoint and output paths
therefore keep their original meaning. JSON inputs are stored in
`config/normalization.json` and `config/nuplan_train.json`; `run_nuboard.ipynb`
remains in the repository root. Preprocessing writes its generated training-file
list to `config/diffusion_planner_training.json`; use that path for
`TRAIN_SET_LIST_PATH` in the training launcher, or `--train_set_list` when running
the training module directly. The training module defaults
`--normalization_file_path` to `config/normalization.json`.

For direct Python execution after installing the package, use modules:

```bash
python -m src.data_processing.data_process --help
python -m src.training.train_predictor --help
python -m src.main
```

### Mini Pilot: prepare once, train independently

Run these commands from the repository root. First create a new dataset:

```bash
bash script/data_processing/prepare_mini.sh \
  --output_path output/data_processing/prepare_mini/mini_v1
```

Then use that dataset for training, validation, and test evaluation:

```bash
bash script/training/mini_polit.sh \
  --dataset_path output/data_processing/prepare_mini/mini_v1
```

Preprocessing reads `data/nuPlan/v1.1_mini` and `data/nuPlan/maps` by default.
Use `--data_path` and `--map_path` to select other input directories. It splits
scenes 70/15/15, selects one window per valid scene, and extracts 2 seconds of
history and 8 seconds of future data. Its `--seed` defaults to 3407 and controls
the split and window selection. CUDA is not required. The effective preprocessing
configuration comes from `config/data_processing/prepare_mini.json`.

The dataset contains `samples/`, `train_files.json`, `validation_files.json`,
`test_files.json`, and the corresponding `<split>_scenes.json` records. File
lists contain sample names relative to `samples/`. `args.json` records the seed,
source paths, effective configuration, and feature dimensions. `summary.json`
records scene counts, sample counts, statuses, and completion. Invalid scenes
remain in the scene records with their failure reason. All three splits must
contain usable samples before the dataset is complete; batch size is checked
by training. Without `--output_path`, preprocessing creates
`output/data_processing/prepare_mini/YYYYMMDD_HHMMSS`.

Mini Pilot defaults to `output/data_processing/prepare_mini/20261201_095419`.
A nonempty `DATASET_PATH` environment variable overrides that default;
`--dataset_path` overrides both. It reads the completed dataset without
changing it or opening the source databases or maps. It rejects missing samples,
incomplete datasets, and feature dimensions that do not match the model. It does
not run preprocessing. The same dataset can be used for several training runs.
Changing the training seed does not change the saved split or selected windows.
Outputs must be outside the input dataset, inside the repository, and outside
`data/`. Each launcher creates a new output directory and refuses to overwrite
an existing directory. Both launchers record stdout and stderr in `run.log`.

Training defaults are a maximum of 200 epochs, batch size 16, learning rate
0.0001, 8 data-loader workers, seed 3407, and physical GPU 0. Use `--train_epochs`, `--batch_size`,
`--learning_rate`, `--num_workers`, `--seed`, and `--gpu_id` to change these
settings. At least 2 epochs are required by the existing warmup schedule.
`--output_path` selects an exact new run directory; its default is
`output/training/mini_polit/YYYYMMDD_HHMMSS`. Normalization remains a training
setting in `config/training/mini_polit.json`. Each run saves its effective
arguments and a copy of the input dataset metadata in `args.json`.

After each epoch, validation selects the EMA checkpoint with the lowest ego ADE;
ties keep the earlier epoch. Early stopping ends training after 10 consecutive
epochs in which neither total training loss nor validation ADE sets a new
historical minimum. Either metric improving resets the counter; ties, FDE, and
individual loss components do not reset it. The first epoch sets the baseline,
so an unchanged run stops after epoch 11. At the end, including after early
stopping, Mini Pilot reloads
`checkpoints/best.pth`, checks its validation results, and evaluates the held-out
test split once. Validation uses the training seed plus 2; test uses the training
seed plus 3. `metrics.json` and `best.json` record validation results.
`test_metrics.json` records test ADE, FDE, units in meters, sample count, best
epoch, and evaluation seed. `summary.json` is complete only after training,
validation verification, and test evaluation succeed. It also records
`epochs_completed`, `stopped_early`, `early_stop_patience` (10), and `stop_reason`
(`early_stopping` or `max_epochs`). These are open-loop
trajectory metrics; closed-loop simulation uses the workflows below.

Older combined Mini Pilot outputs have no prepared test samples. Create a new
dataset with `prepare_mini.sh` before using the new training interface. Existing
outputs and the general `data_processing/data_process.sh` workflow are retained.
Use each launcher's `--help` to inspect its supported options.

### Closed-loop Evaluation
- Download the model checkpoint from [Huggingface](https://huggingface.co/ZhengYinan2001/Diffusion-Planner) repository. Download, two files under `checkpoints` directory. 
```bash
mkdir -p checkpoints
wget -P ./checkpoints https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/main/args.json
wget -P ./checkpoints https://huggingface.co/ZhengYinan2001/Diffusion-Planner/resolve/main/model.pth
```
- Run the simulation
1. Set up configuration in `script/simulation/sim_diffusion_planner_runner.sh`.
2. Run
```bash 
bash script/simulation/sim_diffusion_planner_runner.sh
```
- Visualize the results
1. Set up configuration in run_nuboard.ipynb.
2. Launch Jupyter Notebook or JupyterLab to execute run_nuboard.ipynb.

### Classifer Guidance Demo

1. Set up configuration in `script/simulation/sim_guidance_demo.sh`.
2. Run

```bash
bash script/simulation/sim_guidance_demo.sh
```

Further detail see [Classifier Guidance Doc](src/diffusion_planner/model/guidance/documentation_guidance.md)

### Training
- Preprocess the training data
```bash
bash script/data_processing/data_process.sh
```
- Run the training code
```bash
bash script/training/torch_run.sh
```

## To Do List

The code is under cleaning and will be released gradually.

- [x] e2e & real world vehicle ([**Hyper Diffusion Planner**](https://github.com/ZhengYinan-AIR/Hyper-Diffusion-Planner))
- [ ] delivery vehicle dataset (government approval in progress)
- [x] guidance tutorial
- [x] data preprocess
- [x] training code
- [x] diffusion planner & checkpoint
- [x] initial repo & paper


## Bibtex

If you find our code and paper can help, please cite our paper as:
```
@inproceedings{
zheng2025diffusionbased,
title={Diffusion-Based Planning for Autonomous Driving with Flexible Guidance},
author={Yinan Zheng and Ruiming Liang and Kexin ZHENG and Jinliang Zheng and Liyuan Mao and Jianxiong Li and Weihao Gu and Rui Ai and Shengbo Eben Li and Xianyuan Zhan and Jingjing Liu},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=wM2sfVgMDH}
}
```

## Acknowledgement
Diffusion Planner is greatly inspired by the following outstanding contributions to the open-source community: [nuplan-devkit](https://github.com/motional/nuplan-devkit), [GameFormer-Planner](https://github.com/MCZhi/GameFormer-Planner), [tuplan_garage](https://github.com/autonomousvision/tuplan_garage), [planTF](https://github.com/jchengai/planTF), [pluto](https://github.com/jchengai/pluto), [StateTransformer](https://github.com/Tsinghua-MARS-Lab/StateTransformer), [DiT](https://github.com/facebookresearch/DiT), [dpm-solver](https://github.com/LuChengTHU/dpm-solver)
