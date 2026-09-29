<div align="center">

# Hierarchical Reinforcement Learning with Augmented Step-Level Transitions for LLM Agents

<p>
  <a href="https://aclanthology.org/2026.acl-long.318/"><img src="https://img.shields.io/badge/ACL%202026-Main%20Conference-4c78a8.svg" alt="ACL 2026"></a>
  <a href="https://arxiv.org/abs/2604.05808"><img src="https://img.shields.io/badge/arXiv-2604.05808-b31b1b.svg?logo=arxiv" alt="arXiv"></a>
  <a href="https://github.com/TonyStark042/STEP-HRL/stargazers"><img src="https://img.shields.io/github/stars/TonyStark042/STEP-HRL?style=social" alt="GitHub stars"></a>
</p>

Shuai Zhen<sup>1</sup>, Yanhua Yu<sup>1,*</sup>, Ruopei Guo<sup>2</sup>, Nan Cheng<sup>2</sup>, Yang Deng<sup>3</sup>

<sup>1</sup>Beijing University of Posts and Telecommunications<br>
<sup>2</sup>China Mobile Group Design Institute Co., Ltd<br>
<sup>3</sup>Singapore Management University

<sup>*</sup>Corresponding author: [yuyanhua@bupt.edu.cn](mailto:yuyanhua@bupt.edu.cn)

</div>

## Overview

This repository contains the official implementation of **STEP-HRL**, whose core idea is to replace full-history conditioning with augmented step-level decision making:

$$
\underbrace{a_t \sim \pi_\theta(\cdot \mid \mathcal{H}_t)}_{\text{growing full history}}
\quad \Longrightarrow \quad
\underbrace{a_t^k \sim \pi_\theta^l(\cdot \mid g_k, p_t^k, o_t^k)}_{\text{compact step-level state}}.
$$

Here, $`\mathcal{H}_t=(c,o_0,a_0,o_1,\ldots,a_{t-1},o_t)`$ grows throughout the trajectory, whereas $g_k$, $p_t^k$, and $o_t^k$ represent the current subtask, compact local progress, and current observation. Completed subtasks capture global progress, while $p_t^k$ retains only subtask-relevant history. STEP-HRL therefore preserves long-horizon progress without repeatedly processing the full trajectory, reducing context length and token cost.

![Overview of STEP-HRL](./fig/overview.png)

The framework has three jointly trained components:

- **High-level policy:** uses completed subtasks and the final local progress of the previous subtask to generate the next subtask.
- **Low-level policy:** combines the current observation, subtask, and local progress to generate primitive actions.
- **Local progress policy:** iteratively summarizes subtask-relevant information from the previous progress, executed action, and resulting observation.

### Augmented Step-Level Transitions

An **augmented step-level transition** enriches each ordinary transition with local progress — $`(o_t^k,p_t^k,a_t^k,\hat{r}_t^k,o_{t+1}^k,p_{t+1}^k)`$.

## Installation

### Environment

```bash
conda create -n step-hrl python=3.10 -y
conda activate step-hrl
pip install -r requirements.txt
```

### Benchmarks

STEP-HRL is evaluated on [ScienceWorld](https://github.com/allenai/ScienceWorld) and [ALFWorld](https://github.com/alfworld/alfworld). Follow the official installation instructions for each benchmark before running the experiments.

## Dataset Preparation

Download the processed datasets from [Google Drive](https://drive.google.com/drive/folders/1vVRqWpG5Us4mzWY41Rk8YUerbgLF236P?usp=drive_link) and place them under `./dataset/alfworld` and `./dataset/scienceworld`. Then convert them into the training format:

```bash
python env/scienceworld/convert_data_memory.py --half -1
python env/alfworld/convert_data_memory.py --half -1
```

## Training

### 1. Behavior Cloning

Configure the experiment in [`config/step_bc.yaml`](./config/step_bc.yaml), then run:

```bash
deepspeed --num_gpus 8 train_bc.py
```

### 2. Offline Reinforcement Learning

First, configure data collection in [`config/step_collection.yaml`](./config/step_collection.yaml) and collect step-level transitions:

```bash
deepspeed --num_gpus 8 step_data_collection.py
```

For ScienceWorld, locate the collected file under `dataset/scienceworld/collect_data` and convert it with:

```bash
python env/scienceworld/convert_data_memory.py --half -1 -f <file_path>
```

Then configure offline RL in [`config/step_rl.yaml`](./config/step_rl.yaml) and run:

```bash
deepspeed --num_gpus 8 train_rl.py
```

> **Note:** ALFWorld tasks are comparatively simple, and behavior cloning alone can already achieve scores around 97. The additional improvement from offline RL is therefore expected to be modest on this benchmark.

## Evaluation

Configure the evaluation settings in [`config/eval_step.yaml`](./config/eval_step.yaml), then run:

```bash
deepspeed --num_gpus 8 eval_step.py
```

## Acknowledgements

This repository builds upon [GLIDER](https://github.com/NJU-RL/GLIDER). We thank its authors for their excellent work and for releasing their code.

## Citation

If you find STEP-HRL useful in your research, please consider starring this repository and citing our ACL 2026 paper:

```bibtex
@inproceedings{zhen-etal-2026-hierarchical,
  title     = {Hierarchical Reinforcement Learning with Augmented Step-Level Transitions for {LLM} Agents},
  author    = {Shuai Zhen and Yanhua Yu and Ruopei Guo and Nan Cheng and Yang Deng},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2026},
  pages     = {7035--7053},
  doi       = {10.18653/v1/2026.acl-long.318},
  url       = {https://aclanthology.org/2026.acl-long.318/}
}
```
