# Can Weak Diffusion Priors Restore Remote Sensing Images? An Empirical Study of Cloud Removal

![Process Overview](figures/output.png)

## Environment Setup

Create the Python environment using:

```bash
conda env create -f environment.yml
conda activate weak-diffusion
```

## Cross-Domain Inverse Problem Solving

This section evaluates how diffusion priors generalize across domains.

### Relevant Files

* `dps_recon.py` — Diffusion Posterior Sampling (DPS) baseline.
* `weak_recon.py` — Our method.

### Important Arguments

| Argument           | Description                                           |
| ------------------ | ----------------------------------------------------- |
| `--task`           | Inverse problem type (`cloud10`, `cloud20`, etc.) |
| `--dataset`        | Dataset to corrupt (`church`, `celeba`, `bedroom`, `whu`)    |
| `--model`          | Pretrained diffusion model domain                     |
| `--start`, `--end` | Image index range                                     |
| `--gpu`            | GPU id                                                |

### Example Usage

Run the method for cloud removal:

```bash
python weak_recon.py --gpu 0 --task cloud10 --dataset whu --model whu --start 0 --end 100 --save_process
```
Run this for cloud opacity levels from 10 (`cloud10`) to 100 (`cloud100`). 

## Results

![Results](figures/results.png)

![Results](figures/reconstruction.png)