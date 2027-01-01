# Quantum Boltzmann Machine benchmarks

This repository contains a research notebook for comparing classical and quantum Boltzmann machines on synthetic Bernoulli-mixture data. These benchmarks provide a reference for the broader neural-operator surrogate research project.

## Notebook

Open [`QBM.ipynb`](QBM.ipynb) to explore:

- Enumeration of spin configurations and construction of Ising energies.
- Transverse-field Hamiltonians and thermal density matrices.
- Classical Boltzmann machine (BM), bounded QBM (bQBM), and exact QBM training.
- KL divergence, energy trajectories, and multi-seed comparisons.
- Parameter scans over system size and transverse-field strength.

The current notebook implements these benchmark models; it does not by itself establish neural-operator generalization to larger systems.

## Environment

The notebook uses Python, NumPy, PyTorch, SciPy, Matplotlib, and tqdm. For local use, install these dependencies and Jupyter in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib tqdm torch notebook
jupyter notebook
```

Open `QBM.ipynb` in Jupyter and select the environment's Python kernel. For a CUDA-enabled installation, select the appropriate PyTorch build for your system using the [official installation guide](https://pytorch.org/get-started/locally/).

The notebook automatically selects CUDA when available and otherwise uses the CPU. Exact diagonalization uses matrices of dimension 2^N × 2^N, so memory and computation grow rapidly with the number of spins. Start with small systems and a few seeds.

## Current execution notes

- The Google Colab Drive mounting cell is Colab-specific; skip it for local Jupyter execution.
- In the weight-unpacking demonstration cell, change `torch.rand(ln(paires))` to `torch.rand(len(pairs), device=device)` before running that example.
- The main benchmark configuration uses 10 spins, eight mixture components, and ten seeds (42–51). For preliminary local checks, reduce the system size and number of seeds.

## Generated outputs

The notebook includes code for saving results and figures, including:

| File | Purpose |
|---|---|
| `results_figure_a.pkl` | Serialized multi-seed benchmark results |
| `loss_histories_figure_a.npz` | Numerical loss histories |
| `qbm_figure_a10.png` | Training curves |
| `qbm_figure_b10.png` | Energy trajectories |
| `advantage_vs_N.png` | KL improvement per spin versus system size |
| `advantage_vs_Gamma.png` | KL improvement per spin versus transverse field |
| `results/results_N.pkl`, `results/results_gamma.pkl` | Saved parameter scans for subsequent analysis |

Results should be interpreted as numerical comparisons for the specified data, model sizes, and optimization settings, rather than evidence of universal quantum advantage.

## Reproducibility

Record the Python and package versions, device, seeds, system sizes, optimizer settings, and saved outputs for each run. The notebook uses NumPy and PyTorch seeds for the multi-seed evaluations, but exact reproducibility can also depend on the software and hardware environment.
