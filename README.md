# Multi-Fidelity Training of Neural Operator Policies for PDE Control

This repository trains neural operator policies that stabilize the chaotic Kuramoto-Sivashinsky (KS) equation. The policies are trained by differentiating through a numerical solver. In many PDE control problems, high-fidelity simulations are expensive to produce, so only a few of them are available for training, and the gradients estimated from them are noisy. Low-fidelity simulations are cheap and abundant, but less accurate. In this project, many low-fidelity simulations are used as a control variate to reduce the variance of the gradient estimated from a few high-fidelity simulations.

The approach combines the neural operator control framework CINOC [1] with the multi-fidelity policy gradient method MFPG [2]. With only 2 high-fidelity simulations per update, the multi-fidelity policy reaches a 12% lower final energy and a 20% lower control effort than a policy trained on the same number of high-fidelity simulations alone. Its final energy is within 8% of a policy trained with 32 times more high-fidelity simulations.

## Contents

- [Problem](#problem)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Results](#results)
- [Extension to other equations](#extension-to-other-equations)
- [References](#references)

## Problem

The controlled KS equation on a periodic domain of length $L = 22$ is

```math
u_t + u \, u_x + u_{xx} + u_{xxxx} = f(x, t),
```

where $u(x, t)$ is the state and $f(x, t)$ is the control force. Without control, the solution is chaotic.

The force is applied by $M = 8$ fixed actuators, equally spaced on the domain:

```math
f(x, t) = \sum_{i=1}^{M} a_i(t) \, \exp\left(-\frac{(x - \xi_i)^2}{2 \sigma^2}\right),
```

where $\xi_i$ is the position of actuator $i$, $a_i(t) \in [-1, 1]$ is its intensity, and $\sigma = 1$ is the width of its influence. Distances are periodic.

The objective is to bring the state to zero with a small control effort:

```math
J = 10 \, \langle u^2 \rangle + 0.001 \, \langle a^2 \rangle,
```

where $\langle \cdot \rangle$ is the average over time and over the grid points or the actuators. The first term is the energy of the state and the second term is the control effort.

## Method

### Policy

The policy is a DeepONet shared by all actuators. For each actuator, the branch network encodes the local state and its gradient, and the trunk network encodes the position of the actuator. The two outputs are joined and mapped to the intensity $a_i$.

The local observation is always interpolated to 20 points, so the same policy can be used on grids of different resolution. This property makes multi-fidelity training possible.

### Solver

The equation is solved with a Fourier pseudo-spectral method. The linear terms use the Crank-Nicolson scheme, while the nonlinear term and the force are explicit. The solver is implemented in JAX, and the gradient of the objective is computed by automatic differentiation through the whole simulation.

Two resolutions of the same solver are used:

| Fidelity | Grid points |
|---|---|
| High (fine) | 8192 |
| Low (coarse) | 512 |

### Multi-fidelity gradient

Each update uses $N_h = 2$ fine simulations and $N_h + N_l = 32$ coarse simulations. The first $N_h$ coarse simulations start from the same initial states as the fine ones. Each fine gradient $g_i^h$ is corrected with the coarse gradient $g_i^l$ of the same initial state:

```math
z_i = g_i^h + c \left(g_i^l - \bar{g}^l\right), \qquad c = -\rho \, \frac{\sigma_h}{\sigma_l},
```

where

- $\bar{g}^l$ is the average of all the coarse gradients,
- $\rho$ is the correlation between the fine and the coarse gradients,
- $\sigma_h$ and $\sigma_l$ are the standard deviations of the fine and the coarse gradients.

The policy is updated with the average of the corrected gradients $z_i$. When the two fidelities are strongly correlated, the correction removes a large part of the variance of the gradient. The values of $\rho$, $\sigma_h$ and $\sigma_l$ are estimated with moving averages during training, and the correction is not applied if $\rho \le 0$.

MFPG was introduced for the REINFORCE algorithm. Here, its control variate is applied to gradients computed through the differentiable solver.

### Compared methods

| Name | Simulations per update | Role |
|---|---|---|
| `coarse_b64` | 64 coarse | Low fidelity only |
| `fine_b2` | 2 fine | High fidelity only, small batch |
| `mfpg` | 2 fine and 32 coarse | Multi-fidelity |
| `fine_b64` | 64 fine | High fidelity only, large batch (reference) |

## Repository structure

```text
├── train.py              Training script
├── evaluate.py           Evaluation script
├── requirements.txt      Python dependencies
├── Makefile              Build of the C++ programs
├── configs/
│   ├── ks1d.yaml         Full experiment
│   └── test.yaml         Short experiment for testing
├── src/
│   ├── envs/ks1d.py      KS solver, actuators and initial states
│   ├── model.py          Policy network
│   ├── training.py       Objective, gradient estimators and training loop
│   ├── evaluation.py     Evaluation of the trained policies
│   └── plots.py          Figures
├── cpp/
│   ├── train.cpp         C++ version of train.py
│   └── evaluate.cpp      C++ version of evaluate.py
└── results/
    ├── params/           Trained parameters and training times
    ├── figures/          Figures
    └── summary.txt       Summary table
```

## Installation

Python 3.11 or newer is required. The packages are installed in a virtual environment.

```bash
git clone https://github.com/ZiadKandil/Multi-Fidelity-Training-of-Neural-Operator-Policies-for-PDE-Control.git
cd Multi-Fidelity-Training-of-Neural-Operator-Policies-for-PDE-Control
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The C++ programs are optional. After completing the steps above, they can be built on Ubuntu or WSL:

```bash
make setup
make
```

| Command | Action |
|---|---|
| `make setup` | Install the compiler and the Python development files |
| `make` | Build both programs |
| `make train` | Build only `cpp/train` |
| `make evaluate` | Build only `cpp/evaluate` |
| `make clean` | Delete the programs |

## Usage

All commands are run from the main folder. The C++ programs call the functions in `src/` through pybind11 and use the same files as the Python scripts, so the two versions are interchangeable.

### Training

| Task | Python | C++ |
|---|---|---|
| All methods | `python train.py` | `./cpp/train` |
| One method | `python train.py --experiment mfpg` | `./cpp/train configs/ks1d.yaml mfpg` |
| Short test | `python train.py --config configs/test.yaml` | `./cpp/train configs/test.yaml` |

The full experiment trains 80 policies (4 methods, 20 seeds), which took about 30 hours in total. A GPU is recommended.

### Evaluation

| Task | Python | C++ |
|---|---|---|
| Full experiment | `python evaluate.py` | `./cpp/evaluate` |
| Short test | `python evaluate.py --config configs/test.yaml` | `./cpp/evaluate configs/test.yaml` |

The trained parameters are included in `results/params`, so the evaluation can be run without training. The evaluation requires the parameters of all the methods in the configuration file.

The short test writes to the same `results` folder as the full experiment. The original files can be restored with `git checkout results`.

### Output files

| File | Content |
|---|---|
| `results/params/<method>_seed<seed>.msgpack` | Parameters of one policy |
| `results/params/<method>_times.txt` | Training time of each seed, in seconds |
| `results/summary.txt` | Summary table |
| `results/figures/*.png` | Figures shown in the [Results](#results) section |

## Configuration

The experiments are defined by the YAML files in `configs/`. The values of the full experiment are:

| Parameter | Value | Description |
|---|---|---|
| `L_domain` | 22.0 | Length of the domain |
| `n_agents` | 8 | Number of actuators |
| `sigma` | 1.0 | Width of the influence of each actuator |
| `dt` | 0.05 | Time step |
| `N_fine` | 8192 | Grid points, high fidelity |
| `N_coarse` | 512 | Grid points, low fidelity |
| `features` | [64, 64] | Layers of the branch network |
| `pool_size` | 128 | Number of training initial states |
| `pool_seed` | 42 | Random seed of the training initial states |
| `T_steps` | 200 | Time steps of each training simulation |
| `epochs` | 500 | Number of updates |
| `learning_rate` | 0.001 | Initial learning rate |
| `seeds` | 42 to 61 | Random seeds, one policy for each |
| `N_l` | 30 | Additional coarse simulations per update |
| `eta_ma` | 0.95 | Coefficient of the moving averages |
| `eval_steps` | 400 | Time steps of each test simulation |
| `eval_states` | 10 | Number of test initial states |
| `eval_seed` | 123 | Random seed of the test initial states |

Each method is an entry of `experiments`:

```yaml
experiments:
  mfpg: {use_cv: true, batch: 2, coarse: false}
```

where `use_cv` activates the control variate, `batch` is the number of initial states per update, and `coarse` selects the grid used for training when the control variate is not active.

## Results

### Test setup

Each method is trained with 20 random seeds. All policies are tested on the fine grid, from the same 10 initial states, which are not used in training. The test simulations last 20 time units, twice as long as the training simulations. The initial states are obtained by simulating the uncontrolled equation from random noise for 1000 time units (Figure 1).

![Initial states](results/figures/initial_states.png)

**Figure 1.** Three of the initial states used for testing.

### Effect of the control

Figure 2 compares the same initial state without and with control. Without control, the waves persist and the energy stays close to 1. With the multi-fidelity policy, the energy decreases by about four orders of magnitude.

![Evolution without and with control](results/figures/evolution.png)

**Figure 2.** Evolution without control (left), with the `mfpg` policy (center), and energy over time (right).

### Comparison of the methods

The table shows the mean over the 20 seeds and the 10 initial states. Lower values are better.

| | `coarse_b64` | `fine_b2` | `mfpg` | `fine_b64` |
|---|---:|---:|---:|---:|
| Mean energy (×10⁻²) | 5.742 | 5.730 | 5.726 | 5.725 |
| Final energy (×10⁻⁴) | 1.913 | 1.411 | 1.239 | 1.152 |
| Control effort | 0.2536 | 0.1436 | 0.1143 | 0.0965 |
| Cost | 0.5745 | 0.5731 | 0.5727 | 0.5725 |
| Training time per policy (s) | 427 | 169 | 475 | 4383 |

Compared with the other methods, `mfpg` gives:

| Compared with | Final energy | Control effort | Training time |
|---|---:|---:|---:|
| `coarse_b64` | −35% | −55% | 1.1 times longer |
| `fine_b2` | −12% | −20% | 2.8 times longer |
| `fine_b64` | +8% | +18% | 9.2 times shorter |

- With the same number of fine simulations as `fine_b2`, the control variate gives a lower final energy and a lower effort.
- Training only on the coarse grid gives the highest final energy and effort, with a training time similar to `mfpg`.
- The large fine batch gives the best policies, at a much higher training cost.

All the policies stabilize the equation, so their mean energy and cost are almost the same. The methods differ in the final energy and in the control effort needed to keep the state close to zero (Figure 3). The policy trained only on the coarse grid has a higher final energy and uses more effort than the policies trained on the fine grid. The multi-fidelity policy closes about 89% of the gap between `coarse_b64` and `fine_b64` in both quantities, compared with 66% and 70% for `fine_b2`.

![Energy, effort and cost over time](results/figures/curves.png)

**Figure 3.** Energy, control effort and cost over time, averaged over seeds and initial states.

### Variability between seeds

Figure 4 shows the results of each seed. `mfpg` has a lower final energy and a lower effort than `coarse_b64` and `fine_b2` for all 20 seeds.

![Results for each seed](results/figures/per_seed.png)

**Figure 4.** Final energy (left) and control effort (right) for each seed. The dashed lines are the means.

### Reproducibility

All random seeds are fixed in the configuration files. Small numerical differences are expected between different hardware, and the training times depend on the hardware.

## References

The solver, the policy network and the single-fidelity training are adapted from CINOC [1]. The control variate follows MFPG [2].

[1] P. Zanotta, D. Roy Sarkar, H. Zheng, S. Goswami, J. Drgoňa. *CINOC: Cardinality-Invariant Neural Operator Policies for Scalable PDE Control.* ICML, 2026. [Paper](https://arxiv.org/abs/2605.25867) | [Code](https://github.com/SOLARIS-JHU/CINOC)

[2] X. Liu, C. Neary, K. Gupta, W. A. Suttle, C. Ellis, U. Topcu, D. Fridovich-Keil. *A Multi-Fidelity Control Variate Approach for Policy Gradient Estimation.* TMLR, 2026. [Paper](https://arxiv.org/abs/2503.05696) | [Project page](https://xinjie-liu.github.io/mfpg-rl/)
