# FEWA-Rotting-Bandits

This repository contains a full Python implementation and empirical reproduction of the algorithms presented in the paper **"Rotting bandits are no harder than stochastic ones"** by Julien Seznec et al. (AISTATS 2019).

## Overview

In the classic stochastic multi-armed bandit problem, arms have fixed, unknown reward distributions. However, in many real-world applications (like content recommendation), arms **"rot"**—their expected rewards decrease as they are pulled more frequently. 

This project implements the **FEWA** (Filtering on Expanding Window Average) algorithm and its highly scalable variant **EFF-FEWA**, which are designed to achieve order-optimal, sub-linear regret in non-parametric rotting environments without requiring any prior knowledge of the decay rates or the horizon $T$.

## Algorithms Implemented

*   **`FEWA`**: The core algorithm that maintains expanding windows of averages to quickly detect and filter out rotting arms.
*   **`EFF-FEWA`**: An optimized variant that uses a geometric grid of window sizes ($h=2^j$), reducing the space and time complexity from $O(K \cdot t)$ to $O(K \log t)$.
*   **Baselines (`baselines.py`)**:
    *   `UCB1`: Standard stochastic algorithm.
    *   `SW-UCB`: Sliding-Window UCB (Garivier & Moulines, 2011).
    *   `D-UCB`: Discounted UCB (Garivier & Moulines, 2011).
    *   `wSWA`: Wrapper Sliding-Window Average (Levine et al., 2017).

## Requirements

*   Python 3.8+
*   NumPy
*   Matplotlib

Install dependencies using:
```bash
pip install numpy matplotlib
```

## Running the Experiments

The codebase includes two primary experimental suites that reproduce the figures from the original paper. Both scripts utilize Python's `multiprocessing` to parallelize trials across your CPU cores.

**1. Two-Arm Setting (Figure 1)**
Replicates an environment where Arm 1 is constant and Arm 2 undergoes a severe, abrupt drop after $T/4$ pulls.
```bash
python experiment_2_arm.py
```
*Outputs:* `fig1_2arm.png` (Plots Regret vs $L$ and Regret over time).

**2. Ten-Arm Setting (Figure 2)**
Replicates a highly complex heterogeneous environment with 1 constant arm and 9 rotting arms that drop drastically after exactly 1000 pulls.
```bash
python experiment_10_arm.py
```
*Outputs:* `fig2_10arm.png` (Plots Cumulative Regret and Per-Arm Regret).

## Structure
*   `fewa.py`: Contains the `FEWA` and `EffFEWA` implementations.
*   `environment.py`: Contains the `RottingArm` and `RottingBanditEnv` simulator logic.
*   `baselines.py`: Contains implementations of standard and non-stationary baseline algorithms.
*   `experiment_2_arm.py`: Runner for the 2-arm abrupt decay experiment.
*   `experiment_10_arm.py`: Runner for the 10-arm geometric decay experiment.
