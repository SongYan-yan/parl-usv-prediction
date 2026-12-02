# PARL-USV

**Control-Conditioned Physics-Anchored Residual Learning for Long-Horizon Trajectory Prediction of Underactuated USVs**

---

## Overview

Long-horizon trajectory prediction is essential for unmanned surface vehicles (USVs), especially for moving-horizon planning and model predictive control (MPC). However, accurate prediction remains challenging due to **underactuation**, **unmodeled disturbances**, **control-conditioned dynamics**, and **recursive error accumulation**.

This repository provides the implementation of **PARL** (Physics-Anchored Residual Learning), a hybrid framework that combines a coarse **Fossen 3-DOF** physical model with a **control-conditioned residual learning** network. The physical model provides a physically consistent nominal rollout, while the neural network learns only the residual corrections induced by unmodeled effects and disturbances. The entire residual sequence is generated in a **single forward pass**, reducing long-horizon error accumulation.

---


## Method: Physics + Deep Learning

The PARL framework consists of four main modules:

1. **Physics-Anchored Velocity Decomposition**  
   A coarse Fossen 3-DOF model (surge, sway, yaw) provides a physically consistent nominal rollout. The neural network learns only the residual correction.

2. **Control-Conditioned Dual-GRU Encoding**  
   Two GRU encoders separately process:
   - historical state sequence \(\mathcal{H}_t\)
   - future control sequence \(\mathcal{U}_t\)  
   Their latent representations are concatenated to form a joint state-control embedding.

3. **One-Shot Residual Sequence Generation**  
   Instead of autoregressively predicting one residual at a time, an MLP decodes the fused embedding into the **entire future residual sequence** in a single forward pass. This eliminates recursive feedback within the neural module and mitigates compounding errors.

4. **Physics-Based Recursive Rollout**  
   The predicted residuals are added to the nominal physics rollout step by step. Corrected velocities are then integrated through vessel kinematics to produce the final long-horizon trajectory.

The network is trained with an **open-loop supervision** strategy: residuals are computed against the discrepancy between ground-truth velocities and the nominal Fossen rollout using ground-truth states at each step. This isolates predictable unmodeled dynamics without forcing the network to correct its own previous errors during training.

---

## Repository Structure (Planned)

```text
parl-usv/
├── fossen3dof-param-fit/      # 3-DOF hydrodynamic parameter fitting
├── parl/                      # PARL model, training, and inference
├── data/                      # Example data and preprocessing scripts
├── experiments/               # Long-horizon, data-efficiency, cross-env tests
├── mpc-eval/                  # MPC evaluation scripts
└── README.md
```

---


## License

This project is released under the MIT License. See `LICENSE` for details.
