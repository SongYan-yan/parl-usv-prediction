# PARL-USV

**Control-Conditioned Physics-Anchored Residual Learning for Long-Horizon Trajectory Prediction of Underactuated USVs**

---

## Overview

Long-horizon trajectory prediction is essential for unmanned surface vehicles (USVs), especially for moving-horizon planning and model predictive control (MPC). However, accurate prediction remains challenging due to **underactuation**, **unmodeled disturbances**, **control-conditioned dynamics**, and **recursive error accumulation**.

This repository provides the implementation of **PARL** (Physics-Anchored Residual Learning), a hybrid framework that combines a coarse **Fossen 3-DOF** physical model with a **control-conditioned residual learning** network. The physical model provides a physically consistent nominal rollout, while the neural network learns only the residual corrections induced by unmodeled effects and disturbances. The entire residual sequence is generated in a **single forward pass**, reducing long-horizon error accumulation.

---

## Key Idea: Why Velocity-Level Residuals?

A central design choice of PARL is to learn **velocity-level residuals** rather than position- or acceleration-level corrections.

- **Position-level errors accumulate directly.** Small prediction mistakes at early steps are integrated into future positions, leading to rapid drift over long horizons.
- **Acceleration-level residuals are typically noisy** and require double integration to recover positions, which exacerbates error accumulation and reduces numerical stability.
- **Velocity-level errors propagate more smoothly** through kinematic integration. Correcting velocities allows the physical model to remain anchored to meaningful dynamics while still compensating for unmodeled effects.

Therefore, PARL decomposes the velocity update as:

\[
\hat{\nu}_{t+k} = \Phi_{\text{phy}}(\hat{\nu}_{t+k-1}, \tau_{t+k}) + \delta\nu_{t+k}(\mathcal{H}_t, \mathcal{U}_t)
\]

where \(\Phi_{\text{phy}}\) is the nominal Fossen 3-DOF propagation and \(\delta\nu\) is the learned residual conditioned on historical states and future control inputs.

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

## Experimental Highlights

Experiments are conducted on a real underactuated catamaran USV (0.8 m length, 9.25 kg, twin thrusters 0.38 m apart) with RTK-GPS, IMU, and PX4 autopilot logs at 10 Hz.

Key results include:

- **31.3% reduction in position MAE** at a 240-step horizon compared with a Transformer baseline.
- **Markedly slower error accumulation** than purely data-driven methods.
- Improved performance in **low-data training** and **cross-environment evaluation**.
- Demonstrated viability for **MPC-based moving-horizon control**.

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

## Future Work

Several directions remain open for further investigation:

- **Online adaptation** of residual models to changing environmental conditions (wind, waves, currents).
- **Extension to higher-fidelity models** (e.g., 6-DOF or additional disturbance states) while preserving real-time feasibility.
- **Uncertainty-aware residual prediction** for safety-critical MPC and collision avoidance.
- **Multi-USV cooperative prediction** and distributed control scenarios.
- **Improved parameter identification** and automatic calibration of the nominal Fossen model from limited field data.
- **Integration with learning-based MPC** and reinforcement learning for closed-loop underactuated control.

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{author2025parl,
  title   = {Control-Conditioned Physics-Anchored Residual Learning for Long-Horizon Prediction of Underactuated USVs},
  author  = {Author, Albert and Researcher, Bernard D.},
  journal = {IEEE Transactions on ...},
  year    = {2025}
}
```

---

## License

This project is released under the MIT License. See `LICENSE` for details.
