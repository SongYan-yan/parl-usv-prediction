# main_system_history_only.py
# 纯历史信息版：仅使用历史状态序列（无未来控制输入）的连续预测与对比
# 支持多次重复实验（不同随机种子），输出均值±标准差和p值
# 新增 RMSE 计算（包括物理模型），物理模型递推采用零控制假设

import numpy as np
import torch
import os
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import time
from scipy import stats

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings("ignore", category=UserWarning)

from physics_model import PhysicsModel
from motion_predictor import (
    HistoryOnlyNormalizer,
    HistoryOnlyMotionPredictor,
    load_history_only_normalizer_from_config,
    create_history_only_predictor
)

SEEDS = [10, 42, 123, 234, 345, 456, 567, 678, 789, 999]

class HistoryOnlyShipMotionPredictionSystem:
    def __init__(self, df, seq_len=10, pred_steps=60, model_path=None, config_path=None, use_correction=True):
        self.df = df
        self.seq_len = seq_len
        self.pred_steps = pred_steps
        self.use_correction = use_correction

        if 'N' not in self.df.columns:
            self.df['N'] = (self.df['T_right'] - self.df['T_left']) * 0.19

        os.makedirs('/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/results_history_only', exist_ok=True)
        os.makedirs('/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/models_history_only', exist_ok=True)

        self.physics = PhysicsModel(
            mass=[9.82, 17.39],
            inertia=2.93,
            linear_damping=[4.61, 7.39, 2.53],
            quadratic_damping=[11.00, 33.63, 5.68]
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if config_path is None:
            config_path = f'/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/data1/history_only_normalizer_{seq_len}_{pred_steps}.pkl'
        self.normalizer = self._load_normalizer(config_path)

        if use_correction:
            if model_path is None:
                model_path = f'/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/models_history_only/best_history_model_{seq_len}_{pred_steps}.pth'
            self.predictor = create_history_only_predictor(
                physics_model=self.physics,
                model_path=model_path,
                config_path=config_path,
                sequence_length=seq_len,
                prediction_steps=pred_steps
            )
            self.residual_model = self.predictor.residual_model
        else:
            self.residual_model = None
            self.predictor = None

    def _load_normalizer(self, config_path):
        normalizer = load_history_only_normalizer_from_config(config_path)
        if normalizer is None:
            normalizer = HistoryOnlyNormalizer()
        return normalizer

    def run_continuous_prediction_20stride(self, dt=0.1):
        n_total = len(self.df)
        if n_total < self.seq_len:
            return None

        all_controls = self.df[['T_left', 'T_right', 'N']].to_numpy()
        all_states = self.df[['x', 'y', 'psi', 'u', 'v', 'r']].to_numpy()

        start_indices = []
        predictions = []
        true_segments = []

        current_idx = self.seq_len
        while current_idx < n_total:
            hist_start = current_idx - self.seq_len
            hist_end = current_idx

            if self.use_correction:
                self.predictor.reset_history()
                self.predictor.initialize_history(
                    initial_states=all_states[hist_start:hist_end],
                    initial_controls=all_controls[hist_start:hist_end]
                )

            current_state = all_states[current_idx - 1]

            pred_start = current_idx
            pred_end = min(current_idx + self.pred_steps, n_total)

            # 真实轨迹段
            true_seg = all_states[pred_start:pred_end]
            true_padded = np.full((self.pred_steps, 6), np.nan)
            true_padded[:len(true_seg)] = true_seg
            true_segments.append(true_padded)

            if self.use_correction:
                # 使用纯历史预测器（无未来控制）
                predicted_states = self.predictor.predict_multi_step_states(current_state, dt=dt)
                if len(predicted_states) < self.pred_steps:
                    pred_padded = np.full((self.pred_steps, 6), np.nan)
                    pred_padded[:len(predicted_states)] = predicted_states
                else:
                    pred_padded = predicted_states
                predictions.append(pred_padded)
            else:
                # 纯物理模型递推（无未来控制，采用零控制假设）
                predicted_states = []
                state = current_state.copy()
                for _ in range(self.pred_steps):
                    eta = state[:3]
                    nu = state[3:6]
                    tau_prop = np.array([0.0, 0.0, 0.0])  # 零控制
                    eta_pred, nu_pred = self.physics.update(eta, nu, tau_prop, dt)
                    next_state = np.concatenate([eta_pred, nu_pred])
                    predicted_states.append(next_state)
                    state = next_state
                predicted_states = np.array(predicted_states)
                if len(predicted_states) < self.pred_steps:
                    pred_padded = np.full((self.pred_steps, 6), np.nan)
                    pred_padded[:len(predicted_states)] = predicted_states
                else:
                    pred_padded = predicted_states
                predictions.append(pred_padded)

            start_indices.append(current_idx)
            current_idx += 10

        return {
            'start_indices': start_indices,
            'predictions': predictions,
            'true_segments': true_segments
        }


if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    seq_lengths = [10]
    pred_steps_list = [ 240]

    data_path = "/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/data1/002/lake1/quan8.1.csv"
    df = pd.read_csv(data_path)
    if 'N' not in df.columns:
        df['N'] = (df['T_right'] - df['T_left']) * 0.19

    baseline_stats = []          # MAE 统计
    baseline_rmse_stats = []     # RMSE 统计
    physics_stats = []           # 物理模型 MAE
    physics_rmse_stats = []      # 物理模型 RMSE
    example_traj = None

    for seq_len in seq_lengths:
        for pred_steps in pred_steps_list:
            # ---------- 物理模型（无未来控制，零控制假设） ----------
            system_physics = HistoryOnlyShipMotionPredictionSystem(
                df, seq_len=seq_len, pred_steps=pred_steps, use_correction=False
            )
            physics_results = system_physics.run_continuous_prediction_20stride()

            start_indices = physics_results['start_indices']
            physics_preds = physics_results['predictions']
            true_segments = physics_results['true_segments']
            n_windows = len(physics_preds)

            # 计算物理模型误差（MAE 和 RMSE）
            step_errors_physics = np.full((n_windows, pred_steps), np.nan)
            step_heading_errors_physics = np.full((n_windows, pred_steps), np.nan)
            for w in range(n_windows):
                true = true_segments[w]
                physics = physics_preds[w]
                for t in range(pred_steps):
                    if not np.isnan(true[t, 0]) and not np.isnan(physics[t, 0]):
                        step_errors_physics[w, t] = np.linalg.norm(physics[t, :2] - true[t, :2])
                    if not np.isnan(true[t, 2]) and not np.isnan(physics[t, 2]):
                        diff = (physics[t, 2] - true[t, 2] + np.pi) % (2*np.pi) - np.pi
                        step_heading_errors_physics[w, t] = np.abs(diff)

            physics_mae_pos = np.nanmean(step_errors_physics)
            physics_mae_heading = np.nanmean(step_heading_errors_physics) * 180 / np.pi
            physics_rmse_pos = np.sqrt(np.nanmean(step_errors_physics ** 2))
            physics_rmse_heading = np.sqrt(np.nanmean(step_heading_errors_physics ** 2)) * 180 / np.pi
            physics_step_mean_pos = np.nanmean(step_errors_physics, axis=0)
            physics_step_mean_heading = np.nanmean(step_heading_errors_physics, axis=0) * 180 / np.pi

            # ---------- 纯历史混合模型（多种子） ----------
            history_seed_pos = []          # MAE 位置
            history_seed_heading = []      # MAE 航向
            history_seed_rmse_pos = []     # RMSE 位置
            history_seed_rmse_heading = [] # RMSE 航向
            history_seed_step_pos = []
            history_seed_step_heading = []

            first_seed_preds = None

            for seed in SEEDS:
                model_path = f'/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/models_history_only/best_history_model_{seq_len}_{pred_steps}_seed{seed}.pth'
                if not os.path.exists(model_path):
                    continue

                system_history = HistoryOnlyShipMotionPredictionSystem(
                    df, seq_len=seq_len, pred_steps=pred_steps, model_path=model_path, use_correction=True
                )
                history_results = system_history.run_continuous_prediction_20stride()

                if len(history_results['predictions']) != n_windows:
                    continue

                if seed == SEEDS[0]:
                    first_seed_preds = history_results['predictions']

                # 计算该种子的误差
                step_errors_history = np.full((n_windows, pred_steps), np.nan)
                step_heading_errors_history = np.full((n_windows, pred_steps), np.nan)
                for w in range(n_windows):
                    true = true_segments[w]
                    hist = history_results['predictions'][w]
                    for t in range(pred_steps):
                        if not np.isnan(true[t, 0]) and not np.isnan(hist[t, 0]):
                            step_errors_history[w, t] = np.linalg.norm(hist[t, :2] - true[t, :2])
                        if not np.isnan(true[t, 2]) and not np.isnan(hist[t, 2]):
                            diff = (hist[t, 2] - true[t, 2] + np.pi) % (2*np.pi) - np.pi
                            step_heading_errors_history[w, t] = np.abs(diff)

                # MAE
                seed_mae_pos = np.nanmean(step_errors_history)
                seed_mae_heading = np.nanmean(step_heading_errors_history) * 180 / np.pi
                history_seed_pos.append(seed_mae_pos)
                history_seed_heading.append(seed_mae_heading)

                # RMSE
                seed_rmse_pos = np.sqrt(np.nanmean(step_errors_history ** 2))
                seed_rmse_heading = np.sqrt(np.nanmean(step_heading_errors_history ** 2)) * 180 / np.pi
                history_seed_rmse_pos.append(seed_rmse_pos)
                history_seed_rmse_heading.append(seed_rmse_heading)

                # 步长平均误差（用于绘图）
                seed_step_mean_pos = np.nanmean(step_errors_history, axis=0)
                seed_step_mean_heading = np.nanmean(step_heading_errors_history, axis=0) * 180 / np.pi
                history_seed_step_pos.append(seed_step_mean_pos)
                history_seed_step_heading.append(seed_step_mean_heading)

            if len(history_seed_pos) == 0:
                continue

            # ---------- 汇总统计 ----------
            # MAE
            history_mean_pos = np.mean(history_seed_pos)
            history_std_pos = np.std(history_seed_pos)
            history_mean_heading = np.mean(history_seed_heading)
            history_std_heading = np.std(history_seed_heading)

            # RMSE
            history_mean_rmse_pos = np.mean(history_seed_rmse_pos)
            history_std_rmse_pos = np.std(history_seed_rmse_pos)
            history_mean_rmse_heading = np.mean(history_seed_rmse_heading)
            history_std_rmse_heading = np.std(history_seed_rmse_heading)

            # 步长平均误差（用于绘图）
            history_step_mean_pos = np.mean(history_seed_step_pos, axis=0)
            history_step_std_pos = np.std(history_seed_step_pos, axis=0)
            history_step_mean_heading = np.mean(history_seed_step_heading, axis=0)
            history_step_std_heading = np.std(history_seed_step_heading, axis=0)

            # 配对t检验（使用 MAE）
            physics_pos_list = [physics_mae_pos] * len(history_seed_pos)
            physics_heading_list = [physics_mae_heading] * len(history_seed_heading)
            t_stat_pos, p_value_pos = stats.ttest_rel(history_seed_pos, physics_pos_list)
            t_stat_heading, p_value_heading = stats.ttest_rel(history_seed_heading, physics_heading_list)

            baseline_stats.append({
                'seq_len': seq_len,
                'pred_steps': pred_steps,
                'mean_pos': history_mean_pos,
                'std_pos': history_std_pos,
                'mean_heading': history_mean_heading,
                'std_heading': history_std_heading,
                'p_value_pos': p_value_pos,
                'p_value_heading': p_value_heading
            })
            baseline_rmse_stats.append({
                'seq_len': seq_len,
                'pred_steps': pred_steps,
                'mean_rmse_pos': history_mean_rmse_pos,
                'std_rmse_pos': history_std_rmse_pos,
                'mean_rmse_heading': history_mean_rmse_heading,
                'std_rmse_heading': history_std_rmse_heading
            })
            physics_stats.append({
                'seq_len': seq_len,
                'pred_steps': pred_steps,
                'mae_pos': physics_mae_pos,
                'mae_heading': physics_mae_heading,
                'rmse_pos': physics_rmse_pos,
                'rmse_heading': physics_rmse_heading
            })

            # ---------- 绘图 ----------
            steps = np.arange(1, pred_steps + 1)

            plt.figure(figsize=(10, 6))
            plt.plot(steps, history_step_mean_pos, 'b-', linewidth=2, label='History-Only Hybrid (MAE)')
            plt.fill_between(steps,
                             history_step_mean_pos - history_step_std_pos,
                             history_step_mean_pos + history_step_std_pos,
                             color='blue', alpha=0.2, label='Hybrid ±1 std')
            plt.plot(steps, physics_step_mean_pos, 'r--', linewidth=2, label='Physics-Only (zero control)')
            plt.xlabel('Prediction Step')
            plt.ylabel('Mean Position Error (m)')
            plt.title(f'Prediction Error vs. Step (seq={seq_len}, pred={pred_steps})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            save_path = f'/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/results_history_only/step_error_history_{seq_len}_{pred_steps}.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()

            plt.figure(figsize=(10, 6))
            plt.plot(steps, history_step_mean_heading, 'b-', linewidth=2, label='History-Only Hybrid (MAE)')
            plt.fill_between(steps,
                             history_step_mean_heading - history_step_std_heading,
                             history_step_mean_heading + history_step_std_heading,
                             color='blue', alpha=0.2, label='Hybrid ±1 std')
            plt.plot(steps, physics_step_mean_heading, 'r--', linewidth=2, label='Physics-Only (zero control)')
            plt.xlabel('Prediction Step')
            plt.ylabel('Mean Heading Error (deg)')
            plt.title(f'Heading Error vs. Step (seq={seq_len}, pred={pred_steps})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            save_path_heading = f'/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/results_history_only/step_heading_error_history_{seq_len}_{pred_steps}.png'
            plt.savefig(save_path_heading, dpi=300, bbox_inches='tight')
            plt.close()

            # ---------- 打印误差摘要 ----------
            print(f"\n{'='*60}")
            print(f"PREDICTION ERROR SUMMARY (seq={seq_len}, pred={pred_steps})")
            print(f"{'='*60}")
            print(f"Physics-Only (zero control):        MAE: {physics_mae_pos:.4f} m, heading {physics_mae_heading:.2f} deg")
            print(f"Physics-Only (zero control):        RMSE: {physics_rmse_pos:.4f} m, heading {physics_rmse_heading:.2f} deg")
            print(f"History-Only Hybrid (MAE, mean±std, {len(history_seed_pos)} seeds): {history_mean_pos:.4f} ± {history_std_pos:.4f} m, "
                  f"heading {history_mean_heading:.2f} ± {history_std_heading:.2f} deg")
            print(f"History-Only Hybrid (RMSE, mean±std): {history_mean_rmse_pos:.4f} ± {history_std_rmse_pos:.4f} m, "
                  f"heading {history_mean_rmse_heading:.2f} ± {history_std_rmse_heading:.2f} deg")
            impr_pos = (physics_mae_pos - history_mean_pos) / physics_mae_pos * 100
            impr_heading = (physics_mae_heading - history_mean_heading) / physics_mae_heading * 100
            print(f"Improvement (MAE):                {impr_pos:+.1f}% (pos), {impr_heading:+.1f}% (heading)")
            print(f"Paired t-test p-value (MAE):      pos p={p_value_pos:.4f}, heading p={p_value_heading:.4f}")
            if p_value_pos < 0.05:
                print("  Position improvement is statistically significant (p < 0.05)")
            else:
                print("  Position improvement is NOT statistically significant (p >= 0.05)")

            # ---------- 保存20→60示例轨迹 ----------
            if seq_len == 20 and pred_steps == 60 and first_seed_preds is not None:
                w = 0
                start = start_indices[w]
                true = true_segments[w]
                physics = physics_preds[w]
                hybrid = first_seed_preds[w]
                example_traj = {'true': true, 'physics': physics, 'hybrid': hybrid, 'start': start}

    # ---------- 最终汇总表格 ----------
    print("\n" + "=" * 60)
    print("各组合总体误差统计（纯历史混合模型，MAE 均值±标准差）")
    print("=" * 60)
    for stat in baseline_stats:
        print(f"{stat['seq_len']}→{stat['pred_steps']}: "
              f"位置 {stat['mean_pos']:.4f}±{stat['std_pos']:.4f} m, "
              f"航向 {stat['mean_heading']:.2f}±{stat['std_heading']:.2f} deg, "
              f"p_pos={stat['p_value_pos']:.4f}, p_heading={stat['p_value_heading']:.4f}")

    print("\n" + "=" * 60)
    print("各组合总体误差统计（纯历史混合模型，RMSE 均值±标准差）")
    print("=" * 60)
    for stat in baseline_rmse_stats:
        print(f"{stat['seq_len']}→{stat['pred_steps']}: "
              f"位置 {stat['mean_rmse_pos']:.4f}±{stat['std_rmse_pos']:.4f} m, "
              f"航向 {stat['mean_rmse_heading']:.2f}±{stat['std_rmse_heading']:.2f} deg")

    print("\n" + "=" * 60)
    print("各组合总体误差统计（纯物理模型，零控制假设）")
    print("=" * 60)
    for stat in physics_stats:
        print(f"{stat['seq_len']}→{stat['pred_steps']}: "
              f"MAE 位置 {stat['mae_pos']:.4f} m, 航向 {stat['mae_heading']:.2f} deg; "
              f"RMSE 位置 {stat['rmse_pos']:.4f} m, 航向 {stat['rmse_heading']:.2f} deg")

    # ---------- 绘制XY轨迹图 ----------
    if example_traj is not None:
        print("\n" + "=" * 60)
        print("绘制20→60组合第一个窗口的XY轨迹对比图")
        print("=" * 60)
        true = example_traj['true']
        physics = example_traj['physics']
        hybrid = example_traj['hybrid']
        start = example_traj['start']

        plt.figure(figsize=(8, 6))
        plt.plot(true[:, 0], true[:, 1], 'g-', linewidth=2, label='Ground Truth')
        plt.plot(physics[:, 0], physics[:, 1], 'r--', linewidth=2, label='Physics-Only (zero control)')
        plt.plot(hybrid[:, 0], hybrid[:, 1], 'b-', linewidth=2, label='History-Only Hybrid')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title(f'Trajectory Comparison (seq=20→60, start={start})')
        plt.legend()
        plt.grid(True)
        plt.axis('equal')
        save_path_traj = '/home/s/LSTM_project/dealing1/hybrid/Hybrid 1/results_history_only/trajectory_comparison.png'
        plt.savefig(save_path_traj, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"XY轨迹对比图已保存至: {save_path_traj}")

    print("\n所有组合处理完成！")