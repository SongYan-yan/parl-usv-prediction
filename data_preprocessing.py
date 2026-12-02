# preprocess_future_control.py
# 输入特征：[T_left, T_right, N, u, v, r]（当前观测） + 未来 pred_steps 步的控制量（每步 T_left, T_right, N）
# 输出标签：未来 pred_steps 步的残差 [res_u, res_v, res_r]

import pandas as pd
import numpy as np
import os
import pickle
import glob

class FutureControlNormalizer:
    """归一化器：输入 (6 + 3*pred_steps) 维，输出 3*pred_steps 维残差"""
    def __init__(self, pred_steps, train_residual_mean=None, train_residual_std=None):
        self.pred_steps = pred_steps
        # 输入归一化参数（控制量 + 速度）
        self.T_min, self.T_max = 2.0, 12.0
        self.T_range = self.T_max - self.T_min
        self.N_max = (self.T_max - self.T_min) * 0.19  # 6.0 Nm
        self.u_max, self.v_max, self.r_max = 1.3, 0.45, 0.45

        # 残差标准化参数
        if train_residual_mean is not None and train_residual_std is not None:
            self.res_u_mean, self.res_v_mean, self.res_r_mean = train_residual_mean
            self.res_u_std = max(train_residual_std[0], 1e-8)
            self.res_v_std = max(train_residual_std[1], 1e-8)
            self.res_r_std = max(train_residual_std[2], 1e-8)
        else:
            self.res_u_mean = self.res_v_mean = self.res_r_mean = 0.0
            self.res_u_std = self.res_v_std = self.res_r_std = 1.0

    def normalize_input(self, features):
        """
        features: (n, 6 + 3*pred_steps)
        前6个为 T_left, T_right, N, u, v, r，后面为控制序列（按 T_left, T_right, N 顺序排列）
        """
        norm = features.copy()
        # 当前观测归一化（控制量 + 速度）
        norm[:, 0] = (features[:, 0] - self.T_min) / self.T_range   # T_left
        norm[:, 1] = (features[:, 1] - self.T_min) / self.T_range   # T_right
        norm[:, 2] = features[:, 2] / self.N_max                    # N
        norm[:, 3] = features[:, 3] / self.u_max                    # u
        norm[:, 4] = features[:, 4] / self.v_max                    # v
        norm[:, 5] = features[:, 5] / self.r_max                    # r
        # 未来控制量归一化（每个控制点）
        for t in range(self.pred_steps):
            idx = 6 + t*3
            norm[:, idx]   = (features[:, idx] - self.T_min) / self.T_range      # T_left
            norm[:, idx+1] = (features[:, idx+1] - self.T_min) / self.T_range    # T_right
            norm[:, idx+2] = features[:, idx+2] / self.N_max                     # N
        return np.clip(norm, -1, 1)

    def normalize_residuals(self, residuals):
        norm = residuals.copy()
        norm[:, 0] = (residuals[:, 0] - self.res_u_mean) / self.res_u_std
        norm[:, 1] = (residuals[:, 1] - self.res_v_mean) / self.res_v_std
        norm[:, 2] = (residuals[:, 2] - self.res_r_mean) / self.res_r_std
        return norm

    def denormalize_residuals(self, normalized):
        denorm = normalized.copy()
        denorm[:, 0] = normalized[:, 0] * self.res_u_std + self.res_u_mean
        denorm[:, 1] = normalized[:, 1] * self.res_v_std + self.res_v_mean
        denorm[:, 2] = normalized[:, 2] * self.res_r_std + self.res_r_mean
        return denorm

def load_multiple_datasets(file_patterns):
    all_dfs = []
    for pattern in file_patterns:
        files = glob.glob(pattern)
        for f in files:
            df = pd.read_csv(f)
            df['file_id'] = os.path.basename(f)
            all_dfs.append(df)
    if not all_dfs:
        raise ValueError(f"未找到任何文件，请检查路径模式：{file_patterns}")
    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"合并后数据集大小：{len(combined)} 行")
    return combined

def analyze_residual_statistics(df_list, residual_cols=['res_u','res_v','res_r']):
    all_res = []
    for df in df_list:
        if all(c in df.columns for c in residual_cols):
            all_res.append(df[residual_cols].values)
    if not all_res:
        raise ValueError("数据中缺少残差列，请先计算残差。")
    stacked = np.vstack(all_res)
    means = stacked.mean(axis=0)
    stds = stacked.std(axis=0)
    stds = np.maximum(stds, 1e-8)
    print(f"残差统计：均值={means}, 标准差={stds}")
    return means, stds

def create_samples(df, pred_steps):
    """
    生成样本：每个时刻 i，输入为当前观测 (T_left,T_right,N,u,v,r) + 未来 pred_steps 步的控制（T_left,T_right,N）
    输出为未来 pred_steps 步的残差。
    要求文件长度至少为 pred_steps + 1（因为需要未来数据）。
    """
    samples = []
    for file_id in df['file_id'].unique():
        sub = df[df['file_id'] == file_id].copy().reset_index(drop=True)
        if len(sub) < pred_steps + 1:
            print(f"  文件 {file_id} 长度 {len(sub)} < {pred_steps+1}，跳过")
            continue
        sub['N'] = (sub['T_right'] - sub['T_left']) * 0.19
        # 提取数据：当前观测 = T_left, T_right, N, u, v, r
        cur_obs = sub[['T_left','T_right','N','u','v','r']].values   # (n,6)
        controls = sub[['T_left','T_right','N']].values               # (n,3)
        residuals = sub[['res_u','res_v','res_r']].values             # (n,3)

        for i in range(len(sub) - pred_steps):
            # 当前观测
            cur_state = cur_obs[i]   # (6,)
            # 未来控制序列（从 i+1 到 i+pred_steps）
            future_ctrl = controls[i+1 : i+1+pred_steps]  # (pred_steps, 3)
            # 未来残差
            future_res = residuals[i+1 : i+1+pred_steps]  # (pred_steps, 3)
            if future_ctrl.shape[0] == pred_steps:
                # 拼接输入：当前观测 + 控制序列展开
                input_vec = np.concatenate([cur_state, future_ctrl.flatten()])  # (6+3*pred_steps,)
                samples.append({
                    'input': input_vec,
                    'residual': future_res,
                    'file_id': file_id,
                    'time_idx': i
                })
    return samples

def arrays_from_samples(samples):
    if not samples:
        return None
    return {
        'input': np.array([s['input'] for s in samples]),
        'residual': np.array([s['residual'] for s in samples])
    }

def preprocess_one_combination(pred_steps, train_patterns, val_patterns, test_patterns,
                               base_data_dir, global_normalizer):
    print(f"\n{'='*60}")
    print(f"预处理 pred_steps={pred_steps}")
    print(f"{'='*60}")

    train_df = load_multiple_datasets(train_patterns)
    val_df   = load_multiple_datasets(val_patterns)
    test_df  = load_multiple_datasets(test_patterns)

    train_samples = create_samples(train_df, pred_steps)
    val_samples   = create_samples(val_df, pred_steps)
    test_samples  = create_samples(test_df, pred_steps)
    print(f"  训练样本数: {len(train_samples)}")
    print(f"  验证样本数: {len(val_samples)}")
    print(f"  测试样本数: {len(test_samples)}")

    # 归一化
    for samples in [train_samples, val_samples, test_samples]:
        for s in samples:
            s['input'] = global_normalizer.normalize_input(s['input'].reshape(1,-1)).flatten()
            s['residual'] = global_normalizer.normalize_residuals(s['residual'])

    train_arr = arrays_from_samples(train_samples)
    val_arr   = arrays_from_samples(val_samples)
    test_arr  = arrays_from_samples(test_samples)

    os.makedirs(base_data_dir, exist_ok=True)
    data_file = os.path.join(base_data_dir, f'preprocessed_future_control_{pred_steps}.npz')
    np.savez_compressed(
        data_file,
        train_input=train_arr['input'],
        train_residual=train_arr['residual'],
        val_input=val_arr['input'],
        val_residual=val_arr['residual'],
        test_input=test_arr['input'],
        test_residual=test_arr['residual'],
        pred_steps=pred_steps
    )
    norm_path = os.path.join(base_data_dir, f'future_control_normalizer_{pred_steps}.pkl')
    with open(norm_path, 'wb') as f:
        pickle.dump(global_normalizer, f)
    print(f"  数据保存至: {data_file}")
    print(f"  归一化器保存至: {norm_path}")
    return data_file

if __name__ == "__main__":
    # ====== 请根据您的实际路径修改以下文件列表 ======
    train_file_patterns = [
        "/home/s/LSTM_project/data1/002/lake1/1.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/2.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/20.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/9.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/11.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/18.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/22.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/23.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/24.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/quan1.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/quan2.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/b1.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/b3.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/b2.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/b4.1.csv",
    ]

    val_file_patterns = [
        "/home/s/LSTM_project/data1/002/lake1/52.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/43.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/41.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/49.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/53.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/30.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/quan5.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/quan12.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/34.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/36.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/33.1.csv",
    ]

    test_file_patterns = [
        "/home/s/LSTM_project/data1/002/lake1/6.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/48.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/45.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/55.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/29.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/quan8.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/38.1.csv",
        "/home/s/LSTM_project/data1/002/lake1/35.1.csv",
    ]

    base_data_dir = '/home/s/LSTM_project/dealing1/hybrid1/Hybrid 1/data1'

    print("计算训练集残差统计量...")
    train_df_global = load_multiple_datasets(train_file_patterns)
    train_df_global['N'] = (train_df_global['T_right'] - train_df_global['T_left']) * 0.19
    means, stds = analyze_residual_statistics([train_df_global])

    pred_steps_list = [60, 120, 180, 240]
    for ps in pred_steps_list:
        normalizer = FutureControlNormalizer(
            pred_steps=ps,
            train_residual_mean=means,
            train_residual_std=stds
        )
        preprocess_one_combination(
            ps,
            train_file_patterns,
            val_file_patterns,
            test_file_patterns,
            base_data_dir,
            normalizer
        )
    print("\n所有预处理完成！")