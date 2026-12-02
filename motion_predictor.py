# motion_predictor_future_control.py
# 预测器：输入当前观测 (T_left,T_right,N,u,v,r) 和未来控制序列（用 GRU 编码），输出残差并融合物理模型

import numpy as np
import torch
import torch.nn as nn
import pickle
import os

# ---------- 归一化器（与预处理保持一致） ----------
class FutureControlNormalizer:
    def __init__(self, pred_steps, train_residual_mean=None, train_residual_std=None):
        self.pred_steps = pred_steps
        # 输入归一化参数（控制量 + 速度）
        self.T_min, self.T_max = 2.0, 12.0
        self.T_range = self.T_max - self.T_min
        self.N_max = (self.T_max - self.T_min) * 0.19
        self.u_max, self.v_max, self.r_max = 1.3, 0.45, 0.45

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
        features: (n, 6+3*pred_steps)  展平向量
        前6维为 (T_left,T_right,N,u,v,r)，后面为控制序列展平
        """
        norm = features.copy()
        # 当前观测归一化
        norm[:, 0] = (features[:, 0] - self.T_min) / self.T_range   # T_left
        norm[:, 1] = (features[:, 1] - self.T_min) / self.T_range   # T_right
        norm[:, 2] = features[:, 2] / self.N_max                    # N
        norm[:, 3] = features[:, 3] / self.u_max                    # u
        norm[:, 4] = features[:, 4] / self.v_max                    # v
        norm[:, 5] = features[:, 5] / self.r_max                    # r
        # 控制量归一化
        for t in range(self.pred_steps):
            idx = 6 + t*3
            norm[:, idx]   = (features[:, idx] - self.T_min) / self.T_range
            norm[:, idx+1] = (features[:, idx+1] - self.T_min) / self.T_range
            norm[:, idx+2] = features[:, idx+2] / self.N_max
        return np.clip(norm, -1, 1)

    def denormalize_residuals(self, normalized):
        denorm = normalized.copy()
        denorm[:, 0] = normalized[:, 0] * self.res_u_std + self.res_u_mean
        denorm[:, 1] = normalized[:, 1] * self.res_v_std + self.res_v_mean
        denorm[:, 2] = normalized[:, 2] * self.res_r_std + self.res_r_mean
        return denorm

def load_future_control_normalizer_from_config(config_path):
    if not os.path.exists(config_path):
        return None
    with open(config_path, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, FutureControlNormalizer):
        return obj
    else:
        return None

# ---------- GRU 模型结构（状态维度为6） ----------
class FutureControlPredictorWithGRU(nn.Module):
    """
    输入：当前观测 (batch, 6) + 未来控制序列 (batch, pred_steps, 3)
    输出：未来残差 (batch, pred_steps, 3)
    """
    def __init__(self, pred_steps, state_dim=6, ctrl_dim=3,
                 hidden_size=128, gru_layers=1, dropout=0.3):
        super().__init__()
        self.pred_steps = pred_steps

        # 状态编码器（MLP）：输入为 [T_left, T_right, N, u, v, r]
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 控制序列 GRU 编码器
        self.ctrl_gru = nn.GRU(
            ctrl_dim, hidden_size, gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0
        )

        # 解码器：状态特征 + 控制 GRU 最后隐藏状态
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, pred_steps * 3)
        )

        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                if 'gru' in name:
                    nn.init.orthogonal_(param)
                else:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, state, ctrl_seq):
        """
        state: (batch, 6)  当前观测 [T_left, T_right, N, u, v, r]
        ctrl_seq: (batch, pred_steps, 3)
        """
        batch_size = state.size(0)

        # 编码状态
        state_feat = self.state_encoder(state)          # (batch, hidden)

        # 编码控制序列
        _, ctrl_hidden = self.ctrl_gru(ctrl_seq)        # (layers, batch, hidden)
        ctrl_feat = ctrl_hidden[-1]                      # (batch, hidden)

        # 拼接
        combined = torch.cat([state_feat, ctrl_feat], dim=1)  # (batch, 2*hidden)

        # 解码
        out = self.decoder(combined)
        return out.view(batch_size, self.pred_steps, 3)


# ---------- 预测器类 ----------
class FutureControlMotionPredictor:
    def __init__(self, physics_model, residual_model, normalizer, pred_steps=60):
        self.physics = physics_model
        self.residual_model = residual_model
        self.normalizer = normalizer
        self.pred_steps = pred_steps
        self.device = next(self.residual_model.parameters()).device
        self.state_limits = {
            'position': 100.0,
            'u': 1.3,
            'v': 0.45,
            'r': 0.45
        }

    def _stabilize_state(self, state):
        state[0] = np.clip(state[0], -self.state_limits['position'], self.state_limits['position'])
        state[1] = np.clip(state[1], -self.state_limits['position'], self.state_limits['position'])
        state[2] = ((state[2] + np.pi) % (2*np.pi)) - np.pi
        state[3] = np.clip(state[3], -self.state_limits['u'], self.state_limits['u'])
        state[4] = np.clip(state[4], -self.state_limits['v'], self.state_limits['v'])
        state[5] = np.clip(state[5], -self.state_limits['r'], self.state_limits['r'])
        return state

    def _compute_physics_predictions(self, current_state, dt=0.1):
        """物理模型递推（零控制假设，残差会补偿）"""
        states = []
        state = current_state.copy()
        for _ in range(self.pred_steps):
            eta = state[:3]
            nu = state[3:6]
            tau = np.array([0.0, 0.0, 0.0])
            eta_pred, nu_pred = self.physics.update(eta, nu, tau, dt)
            state = np.concatenate([eta_pred, nu_pred])
            states.append(state)
        return np.array(states)

    def _compute_residual_predictions(self, current_obs, future_controls):
        """
        current_obs: (6,)  [T_left, T_right, N, u, v, r]  当前观测
        future_controls: (pred_steps, 3)  [T_left, T_right, N]
        返回: (pred_steps, 3) 残差
        """
        # 将观测和控制转换为模型输入（batch=1）
        state_t = torch.tensor(current_obs, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1,6)
        ctrl_t = torch.tensor(future_controls, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, pred_steps, 3)

        with torch.no_grad():
            res_norm = self.residual_model(state_t, ctrl_t)  # (1, pred_steps, 3)
            res = self.normalizer.denormalize_residuals(res_norm.cpu().numpy().reshape(-1, 3))
            res = res.reshape(self.pred_steps, 3)
        return res

    def predict_multi_step_states(self, current_full_state, current_obs, future_controls, dt=0.1):
        """
        current_full_state: (6,)  [x, y, psi, u, v, r]  完整状态（用于物理模型初始条件）
        current_obs: (6,)  [T_left, T_right, N, u, v, r]  当前观测（用于神经网络）
        future_controls: (pred_steps, 3)  [T_left, T_right, N]
        """
        current_full_state = np.asarray(current_full_state).reshape(-1)
        current_obs = np.asarray(current_obs).reshape(-1)
        future_controls = np.asarray(future_controls).reshape(self.pred_steps, 3)

        try:
            # 物理预测
            physics_states = self._compute_physics_predictions(current_full_state, dt)
            # 残差预测（传入当前观测）
            residuals = self._compute_residual_predictions(current_obs, future_controls)

            # 融合
            corrected_states = []
            eta = current_full_state[:3].copy()
            nu = current_full_state[3:6].copy()
            for t in range(self.pred_steps):
                physics_nu = physics_states[t, 3:6]
                corrected_nu = physics_nu + residuals[t]
                psi = eta[2]
                R = np.array([
                    [np.cos(psi), -np.sin(psi), 0],
                    [np.sin(psi),  np.cos(psi), 0],
                    [0, 0, 1]
                ])
                eta_dot = R @ corrected_nu
                eta += eta_dot * dt
                corrected_state = np.concatenate([eta, corrected_nu])
                corrected_states.append(self._stabilize_state(corrected_state))
                nu = corrected_nu

            return np.array(corrected_states)

        except Exception as e:
            print(f"预测失败，降级到纯物理模型: {e}")
            return physics_states


# ---------- 工厂函数 ----------
def create_future_control_predictor(physics_model, model_path, config_path=None, pred_steps=60):
    """
    加载训练好的 GRU 模型和归一化器，创建预测器。
    """
    residual_model = FutureControlPredictorWithGRU(
        pred_steps=pred_steps,
        state_dim=6,
        ctrl_dim=3,
        hidden_size=128,
        gru_layers=1,
        dropout=0.3
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    residual_model.load_state_dict(torch.load(model_path, map_location=device))
    residual_model.eval().to(device)

    if config_path is None:
        config_path = os.path.join(os.path.dirname(model_path), '..', 'data1',
                                   f'future_control_normalizer_{pred_steps}.pkl')
    normalizer = load_future_control_normalizer_from_config(config_path)
    if normalizer is None:
        raise FileNotFoundError(f"归一化器文件未找到: {config_path}")

    return FutureControlMotionPredictor(
        physics_model=physics_model,
        residual_model=residual_model,
        normalizer=normalizer,
        pred_steps=pred_steps
    )