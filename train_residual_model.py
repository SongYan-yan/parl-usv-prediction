# train_residual_model.py
# 训练“当前观测 (T_left,T_right,N,u,v,r) + 未来控制”模型（控制用 GRU 编码）
# 仿照 train_baseline_multi.py 风格，使用 OneCycleLR
# 解决显存不足：batch_size=8

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import warnings
import csv

# 设置路径
base_dir = '/home/s/LSTM_project/dealing1/hybrid1/Hybrid 1/'
models_dir = os.path.join(base_dir, 'models_future_control_gru')
results_dir = os.path.join(base_dir, 'results_future_control_gru')
data_dir = os.path.join(base_dir, 'data1')
os.makedirs(models_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

warnings.filterwarnings("ignore")

SEEDS = [ 456, 567, 678, 789, 999]

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------- 模型 ----------
class FutureControlPredictorWithGRU(nn.Module):
    def __init__(self, pred_steps, state_dim=6, ctrl_dim=3,
                 hidden_size=128, gru_layers=1, dropout=0.3):
        super().__init__()
        self.pred_steps = pred_steps

        # 状态编码器：输入为6维当前观测 [T_left, T_right, N, u, v, r]
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.ctrl_gru = nn.GRU(
            ctrl_dim, hidden_size, gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0
        )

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
        batch_size = state.size(0)
        state_feat = self.state_encoder(state)
        _, ctrl_hidden = self.ctrl_gru(ctrl_seq)
        ctrl_feat = ctrl_hidden[-1]
        combined = torch.cat([state_feat, ctrl_feat], dim=1)
        out = self.decoder(combined)
        return out.view(batch_size, self.pred_steps, 3)


# ---------- 损失和早停 ----------
class WeightedMultiStepLoss(nn.Module):
    def __init__(self, prediction_steps=60, base_loss='smooth_l1', beta=0.05):
        super().__init__()
        self.prediction_steps = prediction_steps
        if base_loss == 'smooth_l1':
            self.base_loss = nn.SmoothL1Loss(beta=beta, reduction='none')
        else:
            self.base_loss = nn.MSELoss(reduction='none')
        decay = 0.97
        w = np.array([decay**t for t in range(prediction_steps)])
        w = w / w.sum()
        self.time_weights = torch.tensor(w, dtype=torch.float32)
        stage_w = torch.ones(prediction_steps)
        third = max(1, prediction_steps // 3)
        two_thirds = prediction_steps * 2 // 3
        stage_w[:third] = 1.2
        stage_w[two_thirds:] = 0.8
        self.stage_weights = stage_w

    def forward(self, predictions, targets):
        total_loss = 0.0
        w = self.time_weights.to(predictions.device)
        s = self.stage_weights.to(predictions.device)
        for t in range(self.prediction_steps):
            loss_per_sample = self.base_loss(predictions[:, t, :], targets[:, t, :])
            loss_per_step = loss_per_sample.mean(dim=1).mean()
            total_loss += w[t] * s[t] * loss_per_step
        return total_loss / (w.sum() * s.mean())

class SimpleEarlyStopping:
    def __init__(self, patience=20, min_epochs=30, verbose=True, delta=0.001, model_save_path='best_model.pth'):
        self.patience = patience
        self.min_epochs = min_epochs
        self.verbose = verbose
        self.delta = delta
        self.save_path = model_save_path
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss, model, epoch):
        if epoch < self.min_epochs:
            if val_loss < self.best_loss - self.delta:
                self.best_loss = val_loss
                self.save_checkpoint(val_loss, model)
            return
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f'  保存模型，验证损失: {val_loss:.6f}')
        torch.save(model.state_dict(), self.save_path)


def load_data_for_combination(pred_steps):
    data_file = os.path.join(data_dir, f'preprocessed_future_control_{pred_steps}.npz')
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"数据文件不存在: {data_file}")
    data = np.load(data_file, allow_pickle=True)
    train_in = torch.tensor(data['train_input'], dtype=torch.float32)
    train_res = torch.tensor(data['train_residual'], dtype=torch.float32)
    val_in = torch.tensor(data['val_input'], dtype=torch.float32)
    val_res = torch.tensor(data['val_residual'], dtype=torch.float32)
    test_in = torch.tensor(data['test_input'], dtype=torch.float32)
    test_res = torch.tensor(data['test_residual'], dtype=torch.float32)
    return (train_in, train_res, val_in, val_res, test_in, test_res)


def train_one_combination(pred_steps, seed, csv_writer):
    print(f"\n{'='*60}")
    print(f"训练组合 (未来控制GRU): pred_steps={pred_steps}, seed={seed}")
    print(f"{'='*60}")
    set_seed(seed)

    try:
        (train_in, train_res, val_in, val_res, test_in, test_res) = load_data_for_combination(pred_steps)
    except FileNotFoundError as e:
        print(f"  数据缺失，跳过: {e}")
        return

    # 拆分输入：前6维是当前观测 (T_left, T_right, N, u, v, r)，后面是控制序列
    train_state = train_in[:, :6]              # (n, 6)
    train_ctrl = train_in[:, 6:].reshape(-1, pred_steps, 3)
    val_state = val_in[:, :6]
    val_ctrl = val_in[:, 6:].reshape(-1, pred_steps, 3)
    test_state = test_in[:, :6]
    test_ctrl = test_in[:, 6:].reshape(-1, pred_steps, 3)

    print(f"  训练集: 状态 {train_state.shape}, 控制 {train_ctrl.shape}, 残差 {train_res.shape}")
    print(f"  验证集: 状态 {val_state.shape}, 控制 {val_ctrl.shape}, 残差 {val_res.shape}")
    print(f"  测试集: 状态 {test_state.shape}, 控制 {test_ctrl.shape}, 残差 {test_res.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  使用设备: {device}")

    # 模型实例化：state_dim=6
    model = FutureControlPredictorWithGRU(
        pred_steps=pred_steps,
        state_dim=6,
        ctrl_dim=3,
        hidden_size=128,
        gru_layers=1,
        dropout=0.3
    ).to(device)

    criterion = WeightedMultiStepLoss(prediction_steps=pred_steps)
    optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.001, betas=(0.9, 0.999))

    best_model_path = os.path.join(models_dir, f'best_future_gru_{pred_steps}_seed{seed}.pth')
    early_stopping = SimpleEarlyStopping(patience=20, min_epochs=30, verbose=True, delta=0.001,
                                         model_save_path=best_model_path)

    batch_size = 8
    train_dataset = TensorDataset(train_state, train_ctrl, train_res)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)

    val_dataset = TensorDataset(val_state, val_ctrl, val_res)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    steps_per_epoch = len(train_loader)
    epochs = 200
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.001, epochs=epochs, steps_per_epoch=steps_per_epoch,
        pct_start=0.3, div_factor=25, final_div_factor=100
    )

    train_losses, val_losses = [], []
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for state, ctrl, res in train_loader:
            state, ctrl, res = state.to(device), ctrl.to(device), res.to(device)
            pred = model(state, ctrl)
            loss = criterion(pred, res)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * state.size(0)

        epoch_train_loss = running_loss / len(train_dataset)
        train_losses.append(epoch_train_loss)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for state, ctrl, res in val_loader:
                state, ctrl, res = state.to(device), ctrl.to(device), res.to(device)
                pred = model(state, ctrl)
                loss = criterion(pred, res)
                val_loss_sum += loss.item() * state.size(0)
        val_loss = val_loss_sum / len(val_dataset)
        val_losses.append(val_loss)

        early_stopping(val_loss, model, epoch+1)
        if early_stopping.early_stop:
            print(f"  早停于 epoch {epoch+1}")
            break

        if (epoch+1) % 10 == 0:
            print(f"  Epoch {epoch+1}: train loss={epoch_train_loss:.6f}, val loss={val_loss:.6f}")

    training_time = time.time() - start_time
    print(f"  训练完成，耗时 {training_time:.1f}s，最佳验证损失 {early_stopping.best_loss:.6f}")

    # 保存完整模型
    full_model_path = os.path.join(models_dir, f'full_future_gru_{pred_steps}_seed{seed}.pth')
    torch.save(model.state_dict(), full_model_path)

    # 绘制训练曲线
    plt.figure()
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Future-Control with GRU (pred={pred_steps}, seed={seed})')
    plt.legend()
    plt.grid(True)
    curve_path = os.path.join(results_dir, f'curve_future_gru_{pred_steps}_seed{seed}.png')
    plt.savefig(curve_path)
    plt.close()
    print(f"  训练曲线已保存至: {curve_path}")

    # 测试
    model.eval()
    test_dataset = TensorDataset(test_state, test_ctrl, test_res)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loss_sum = 0.0
    with torch.no_grad():
        for state, ctrl, res in test_loader:
            state, ctrl, res = state.to(device), ctrl.to(device), res.to(device)
            pred = model(state, ctrl)
            loss = criterion(pred, res)
            test_loss_sum += loss.item() * state.size(0)
    test_loss = test_loss_sum / len(test_dataset)
    print(f"  测试损失: {test_loss:.6f}")

    csv_writer.writerow([pred_steps, seed, test_loss, early_stopping.best_loss])


if __name__ == "__main__":
    pred_steps_list = [240]   # 可按需添加 60,120,180
    csv_file_path = os.path.join(results_dir, 'training_results_future_gru.csv')
    with open(csv_file_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['pred_steps', 'seed', 'test_loss', 'best_loss'])
        for ps in pred_steps_list:
            for seed in SEEDS:
                train_one_combination(ps, seed, writer)
                csvfile.flush()
    print(f"\n所有组合训练完成！结果已保存至 {csv_file_path}")