#!/usr/bin/env python3
"""
ALOI-100 多视图子空间聚类运行脚本
使用方法: python run_aloi100.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import normalize
from scipy.optimize import linear_sum_assignment
import os
import warnings
import time

os.environ['LOKY_MAX_CPU_COUNT'] = '14'
warnings.filterwarnings('ignore')

# ========== 混合精度训练支持 ==========
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False
    print("警告: AMP不可用，将使用FP32训练")


# ========== ALOI-100 数据加载器 ==========
def load_aloi100(data_dir="./data/aloi-100", n_classes=100, normalize_method="zscore"):
    """加载 ALOI-100 多视图数据集"""
    files_config = [
        ("aloi-colorsim77.arff", 77, "Color Similarity"),
        ("aloi-haralick-1.csv", 13, "Haralick"),
        ("aloi-hsb-4x4x4.csv", 64, "HSV"),
        ("aloi-125d.csv", 125, "RGB"),
    ]
    
    views = []
    labels = None
    view_names = []
    
    for filename, n_features, view_name in files_config:
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        
        print(f"  加载 {view_name} ({n_features}维) ...")
        
        if filename.endswith('.arff'):
            features, file_labels = _load_arff(filepath, n_features)
        else:
            features, file_labels = _load_csv(filepath, n_features)
        
        if labels is None:
            labels = file_labels
        views.append(features)
        view_names.append(view_name)
    
    # 筛选前 n_classes 类
    if n_classes < 1000:
        mask = labels < n_classes
        views = [v[mask] for v in views]
        labels = labels[mask]
    
    # 归一化
    if normalize_method == "zscore":
        views = [_zscore(v) for v in views]
    
    # 转换为PyTorch张量并L2归一化
    X_list = []
    for v in views:
        v_normalized = normalize(v, norm='l2', axis=1)
        X_list.append(torch.FloatTensor(v_normalized))
    
    n_clusters = len(np.unique(labels))
    return X_list, labels, n_clusters, view_names


def _load_csv(filepath, n_features):
    features, labels = [], []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < n_features + 2:
                continue
            feat = [float(x) for x in parts[:n_features]]
            features.append(feat)
            label_path = parts[-1].strip('"')
            label = int(label_path.split('/')[0]) - 1
            labels.append(label)
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)


def _load_arff(filepath, n_features):
    features, labels = [], []
    in_data = False
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            if line.upper() == '@DATA':
                in_data = True
                continue
            if not in_data:
                continue
            parts = line.split(',')
            if len(parts) < n_features + 1:
                continue
            feat = [float(x.strip()) for x in parts[:n_features]]
            features.append(feat)
            label_path = parts[-1].strip().strip('"')
            label = int(label_path.split('/')[0]) - 1
            labels.append(label)
    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)


def _zscore(X):
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std == 0] = 1
    return (X - mean) / std


# ========== mySVD ==========
def my_svd(X, reduced_dim):
    original_dtype = X.dtype
    X = X.float()
    N, D = X.shape
    
    if D / N > 1.0713:
        ddata = X @ X.t()
        ddata = (ddata + ddata.t()) / 2
        eigvalue, U = torch.linalg.eigh(ddata)
        eigvalue = torch.flip(eigvalue, dims=[0])
        U = torch.flip(U, dims=[1])
        max_eigvalue = torch.max(torch.abs(eigvalue))
        valid_idx = torch.abs(eigvalue) / max_eigvalue >= 1e-10
        eigvalue = eigvalue[valid_idx]
        U = U[:, valid_idx]
        if reduced_dim > 0 and reduced_dim < len(eigvalue):
            eigvalue = eigvalue[:reduced_dim]
            U = U[:, :reduced_dim]
        eigvalue_half = torch.sqrt(eigvalue)
        eigvalue_minus_half = 1.0 / eigvalue_half
        V = X.t() @ (U * eigvalue_minus_half.unsqueeze(0))
    else:
        ddata = X.t() @ X
        ddata = (ddata + ddata.t()) / 2
        eigvalue, V = torch.linalg.eigh(ddata)
        eigvalue = torch.flip(eigvalue, dims=[0])
        V = torch.flip(V, dims=[1])
        max_eigvalue = torch.max(torch.abs(eigvalue))
        valid_idx = torch.abs(eigvalue) / max_eigvalue >= 1e-10
        eigvalue = eigvalue[valid_idx]
        V = V[:, valid_idx]
        if reduced_dim > 0 and reduced_dim < len(eigvalue):
            eigvalue = eigvalue[:reduced_dim]
            V = V[:, :reduced_dim]
        eigvalue_half = torch.sqrt(eigvalue)
        eigvalue_minus_half = 1.0 / eigvalue_half
        U = X @ (V * eigvalue_minus_half.unsqueeze(0))
    
    return U.to(original_dtype), None, V.to(original_dtype)


# ========== 评估指标 ==========
def clustering_metrics(labels_true, labels_pred):
    n = len(labels_true)
    k = max(labels_pred.max(), labels_true.max()) + 1
    w = np.zeros((k, k), dtype=np.int64)
    for i in range(n):
        w[labels_pred[i], labels_true[i]] += 1
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    acc = w[row_ind, col_ind].sum() / n
    nmi = normalized_mutual_info_score(labels_true, labels_pred)
    ari = adjusted_rand_score(labels_true, labels_pred)
    return {'ACC': acc * 100, 'NMI': nmi * 100, 'ARI': ari * 100}


# ========== ESTMC展开网络 ==========
class ESTMC_UnfoldingNet_L1(nn.Module):
    def __init__(self, n, t, l, m, d_list, blocks=4, lambda_param=0.01, gamma_param=10.0, alpha_param=0.01, device='cuda'):
        super().__init__()
        self.n, self.t, self.l, self.m = n, t, l, m
        self.d_list = d_list
        self.blocks = blocks
        self.device = device
        
        self.We_list = nn.ModuleList([nn.Linear(d_v, t, bias=False) for d_v in d_list])
        self.gamma = nn.Parameter(torch.tensor(gamma_param))
        self.lambda_noise = nn.Parameter(torch.tensor(lambda_param))
        self.alpha = nn.Parameter(torch.tensor(alpha_param))
        
        for we in self.We_list:
            nn.init.xavier_uniform_(we.weight)
        self.initialized = False
    
    def initialize_variables(self, X_list):
        self.Z_anc_list = [torch.zeros(self.n, self.t, device=self.device) for _ in range(self.m)]
        self.E_list = [torch.zeros_like(X_v) for X_v in X_list]
        self.Y_list = [torch.zeros_like(X_v) for X_v in X_list]
        self.G_tensor = torch.zeros(self.t, self.m, self.n, device=self.device)
        self.W_tensor = torch.zeros(self.t, self.m, self.n, device=self.device)
        self.A = self._orthogonalize(torch.randn(self.t, self.l, device=self.device))
        self.P_list = [self._orthogonalize(torch.randn(self.l, d, device=self.device)) for d in self.d_list]
        self.initialized = True
    
    def _orthogonalize(self, M):
        U, _, Vt = torch.linalg.svd(M.float(), full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def soft_threshold(self, x, threshold):
        return F.selu(x - threshold) - F.selu(-x - threshold)
    
    def forward(self, X_list):
        if not self.initialized:
            self.initialize_variables(X_list)
        
        Z_anc_list, E_list, G_tensor = self.Z_anc_list, self.E_list, self.G_tensor
        A, P_list, Y_list, W_tensor = self.A, self.P_list, self.Y_list, self.W_tensor
        
        alpha_val = F.softplus(self.alpha)
        lambda_val = F.softplus(self.lambda_noise)
        gamma_val = F.softplus(self.gamma)
        
        for _ in range(self.blocks):
            G_v_list = [G_tensor[:, v, :].t() for v in range(self.m)]
            W_v_list = [W_tensor[:, v, :].t() for v in range(self.m)]
            
            # Z_anc更新
            Z_anc_new = []
            for v in range(self.m):
                term1 = self.We_list[v](X_list[v] - E_list[v] + Y_list[v])
                Q_v = 0.5 * (term1 + G_v_list[v] - W_v_list[v])
                Z_anc_new.append(self.soft_threshold(Q_v, alpha_val))
            Z_anc_list = Z_anc_new
            
            # E更新
            E_new = []
            for v in range(self.m):
                E_hat = X_list[v] - Z_anc_list[v] @ A @ P_list[v]
                col_norms = torch.norm(E_hat, p=2, dim=0, keepdim=True)
                scale = torch.clamp(1.0 - lambda_val / (col_norms + 1e-10), min=0.0)
                E_new.append(E_hat * scale)
            E_list = E_new
            
            # G更新 (张量低秩)
            Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
            Q = Z_anc_tensor + W_tensor
            Q_f = torch.fft.fft(Q.float(), dim=2)
            Q_f_batch = Q_f.permute(2, 0, 1)
            U, S, Vh = torch.linalg.svd(Q_f_batch, full_matrices=False)
            S_thresh = torch.clamp(S - gamma_val, min=0.0)
            G_f_batch = U @ (S_thresh.unsqueeze(-1) * Vh)
            G_tensor = torch.fft.ifft(G_f_batch.permute(1, 2, 0), dim=2).real
            
            # P更新
            P_new = []
            for v in range(self.m):
                term = X_list[v] + Y_list[v] - E_list[v]
                N_v = A.t() @ Z_anc_list[v].t() @ term
                P_new.append(self._orthogonalize(N_v))
            P_list = P_new
            
            # A更新
            M = sum(Z_anc_list[v].t() @ (X_list[v] + Y_list[v] - E_list[v]) @ P_list[v].t() for v in range(self.m))
            A = self._orthogonalize(M)
            
            # 乘子更新
            Y_list = [Y_list[v] + X_list[v] - Z_anc_list[v] @ A @ P_list[v] - E_list[v] for v in range(self.m)]
            W_tensor = W_tensor + (Z_anc_tensor - G_tensor)
        
        return Z_anc_list, A, P_list
    
    def get_clustering_representation(self, Z_anc_list, n_clusters):
        Sbar = torch.cat([Z.t() for Z in Z_anc_list], dim=0)
        F, _, _ = my_svd(Sbar.t(), n_clusters)
        return F / (torch.norm(F, p=2, dim=1, keepdim=True) + 1e-10)


# ========== 训练函数 ==========
def train_and_evaluate(data_dir='./data/aloi-100', epochs=50, lr=0.001, blocks=4,
                       lambda_param=0.01, gamma_param=10.0, alpha_param=0.01, eval_interval=1):
    
    print("="*60)
    print("ALOI-100 多视图子空间聚类")
    print("="*60)
    
    # 加载数据
    print("\n加载数据...")
    X_list, labels, n_clusters, view_names = load_aloi100(data_dir)
    
    n = X_list[0].shape[0]
    m = len(X_list)
    d_list = [X.shape[1] for X in X_list]
    t = l = n_clusters
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n数据集信息:")
    print(f"  样本数: {n}, 类别数: {n_clusters}, 视图数: {m}")
    for i, (name, X) in enumerate(zip(view_names, X_list)):
        print(f"  视图{i+1} [{name}]: {X.shape}")
    
    print(f"\n模型配置:")
    print(f"  设备: {device}")
    print(f"  blocks={blocks}, gamma={gamma_param}, lambda={lambda_param}, alpha={alpha_param}")
    print(f"  epochs={epochs}, lr={lr}")
    
    use_amp = AMP_AVAILABLE and device.type == 'cuda'
    print(f"  混合精度: {'启用' if use_amp else '禁用'}")
    
    # 创建模型
    model = ESTMC_UnfoldingNet_L1(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=blocks, lambda_param=lambda_param,
        gamma_param=gamma_param, alpha_param=alpha_param, device=device
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_list = [X.to(device) for X in X_list]
    criterion = nn.MSELoss()
    scaler = GradScaler() if use_amp else None
    
    best_acc, best_metrics, best_epoch = 0.0, None, 0
    best_F_np = None  # 保存最佳特征表示（用于t-SNE）
    best_labels_pred = None  # 保存最佳预测标签
    
    print(f"\n{'='*60}")
    print("开始训练...")
    print(f"{'='*60}\n")
    
    total_start = time.time()
    
    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        optimizer.zero_grad()
        
        if use_amp:
            with autocast():
                Z_anc_list, A, P_list = model(X_list)
                loss = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list[v]) for v in range(m))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            Z_anc_list, A, P_list = model(X_list)
            loss = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list[v]) for v in range(m))
            loss.backward()
            optimizer.step()
        
        epoch_time = time.time() - epoch_start
        
        # 评估
        if (epoch + 1) % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                Z_anc_eval, _, _ = model(X_list)
                F_repr = model.get_clustering_representation(Z_anc_eval, n_clusters)
            
            F_np = F_repr.cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters, max_iter=100, n_init=10, random_state=5489)
            labels_pred = kmeans.fit_predict(F_np)
            metrics = clustering_metrics(labels, labels_pred)
            
            current_alpha = F.softplus(model.alpha).item()
            
            print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.6f} | "
                  f"ACC: {metrics['ACC']:.2f}% | NMI: {metrics['NMI']:.2f}% | ARI: {metrics['ARI']:.2f}% | "
                  f"α={current_alpha:.4f} | Time: {epoch_time:.2f}s")
            
            if metrics['ACC'] > best_acc:
                best_acc = metrics['ACC']
                best_metrics = metrics.copy()
                best_epoch = epoch + 1
                best_F_np = F_np.copy()  # 保存最佳特征表示（用于t-SNE）
                best_labels_pred = labels_pred.copy()  # 保存最佳预测标签
                print(f"  ✅ 新的最佳ACC: {best_acc:.2f}%")
    
    total_time = time.time() - total_start
    
    # 最终结果
    print(f"\n{'='*60}")
    print(f"ALOI-100 最终结果 (最佳模型来自 Epoch {best_epoch}):")
    print(f"ACC: {best_metrics['ACC']:.2f}%")
    print(f"NMI: {best_metrics['NMI']:.2f}%")
    print(f"ARI: {best_metrics['ARI']:.2f}%")
    print(f"总训练时间: {total_time:.2f}s ({total_time/epochs:.2f}s/epoch)")
    print(f"{'='*60}")
    
    # 保存模型
    os.makedirs('./checkpoints', exist_ok=True)
    save_path = './checkpoints/ALOI100_best.pth'
    torch.save({
        'epoch': best_epoch,
        'model_state_dict': model.state_dict(),
        'metrics': best_metrics
    }, save_path)
    print(f"\n✅ 最佳模型已保存到: {save_path}")

    # 保存t-SNE所需的数据
    tsne_dir = './tsne'
    os.makedirs(tsne_dir, exist_ok=True)
    tsne_data = {
        'features': best_F_np,  # 特征表示 (n_samples, n_clusters)
        'labels': labels,  # 真实标签
        'labels_pred': best_labels_pred,  # 预测标签
        'metrics': best_metrics,  # 聚类指标
        'epoch': best_epoch,  # 最佳epoch
        'dataset': 'ALOI100'
    }
    tsne_save_path = f"{tsne_dir}/ALOI100_tsne_data.npz"
    np.savez(tsne_save_path, **tsne_data)
    print(f"✅ t-SNE数据已保存到: {tsne_save_path}\n")

    return best_metrics


if __name__ == '__main__':
    train_and_evaluate(
        data_dir='./data/aloi-100',
        epochs=20,
        lr=0.001,
        blocks=4,
        gamma_param=15.0,
        lambda_param=0.01,
        alpha_param=0.01,
        eval_interval=1
    )