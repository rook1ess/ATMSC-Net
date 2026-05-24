"""
ALOI-100数据集 - 消融实验脚本
Block层数: 5
5种消融模式测试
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
import traceback
from datetime import datetime
import gc

os.environ['LOKY_MAX_CPU_COUNT'] = '14'
warnings.filterwarnings('ignore')

try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False
    print("警告: AMP不可用，将使用FP32训练")


# ==================== 消融实验配置 ====================
class AblationConfig:
    # 数据集设置
    DATASET = 'ALOI-100'
    DATA_DIR = './data/aloi-100'
    N_CLASSES = 100
    
    # 训练参数
    EPOCHS = 100
    LR = 0.001
    USE_AMP = True
    
    # 消融实验的 blocks 设置
    BLOCKS_LIST = [5]
    
    # 固定超参数 (按原文件)
    GAMMA = 16.0
    ALPHA = 0.01
    LAMBDA = 0.01
    
    # 结果保存
    SAVE_DIR = './ablation_results/aloi100'

# 消融模式
ABLATION_MODES = [
    ('full', '完整模型 (Baseline)'),
    ('no_sparsity', 'w/o Sparsity (去掉软阈值)'),
    ('no_noise', 'w/o Noise Module (禁用噪声模块)'),
    ('no_tensor', 'w/o Tensor Module (禁用张量低秩模块)'),
    ('no_anchor', 'w/o Anchor Module (禁用锚点更新模块)')
]


def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ==================== ALOI-100 数据加载器 ====================
def load_aloi100(data_dir="./data/aloi-100", n_classes=100, normalize_method="zscore"):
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
    
    if n_classes < 1000:
        mask = labels < n_classes
        views = [v[mask] for v in views]
        labels = labels[mask]
    
    if normalize_method == "zscore":
        views = [_zscore(v) for v in views]
    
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


# ==================== mySVD ====================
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


# ==================== 评估指标 ====================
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


# ==================== 支持消融的模型 ====================
class ESTMC_Ablation(nn.Module):
    def __init__(self, n, t, l, m, d_list, blocks=4, lambda_param=0.01, 
                 gamma_param=10.0, alpha_param=0.01, device='cuda',
                 ablation_mode='full'):
        super().__init__()
        self.n, self.t, self.l, self.m = n, t, l, m
        self.d_list = d_list
        self.blocks = blocks
        self.device = device
        self.ablation_mode = ablation_mode
        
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
        
        # 保存初始锚点矩阵 (用于 no_anchor 消融)
        self.A_init = self.A.clone().detach()
        self.P_list_init = [P.clone().detach() for P in self.P_list]
        
        self.initialized = True
    
    def _orthogonalize(self, M):
        U, _, Vt = torch.linalg.svd(M.float(), full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def soft_threshold(self, x, threshold):
        if self.ablation_mode == 'no_sparsity':
            return x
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
            
            # 模块1: Z_anc更新 (含软阈值)
            Z_anc_new = []
            for v in range(self.m):
                term1 = self.We_list[v](X_list[v] - E_list[v] + Y_list[v])
                Q_v = 0.5 * (term1 + G_v_list[v] - W_v_list[v])
                Z_anc_new.append(self.soft_threshold(Q_v, alpha_val))
            Z_anc_list = Z_anc_new
            
            # 模块2: E更新 (噪声模块)
            if self.ablation_mode == 'no_noise':
                E_list = [torch.zeros_like(X_v) for X_v in X_list]
            else:
                E_new = []
                for v in range(self.m):
                    E_hat = X_list[v] - Z_anc_list[v] @ A @ P_list[v]
                    col_norms = torch.norm(E_hat, p=2, dim=0, keepdim=True)
                    scale = torch.clamp(1.0 - lambda_val / (col_norms + 1e-10), min=0.0)
                    E_new.append(E_hat * scale)
                E_list = E_new
            
            # 模块3: G更新 (张量低秩)
            Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
            
            if self.ablation_mode == 'no_tensor':
                G_tensor = torch.zeros_like(Z_anc_tensor)
            else:
                Q = Z_anc_tensor + W_tensor
                Q_f = torch.fft.fft(Q.float(), dim=2)
                Q_f_batch = Q_f.permute(2, 0, 1)
                U, S, Vh = torch.linalg.svd(Q_f_batch, full_matrices=False)
                S_thresh = torch.clamp(S - gamma_val, min=0.0)
                G_f_batch = U @ (S_thresh.unsqueeze(-1) * Vh)
                G_tensor = torch.fft.ifft(G_f_batch.permute(1, 2, 0), dim=2).real
            
            # 模块4: P和A更新 (锚点模块)
            if self.ablation_mode == 'no_anchor':
                P_list = self.P_list_init
                A = self.A_init
            else:
                P_new = []
                for v in range(self.m):
                    term = X_list[v] + Y_list[v] - E_list[v]
                    N_v = A.t() @ Z_anc_list[v].t() @ term
                    P_new.append(self._orthogonalize(N_v))
                P_list = P_new
                
                M = sum(Z_anc_list[v].t() @ (X_list[v] + Y_list[v] - E_list[v]) @ P_list[v].t() for v in range(self.m))
                A = self._orthogonalize(M)
            
            # 乘子更新
            Y_list = [Y_list[v] + X_list[v] - Z_anc_list[v] @ A @ P_list[v] - E_list[v] for v in range(self.m)]
            W_tensor = W_tensor + (Z_anc_tensor - G_tensor)
        
        return Z_anc_list, A, P_list
    
    def get_clustering_representation(self, Z_anc_list, n_clusters):
        Sbar = torch.cat([Z.t() for Z in Z_anc_list], dim=0)
        F_mat, _, _ = my_svd(Sbar.t(), n_clusters)
        return F_mat / (torch.norm(F_mat, p=2, dim=1, keepdim=True) + 1e-10)


# ==================== 训练函数 ====================
def run_experiment(X_list, labels, n_clusters, blocks, ablation_mode, device, log_func):
    clear_gpu_memory()
    
    n, m = X_list[0].shape[0], len(X_list)
    d_list = [X.shape[1] for X in X_list]
    t = l = n_clusters
    use_amp = AMP_AVAILABLE and device.type == 'cuda'
    
    model = ESTMC_Ablation(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=blocks, lambda_param=AblationConfig.LAMBDA,
        gamma_param=AblationConfig.GAMMA, alpha_param=AblationConfig.ALPHA,
        device=device, ablation_mode=ablation_mode
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=AblationConfig.LR)
    criterion = nn.MSELoss()
    scaler = GradScaler() if use_amp else None
    
    best_acc, best_metrics, best_epoch = 0, None, 0
    nan_count = 0
    last_valid_metrics = None
    
    header = f"\n{'─'*70}\nBlocks={blocks}, Mode={ablation_mode}\n{'─'*70}"
    log_func(header)
    
    for epoch in range(AblationConfig.EPOCHS):
        model.train()
        optimizer.zero_grad()
        
        try:
            if use_amp:
                with autocast():
                    Z_anc_list, A, P_list = model(X_list)
                    loss = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list[v]) for v in range(m))
                
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count >= 5:
                        log_func(f"[!] 连续5次NaN/Inf，提前终止")
                        break
                    continue
                
                nan_count = 0
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                Z_anc_list, A, P_list = model(X_list)
                loss = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list[v]) for v in range(m))
                
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count >= 5:
                        log_func(f"[!] 连续5次NaN/Inf，提前终止")
                        break
                    continue
                
                nan_count = 0
                loss.backward()
                optimizer.step()
            
            # 评估
            model.eval()
            with torch.no_grad():
                Z_anc_eval, _, _ = model(X_list)
                F_repr = model.get_clustering_representation(Z_anc_eval, n_clusters)
            
            if torch.isnan(F_repr).any():
                log_func(f"Epoch {epoch+1:3d}/{AblationConfig.EPOCHS} | [!] 表示含NaN，跳过")
                continue
            
            F_np = F_repr.cpu().numpy()
            labels_pred = KMeans(n_clusters=n_clusters, max_iter=100, n_init=10, random_state=5489).fit_predict(F_np)
            metrics = clustering_metrics(labels, labels_pred)
            last_valid_metrics = metrics
            
            is_best = metrics['ACC'] > best_acc
            best_marker = " ★" if is_best else ""
            
            log_func(f"Epoch {epoch+1:3d}/{AblationConfig.EPOCHS} | Loss: {loss.item():.6f} | "
                    f"ACC: {metrics['ACC']:6.2f}% | NMI: {metrics['NMI']:6.2f}% | ARI: {metrics['ARI']:6.2f}%{best_marker}")
            
            if is_best:
                best_acc, best_metrics, best_epoch = metrics['ACC'], metrics.copy(), epoch + 1
        
        except RuntimeError as e:
            nan_count += 1
            log_func(f"Epoch {epoch+1:3d}/{AblationConfig.EPOCHS} | [RuntimeError] {str(e)[:50]}...")
            if nan_count >= 5:
                log_func(f"[!] 连续5次错误，提前终止")
                break
            continue
    
    if best_metrics is None and last_valid_metrics is not None:
        best_metrics = last_valid_metrics
        best_epoch = AblationConfig.EPOCHS
        log_func(f"[!] 无最佳结果，使用最后有效结果")
    
    if best_metrics:
        log_func(f">>> 最佳: Epoch {best_epoch}, ACC={best_metrics['ACC']:.2f}%, "
                f"NMI={best_metrics['NMI']:.2f}%, ARI={best_metrics['ARI']:.2f}%")
    else:
        log_func(f">>> 失败: 无有效结果")
    
    # 清理
    del model, optimizer, scaler, criterion
    clear_gpu_memory()
    
    return best_metrics, best_epoch


# ==================== 主函数 ====================
def main():
    os.makedirs(AblationConfig.SAVE_DIR, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'{AblationConfig.SAVE_DIR}/ablation_aloi100_{timestamp}.log'
    
    results = {b: {} for b in AblationConfig.BLOCKS_LIST}
    
    with open(log_filename, 'w', encoding='utf-8') as log_file:
        def log(msg):
            print(msg)
            log_file.write(msg + '\n')
            log_file.flush()
        
        header = f"""{'='*70}
ALOI-100 消融实验
Blocks: {AblationConfig.BLOCKS_LIST}
Epochs: {AblationConfig.EPOCHS}
参数: gamma={AblationConfig.GAMMA}, alpha={AblationConfig.ALPHA}, lambda={AblationConfig.LAMBDA}
消融模式: {[m[0] for m in ABLATION_MODES]}
开始时间: {timestamp}
{'='*70}
"""
        log(header)
        
        # 设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f"设备: {device}")
        if device.type == 'cuda':
            log(f"GPU: {torch.cuda.get_device_name(0)}")
        
        # 加载数据
        log(f"\n[加载数据]")
        X_list, labels, n_clusters, view_names = load_aloi100(
            AblationConfig.DATA_DIR, AblationConfig.N_CLASSES
        )
        X_list_device = [X.to(device) for X in X_list]
        
        log(f"样本数: {X_list[0].shape[0]}, 视图数: {len(X_list)}, 类别数: {n_clusters}")
        for i, (name, X) in enumerate(zip(view_names, X_list)):
            log(f"  视图{i+1} [{name}]: {X.shape[1]}维")
        
        # 开始实验
        log(f"\n{'='*70}\n开始消融实验\n{'='*70}")
        
        for blocks in AblationConfig.BLOCKS_LIST:
            log(f"\n{'#'*70}\n# Blocks = {blocks}\n{'#'*70}")
            
            for mode, desc in ABLATION_MODES:
                log(f"\n[{mode}] {desc}")
                
                try:
                    best_metrics, best_epoch = run_experiment(
                        X_list_device, labels, n_clusters, blocks, mode, device, log
                    )
                    
                    if best_metrics:
                        results[blocks][mode] = {
                            'ACC': best_metrics['ACC'],
                            'NMI': best_metrics['NMI'],
                            'ARI': best_metrics['ARI'],
                            'epoch': best_epoch,
                            'status': 'success'
                        }
                    else:
                        results[blocks][mode] = {'ACC': None, 'NMI': None, 'ARI': None, 'epoch': None, 'status': 'failed'}
                
                except Exception as e:
                    log(f"[异常] {e}")
                    log(traceback.format_exc())
                    results[blocks][mode] = {'ACC': None, 'NMI': None, 'ARI': None, 'epoch': None, 'status': f'exception'}
                    clear_gpu_memory()
        
        # ==================== 汇总 ====================
        summary = f"\n\n{'='*70}\n汇总结果\n{'='*70}\n"
        summary += f"\n【ALOI-100】 Blocks={AblationConfig.BLOCKS_LIST[0]}\n"
        summary += f"{'Mode':<20} {'ACC':>10} {'NMI':>10} {'ARI':>10} {'Epoch':>8} {'Delta':>10}\n"
        summary += f"{'-'*70}\n"
        
        baseline_acc = results[AblationConfig.BLOCKS_LIST[0]].get('full', {}).get('ACC', 0) or 0
        
        for mode, desc in ABLATION_MODES:
            r = results[AblationConfig.BLOCKS_LIST[0]].get(mode, {})
            if r.get('ACC') is not None:
                delta = r['ACC'] - baseline_acc if mode != 'full' else 0
                delta_str = f"({delta:+.2f})" if mode != 'full' else ""
                summary += f"{mode:<20} {r['ACC']:>10.2f} {r['NMI']:>10.2f} {r['ARI']:>10.2f} {r['epoch']:>8} {delta_str:>10}\n"
            else:
                summary += f"{mode:<20} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'N/A':>8} {'':>10}\n"
        
        summary += f"{'-'*70}\n"
        log(summary)
        
        # LaTeX
        latex = f"\n{'='*70}\nLaTeX 表格\n{'='*70}\n"
        latex += """
\\begin{table}[h]
\\centering
\\caption{Ablation Study on ALOI-100 (Blocks=5)}
\\begin{tabular}{l|ccc}
\\hline
Method & ACC & NMI & ARI \\\\
\\hline
"""
        for mode, desc in ABLATION_MODES:
            r = results[AblationConfig.BLOCKS_LIST[0]].get(mode, {})
            short_desc = desc.split('(')[0].strip()
            if r.get('ACC') is not None:
                latex += f"{short_desc} & {r['ACC']:.2f} & {r['NMI']:.2f} & {r['ARI']:.2f} \\\\\n"
            else:
                latex += f"{short_desc} & - & - & - \\\\\n"
        latex += "\\hline\n\\end{tabular}\n\\end{table}\n"
        log(latex)
        
        # Markdown
        md = f"\n{'='*70}\nMarkdown 表格\n{'='*70}\n"
        md += "\n### ALOI-100 (Blocks=5)\n\n"
        md += "| Method | ACC | NMI | ARI | Delta |\n"
        md += "|--------|-----|-----|-----|-------|\n"
        for mode, desc in ABLATION_MODES:
            r = results[AblationConfig.BLOCKS_LIST[0]].get(mode, {})
            if r.get('ACC') is not None:
                delta = r['ACC'] - baseline_acc if mode != 'full' else 0
                delta_str = f"{delta:+.2f}" if mode != 'full' else "-"
                md += f"| {mode} | {r['ACC']:.2f} | {r['NMI']:.2f} | {r['ARI']:.2f} | {delta_str} |\n"
            else:
                md += f"| {mode} | - | - | - | - |\n"
        log(md)
        
        end_msg = f"\n✅ 完成！日志: {log_filename}\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        log(end_msg)
    
    print(f"\n✅ 完成！日志: {log_filename}")


if __name__ == '__main__':
    main()