"""
ESTMC 消融实验脚本
测试禁用各模块对聚类性能的影响

消融实验:
1. Full Model (baseline)
2. w/o Sparsity (去掉软阈值)
3. w/o Noise Module (禁用噪声模块)
4. w/o Tensor Module (禁用张量低秩模块)
5. w/o Anchor Module (禁用锚点更新模块)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.io as sio
from scipy.sparse import issparse
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import normalize
from scipy.optimize import linear_sum_assignment
import os
import warnings
import time
import traceback
from datetime import datetime

os.environ['LOKY_MAX_CPU_COUNT'] = '14'
warnings.filterwarnings('ignore')

# ========== 混合精度训练支持 ==========
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False
    print("警告: AMP不可用，将使用FP32训练")


# ==================== 消融实验配置 ====================
class AblationConfig:
    """消融实验配置"""
    
    # 数据集设置
    DATASET = 'NUS'
    DATA_PATH = './data'
    
    # 训练参数
    EPOCHS = 60
    LR = 0.001
    EVAL_INTERVAL = 1
    USE_AMP = True
    
    # 消融实验的 blocks 设置
    BLOCKS_LIST = [8, 9]
    
    # 固定超参数 (使用之前搜索的较优值)
    GAMMA = 30.0
    ALPHA = 0.1
    LAMBDA = 0.1
    
    # 结果保存
    SAVE_DIR = './ablation_results'


# ==================== 工具函数 ====================

def my_svd(X, reduced_dim):
    """SVD降维"""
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
        S = torch.diag(eigvalue_half)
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
        S = torch.diag(eigvalue_half)
        eigvalue_minus_half = 1.0 / eigvalue_half
        U = X @ (V * eigvalue_minus_half.unsqueeze(0))
    
    return U.to(original_dtype), S.to(original_dtype), V.to(original_dtype)


def load_multiview_data(data_path, dataset_name):
    """通用多视图数据加载器"""
    mat_file = f"{data_path}/{dataset_name}.mat"
    print(f"Loading {dataset_name} from {mat_file}...")
    
    data = sio.loadmat(mat_file)
    all_keys = [k for k in data.keys() if not k.startswith('__')]
    
    data_key = None
    if 'X' in all_keys:
        data_key = 'X'
    elif 'data' in all_keys:
        data_key = 'data'
    else:
        for key in all_keys:
            if 'fea' in key.lower() or 'data' in key.lower():
                data_key = key
                break
    
    label_key = None
    if 'Y' in all_keys:
        label_key = 'Y'
    elif 'truelabel' in all_keys:
        label_key = 'truelabel'
    elif 'truth' in all_keys:
        label_key = 'truth'
    else:
        for key in all_keys:
            if 'label' in key.lower() or 'truth' in key.lower():
                label_key = key
                break
    
    if data_key is None or label_key is None:
        raise ValueError(f"无法识别数据/标签键! 可用键: {all_keys}")
    
    label_data = data[label_key]
    
    if label_data.dtype == 'object':
        if label_data.shape == (1, 1):
            labels = label_data[0, 0].flatten()
        elif label_data.shape[0] == 1:
            labels = label_data[0, 0].flatten()
        elif label_data.shape[1] == 1:
            labels = label_data[0, 0].flatten()
        else:
            labels = label_data.flatten()
    else:
        if label_data.ndim == 2:
            labels = label_data.flatten() if label_data.shape[1] == 1 else label_data[0, :]
        else:
            labels = label_data.flatten()
    
    if labels.min() == 1:
        labels = labels - 1
    
    labels = labels.astype(int)
    n_samples = len(labels)
    n_clusters = len(np.unique(labels))
    
    data_cell = data[data_key]
    
    if data_cell.shape[0] == 1:
        n_views = data_cell.shape[1]
        view_indices = [(0, i) for i in range(n_views)]
    elif data_cell.shape[1] == 1:
        n_views = data_cell.shape[0]
        view_indices = [(i, 0) for i in range(n_views)]
    else:
        raise ValueError(f"不支持的Cell Array形状: {data_cell.shape}")
    
    X_list = []
    
    for v, (i, j) in enumerate(view_indices):
        X_v = data_cell[i, j]
        
        if issparse(X_v):
            X_v = X_v.toarray()
        
        X_v = np.array(X_v, dtype=np.float64)
        
        if X_v.shape[1] == n_samples and X_v.shape[0] != n_samples:
            X_v = X_v.T
        elif X_v.shape[0] != n_samples and X_v.shape[1] == n_samples:
            X_v = X_v.T
        
        X_v_normalized = normalize(X_v, norm='l2', axis=1)
        X_list.append(torch.FloatTensor(X_v_normalized))
    
    print(f"  数据集: {n_samples}样本, {n_views}视图, {n_clusters}类\n")
    
    return X_list, labels, n_clusters


def clustering_metrics(labels_true, labels_pred):
    """计算ACC, NMI, ARI"""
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
    """
    支持消融实验的 ESTMC 模型
    
    ablation_mode:
        - 'full': 完整模型
        - 'no_sparsity': 去掉软阈值
        - 'no_noise': 禁用噪声模块
        - 'no_tensor': 禁用张量模块
        - 'no_anchor': 禁用锚点更新模块
    """
    
    def __init__(self, n, t, l, m, d_list, blocks=2, lambda_param=0.1, 
                 gamma_param=1.0, alpha_param=0.01, device='cuda',
                 ablation_mode='full'):
        super(ESTMC_Ablation, self).__init__()
        
        self.n = n
        self.t = t
        self.l = l
        self.m = m
        self.d_list = d_list
        self.blocks = blocks
        self.device = device
        self.ablation_mode = ablation_mode
        
        self.We_list = nn.ModuleList([
            nn.Linear(d_v, t, bias=False) for d_v in d_list
        ])
        
        self.gamma = nn.Parameter(torch.tensor(gamma_param), requires_grad=True)
        self.lambda_noise = nn.Parameter(torch.tensor(lambda_param), requires_grad=True)
        self.alpha = nn.Parameter(torch.tensor(alpha_param), requires_grad=True)
        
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
        M_float = M.float()
        U, _, Vt = torch.linalg.svd(M_float, full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def soft_threshold(self, x, threshold):
        """软阈值函数"""
        if self.ablation_mode == 'no_sparsity':
            # 消融: 不做软阈值，直接返回
            return x
        return F.selu(x - threshold) - F.selu(-x - threshold)
    
    def represent_module_anc(self, X_list, G_v_list, E_list, Y_list, W_v_list):
        """模块1: 表示模块"""
        Z_anc_new = []
        alpha_val = F.softplus(self.alpha)
        
        for v in range(self.m):
            input_combined = X_list[v] - E_list[v] + Y_list[v]
            term1 = self.We_list[v](input_combined)
            Q_v = 0.5 * (term1 + G_v_list[v] - W_v_list[v])
            Z_v_anc = self.soft_threshold(Q_v, alpha_val)
            Z_anc_new.append(Z_v_anc)
        return Z_anc_new
    
    def noise_module(self, X_list, Z_anc_list, A, P_list):
        """模块2: 噪声模块"""
        if self.ablation_mode == 'no_noise':
            # 消融: 返回全零噪声
            return [torch.zeros_like(X_v) for X_v in X_list]
        
        E_new = []
        lambda_val = F.softplus(self.lambda_noise)
        
        for v in range(self.m):
            E_hat = X_list[v] - Z_anc_list[v] @ A @ P_list[v]
            col_norms = torch.norm(E_hat, p=2, dim=0, keepdim=True)
            scale = torch.clamp(1.0 - lambda_val / (col_norms + 1e-10), min=0.0)
            E_v = E_hat * scale
            E_new.append(E_v)
        return E_new
    
    def tensor_module(self, Z_anc_list, W_tensor):
        """模块3: 张量低秩模块"""
        Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
        
        if self.ablation_mode == 'no_tensor':
            # 消融: 返回全零张量 (不施加低秩约束)
            return torch.zeros_like(Z_anc_tensor)
        
        gamma = F.softplus(self.gamma)
        Q = Z_anc_tensor + W_tensor
        G_new = self._tensor_soft_threshold_batched(Q, gamma)
        return G_new
    
    def _tensor_soft_threshold_batched(self, Q, tau):
        original_dtype = Q.dtype
        Q = Q.float()
        
        Q_f = torch.fft.fft(Q, dim=2)
        t, m, n = Q.shape
        
        Q_f_batch = Q_f.permute(2, 0, 1)
        U, S, Vh = torch.linalg.svd(Q_f_batch, full_matrices=False)
        S_thresh = torch.clamp(S - tau, min=0.0)
        G_f_batch = U @ (S_thresh.unsqueeze(-1) * Vh)
        G_f = G_f_batch.permute(1, 2, 0)
        G = torch.fft.ifft(G_f, dim=2).real
        return G.to(original_dtype)
    
    def anchor_module_P(self, Z_anc_list, X_list, Y_list, E_list, A):
        """模块4a: 锚点P更新"""
        if self.ablation_mode == 'no_anchor':
            # 消融: 不更新，返回初始值
            return self.P_list_init
        
        P_new = []
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            N_v = A.t() @ Z_anc_list[v].t() @ term
            P_v = self._svd_proj(N_v)
            P_new.append(P_v)
        return P_new
    
    def anchor_module_A(self, Z_anc_list, X_list, Y_list, E_list, P_list):
        """模块4b: 锚点A更新"""
        if self.ablation_mode == 'no_anchor':
            # 消融: 不更新，返回初始值
            return self.A_init
        
        M = torch.zeros(self.t, self.l, device=self.device)
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            M = M + Z_anc_list[v].t() @ term @ P_list[v].t()
        A_new = self._svd_proj(M)
        return A_new
    
    def _svd_proj(self, M):
        M_float = M.float()
        U, _, Vt = torch.linalg.svd(M_float, full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def update_multipliers(self, X_list, Z_anc_list, Z_anc_tensor, E_list, G_tensor, A, P_list, Y_list, W_tensor):
        Y_new = []
        for v in range(self.m):
            residual = X_list[v] - Z_anc_list[v] @ A @ P_list[v] - E_list[v]
            Y_new.append(Y_list[v] + residual)
        W_new = W_tensor + (Z_anc_tensor - G_tensor)
        return Y_new, W_new
    
    def forward(self, X_list):
        if not self.initialized:
            self.initialize_variables(X_list)
        
        Z_anc_list = self.Z_anc_list
        E_list = self.E_list
        G_tensor = self.G_tensor
        A = self.A
        P_list = self.P_list
        Y_list = self.Y_list
        W_tensor = self.W_tensor
        
        for layer in range(self.blocks):
            G_v_list = [G_tensor[:, v, :].t() for v in range(self.m)]
            W_v_list = [W_tensor[:, v, :].t() for v in range(self.m)]
            
            # 模块1: 表示模块 (含软阈值)
            Z_anc_list = self.represent_module_anc(X_list, G_v_list, E_list, Y_list, W_v_list)
            
            # 模块2: 噪声模块
            E_list = self.noise_module(X_list, Z_anc_list, A, P_list)
            
            Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
            
            # 模块3: 张量低秩模块
            G_tensor = self.tensor_module(Z_anc_list, W_tensor)
            
            # 模块4: 锚点模块
            P_list = self.anchor_module_P(Z_anc_list, X_list, Y_list, E_list, A)
            A = self.anchor_module_A(Z_anc_list, X_list, Y_list, E_list, P_list)
            
            # 更新拉格朗日乘子
            Y_list, W_tensor = self.update_multipliers(
                X_list, Z_anc_list, Z_anc_tensor, E_list, G_tensor, A, P_list, Y_list, W_tensor
            )
        
        return Z_anc_list, A, P_list
    
    def get_clustering_representation(self, Z_anc_list, n_clusters):
        Sbar = torch.cat([Z.t() for Z in Z_anc_list], dim=0)
        Sbar_T = Sbar.t()
        F, S, V = my_svd(Sbar_T, n_clusters)
        F_normalized = F / (torch.norm(F, p=2, dim=1, keepdim=True) + 1e-10)
        return F_normalized


# ==================== 训练函数 ====================

def train_ablation(X_list, labels, n_clusters, blocks, ablation_mode, device, log_func):
    """
    训练单个消融配置
    
    Returns:
        best_metrics, training_time, success
    """
    n = X_list[0].shape[0]
    m = len(X_list)
    d_list = [X.shape[1] for X in X_list]
    t = n_clusters
    l = n_clusters
    
    log_func(f"      创建模型: blocks={blocks}, mode={ablation_mode}")
    log_func(f"      参数: gamma={AblationConfig.GAMMA}, alpha={AblationConfig.ALPHA}, lambda={AblationConfig.LAMBDA}")
    
    # 创建模型
    model = ESTMC_Ablation(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=blocks,
        lambda_param=AblationConfig.LAMBDA,
        gamma_param=AblationConfig.GAMMA,
        alpha_param=AblationConfig.ALPHA,
        device=device,
        ablation_mode=ablation_mode
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=AblationConfig.LR)
    criterion = nn.MSELoss()
    
    scaler = GradScaler() if AblationConfig.USE_AMP and AMP_AVAILABLE else None
    
    best_acc = 0.0
    best_metrics = None
    
    start_time = time.time()
    
    log_func(f"      开始训练 ({AblationConfig.EPOCHS} epochs)...")
    log_func(f"      {'Epoch':<8} {'Loss':<12} {'ACC':<10} {'NMI':<10} {'ARI':<10} {'Status'}")
    log_func(f"      {'-'*60}")
    
    nan_count = 0
    last_valid_metrics = None
    
    for epoch in range(AblationConfig.EPOCHS):
        model.train()
        optimizer.zero_grad()
        
        try:
            if scaler:
                with autocast():
                    Z_anc_list, A, P_list = model(X_list)
                    loss_rec = 0
                    for v in range(m):
                        X_v_recon = Z_anc_list[v] @ A @ P_list[v]
                        loss_rec += criterion(X_v_recon, X_list[v])
                    loss = loss_rec
                
                # 检查 NaN
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count >= 5:
                        log_func(f"      [!] 连续5次NaN/Inf，提前终止")
                        break
                    continue
                
                nan_count = 0  # 重置计数
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                Z_anc_list, A, P_list = model(X_list)
                loss_rec = 0
                for v in range(m):
                    X_v_recon = Z_anc_list[v] @ A @ P_list[v]
                    loss_rec += criterion(X_v_recon, X_list[v])
                loss = loss_rec
                
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count >= 5:
                        log_func(f"      [!] 连续5次NaN/Inf，提前终止")
                        break
                    continue
                
                nan_count = 0
                loss.backward()
                optimizer.step()
            
            # 评估
            if (epoch + 1) % AblationConfig.EVAL_INTERVAL == 0:
                model.eval()
                with torch.no_grad():
                    Z_anc_eval, _, _ = model(X_list)
                    F_repr = model.get_clustering_representation(Z_anc_eval, n_clusters)
                
                # 检查 NaN
                if torch.isnan(F_repr).any():
                    log_func(f"      {epoch+1:<8} {'NaN':<12} {'-':<10} {'-':<10} {'-':<10} [!] 表示含NaN")
                    continue
                
                F_np = F_repr.detach().cpu().numpy()
                kmeans = KMeans(n_clusters=n_clusters, max_iter=100, n_init=10, random_state=5489)
                labels_pred = kmeans.fit_predict(F_np)
                metrics = clustering_metrics(labels, labels_pred)
                
                last_valid_metrics = metrics
                
                is_best = metrics['ACC'] > best_acc
                status = "★ Best" if is_best else ""
                
                log_func(f"      {epoch+1:<8} {loss.item():<12.6f} {metrics['ACC']:<10.2f} {metrics['NMI']:<10.2f} {metrics['ARI']:<10.2f} {status}")
                
                if is_best:
                    best_acc = metrics['ACC']
                    best_metrics = metrics.copy()
                    best_metrics['epoch'] = epoch + 1
                    best_metrics['loss'] = float(loss.item())
        
        except RuntimeError as e:
            log_func(f"      {epoch+1:<8} [RuntimeError] {str(e)[:50]}...")
            nan_count += 1
            if nan_count >= 5:
                log_func(f"      [!] 连续5次错误，提前终止")
                break
            continue
    
    training_time = time.time() - start_time
    
    # 如果没有最佳结果但有有效结果，使用最后的有效结果
    if best_metrics is None and last_valid_metrics is not None:
        best_metrics = last_valid_metrics
        best_metrics['epoch'] = AblationConfig.EPOCHS
        best_metrics['loss'] = float('nan')
        log_func(f"      [!] 无最佳结果，使用最后有效结果")
    
    success = best_metrics is not None
    
    return best_metrics, training_time, success


# ==================== 主函数 ====================

def run_ablation_study():
    """运行消融实验"""
    
    # 创建保存目录
    os.makedirs(AblationConfig.SAVE_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 日志文件
    log_file = f"{AblationConfig.SAVE_DIR}/ablation_log_{timestamp}.txt"
    
    def log(msg):
        print(msg)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    
    # ===== 头部信息 =====
    log("=" * 80)
    log("ESTMC 消融实验")
    log(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)
    
    # 设备信息
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log(f"\n[系统信息]")
    log(f"  设备: {device}")
    if device.type == 'cuda':
        log(f"  GPU: {torch.cuda.get_device_name(0)}")
        log(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 加载数据
    log(f"\n[加载数据]")
    X_list, labels, n_clusters = load_multiview_data(AblationConfig.DATA_PATH, AblationConfig.DATASET)
    X_list_device = [X.to(device) for X in X_list]
    
    log(f"  样本数: {X_list[0].shape[0]}")
    log(f"  视图数: {len(X_list)}")
    log(f"  类别数: {n_clusters}")
    
    # 消融模式定义
    ablation_modes = [
        ('full', '完整模型 (Baseline)'),
        ('no_sparsity', 'w/o Sparsity (去掉软阈值)'),
        ('no_noise', 'w/o Noise Module (禁用噪声模块)'),
        ('no_tensor', 'w/o Tensor Module (禁用张量低秩模块)'),
        ('no_anchor', 'w/o Anchor Module (禁用锚点更新模块)')
    ]
    
    log(f"\n[消融实验配置]")
    log(f"  Blocks: {AblationConfig.BLOCKS_LIST}")
    log(f"  Epochs: {AblationConfig.EPOCHS}")
    log(f"  固定参数: gamma={AblationConfig.GAMMA}, alpha={AblationConfig.ALPHA}, lambda={AblationConfig.LAMBDA}")
    log(f"\n  消融模式:")
    for mode, desc in ablation_modes:
        log(f"    - {mode}: {desc}")
    
    # 结果存储
    all_results = []
    
    # ===== 开始实验 =====
    log("\n" + "=" * 80)
    log("开始消融实验")
    log("=" * 80)
    
    total_start = time.time()
    
    for blocks in AblationConfig.BLOCKS_LIST:
        log(f"\n{'#' * 80}")
        log(f"# Blocks = {blocks}")
        log(f"{'#' * 80}")
        
        for mode, desc in ablation_modes:
            log(f"\n  {'─' * 70}")
            log(f"  [{mode}] {desc}")
            log(f"  {'─' * 70}")
            
            try:
                metrics, train_time, success = train_ablation(
                    X_list_device, labels, n_clusters, blocks, mode, device, log
                )
                
                if success:
                    result = {
                        'blocks': blocks,
                        'mode': mode,
                        'description': desc,
                        'ACC': metrics['ACC'],
                        'NMI': metrics['NMI'],
                        'ARI': metrics['ARI'],
                        'best_epoch': metrics.get('epoch', -1),
                        'training_time': train_time,
                        'status': 'success'
                    }
                    log(f"\n      [结果] ACC={metrics['ACC']:.2f}%, NMI={metrics['NMI']:.2f}%, ARI={metrics['ARI']:.2f}%")
                    log(f"      [耗时] {train_time:.1f}s, 最佳epoch={metrics.get('epoch', -1)}")
                else:
                    result = {
                        'blocks': blocks,
                        'mode': mode,
                        'description': desc,
                        'ACC': None,
                        'NMI': None,
                        'ARI': None,
                        'best_epoch': None,
                        'training_time': train_time,
                        'status': 'failed'
                    }
                    log(f"\n      [失败] 无有效结果")
                
                all_results.append(result)
                
            except Exception as e:
                log(f"\n      [异常] {str(e)}")
                log(f"      {traceback.format_exc()}")
                
                all_results.append({
                    'blocks': blocks,
                    'mode': mode,
                    'description': desc,
                    'ACC': None,
                    'NMI': None,
                    'ARI': None,
                    'best_epoch': None,
                    'training_time': 0,
                    'status': f'exception: {str(e)[:50]}'
                })
    
    total_time = time.time() - total_start
    
    # ===== 汇总结果 =====
    log("\n" + "=" * 80)
    log("消融实验结果汇总")
    log("=" * 80)
    
    # 按 blocks 分组输出
    for blocks in AblationConfig.BLOCKS_LIST:
        log(f"\n[Blocks = {blocks}]")
        log(f"{'Mode':<20} {'ACC':<10} {'NMI':<10} {'ARI':<10} {'Epoch':<8} {'Time':<10} {'Status'}")
        log("-" * 80)
        
        block_results = [r for r in all_results if r['blocks'] == blocks]
        
        # 获取 baseline 结果
        baseline = next((r for r in block_results if r['mode'] == 'full'), None)
        baseline_acc = baseline['ACC'] if baseline and baseline['ACC'] else 0
        
        for r in block_results:
            if r['ACC'] is not None:
                # 计算相对于 baseline 的变化
                delta = r['ACC'] - baseline_acc if baseline_acc > 0 else 0
                delta_str = f"({delta:+.2f})" if r['mode'] != 'full' else ""
                
                log(f"{r['mode']:<20} {r['ACC']:<10.2f} {r['NMI']:<10.2f} {r['ARI']:<10.2f} "
                    f"{r['best_epoch']:<8} {r['training_time']:<10.1f} {r['status']} {delta_str}")
            else:
                log(f"{r['mode']:<20} {'N/A':<10} {'N/A':<10} {'N/A':<10} "
                    f"{'N/A':<8} {r['training_time']:<10.1f} {r['status']}")
    
    # ===== LaTeX 表格格式 =====
    log("\n" + "=" * 80)
    log("LaTeX 表格格式")
    log("=" * 80)
    
    log("\n% 消融实验结果表格")
    log("\\begin{table}[h]")
    log("\\centering")
    log("\\caption{Ablation Study Results}")
    log("\\begin{tabular}{l|ccc|ccc}")
    log("\\hline")
    log("\\multirow{2}{*}{Method} & \\multicolumn{3}{c|}{Blocks=8} & \\multicolumn{3}{c}{Blocks=9} \\\\")
    log(" & ACC & NMI & ARI & ACC & NMI & ARI \\\\")
    log("\\hline")
    
    for mode, desc in ablation_modes:
        row = f"{desc:<40}"
        for blocks in AblationConfig.BLOCKS_LIST:
            r = next((x for x in all_results if x['blocks'] == blocks and x['mode'] == mode), None)
            if r and r['ACC'] is not None:
                row += f" & {r['ACC']:.2f} & {r['NMI']:.2f} & {r['ARI']:.2f}"
            else:
                row += " & - & - & -"
        row += " \\\\"
        log(row)
    
    log("\\hline")
    log("\\end{tabular}")
    log("\\end{table}")
    
    # ===== 保存结果 =====
    import json
    result_file = f"{AblationConfig.SAVE_DIR}/ablation_results_{timestamp}.json"
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump({
            'config': {
                'dataset': AblationConfig.DATASET,
                'blocks': AblationConfig.BLOCKS_LIST,
                'epochs': AblationConfig.EPOCHS,
                'gamma': AblationConfig.GAMMA,
                'alpha': AblationConfig.ALPHA,
                'lambda': AblationConfig.LAMBDA
            },
            'results': all_results,
            'total_time': total_time
        }, f, indent=2, ensure_ascii=False)
    
    log(f"\n[文件已保存]")
    log(f"  日志: {log_file}")
    log(f"  结果: {result_file}")
    log(f"\n总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    log(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)
    
    return all_results


# ==================== 入口 ====================
if __name__ == '__main__':
    results = run_ablation_study()