"""
NUS数据集 - 网格搜索脚本
主要搜索: gamma, blocks
预留支持: alpha, lambda (暂不搜索)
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
import itertools
from datetime import datetime
import json

os.environ['LOKY_MAX_CPU_COUNT'] = '14'
warnings.filterwarnings('ignore')

# ========== 混合精度训练支持 ==========
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False
    print("警告: AMP不可用，将使用FP32训练")


# ==================== 网格搜索配置 ====================
class GridSearchConfig:
    """网格搜索参数配置"""
    
    # 数据集设置
    DATASET = 'NUS'
    DATA_PATH = './data'
    
    # 训练固定参数
    EPOCHS = 60
    LR = 0.001
    EVAL_INTERVAL = 1
    USE_AMP = True
    
    # 聚焦在已知最优附近
    BLOCKS_RANGE = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # 3 个 blocks
    
    GAMMA_RANGE = [
        # 峰值附近高密度搜索（步长=1.0）
        30.0
    ]

    
    # 预留参数 (暂时固定，设置 SEARCH_XXX = True 启用搜索)
    SEARCH_ALPHA = False
    ALPHA_RANGE = [0.001, 0.005, 0.01, 0.05, 0.1]  # alpha范围
    ALPHA_DEFAULT = 0.1  # 不搜索时的默认值
    
    SEARCH_LAMBDA = False
    LAMBDA_RANGE = [0.01, 0.05, 0.1, 0.5]  # lambda范围
    LAMBDA_DEFAULT = 0.1  # 不搜索时的默认值
    
    # 结果保存
    SAVE_DIR = './grid_search_results_NUS'
    SAVE_CHECKPOINT = True  # 是否保存每个配置的最佳模型


# ==================== 复制必要的函数和类 ====================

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


class ESTMC_UnfoldingNet_L1(nn.Module):
    def __init__(self, n, t, l, m, d_list, blocks=2, lambda_param=0.1, gamma_param=1.0, alpha_param=0.01, device='cuda'):
        super(ESTMC_UnfoldingNet_L1, self).__init__()
        
        self.n = n
        self.t = t
        self.l = l
        self.m = m
        self.d_list = d_list
        self.blocks = blocks
        self.device = device
        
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
        self.initialized = True
    
    def _orthogonalize(self, M):
        M_float = M.float()
        U, _, Vt = torch.linalg.svd(M_float, full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def soft_threshold(self, x, threshold):
        return F.selu(x - threshold) - F.selu(-x - threshold)
    
    def represent_module_anc(self, X_list, G_v_list, E_list, Y_list, W_v_list):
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
        Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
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
        P_new = []
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            N_v = A.t() @ Z_anc_list[v].t() @ term
            P_v = self._svd_proj(N_v)
            P_new.append(P_v)
        return P_new
    
    def anchor_module_A(self, Z_anc_list, X_list, Y_list, E_list, P_list):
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
            
            Z_anc_list = self.represent_module_anc(X_list, G_v_list, E_list, Y_list, W_v_list)
            E_list = self.noise_module(X_list, Z_anc_list, A, P_list)
            Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
            G_tensor = self.tensor_module(Z_anc_list, W_tensor)
            P_list = self.anchor_module_P(Z_anc_list, X_list, Y_list, E_list, A)
            A = self.anchor_module_A(Z_anc_list, X_list, Y_list, E_list, P_list)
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


# ==================== 单次训练函数 ====================
def train_single_config(X_list, labels, n_clusters, config, device, use_amp=True, verbose=True):
    """
    训练单个配置
    
    Args:
        config: dict with keys 'blocks', 'gamma', 'alpha', 'lambda'
        verbose: 是否打印每个epoch的详细信息
    
    Returns:
        best_metrics, best_model_state, training_time, history
    """
    n = X_list[0].shape[0]
    m = len(X_list)
    d_list = [X.shape[1] for X in X_list]
    t = n_clusters
    l = n_clusters
    
    # 创建模型
    model = ESTMC_UnfoldingNet_L1(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=config['blocks'],
        lambda_param=config['lambda'],
        gamma_param=config['gamma'],
        alpha_param=config['alpha'],
        device=device
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=GridSearchConfig.LR)
    criterion = nn.MSELoss()
    
    scaler = GradScaler() if use_amp and AMP_AVAILABLE else None
    
    best_acc = 0.0
    best_metrics = None
    best_model_state = None
    best_F_np = None  # 保存最佳特征表示（用于t-SNE）
    best_labels_pred = None  # 保存最佳预测标签
    
    # 训练历史记录
    history = {
        'epochs': [],
        'loss': [],
        'ACC': [],
        'NMI': [],
        'ARI': [],
        'learned_gamma': [],
        'learned_lambda': [],
        'learned_alpha': []
    }
    
    start_time = time.time()
    
    for epoch in range(GridSearchConfig.EPOCHS):
        epoch_start = time.time()
        model.train()
        optimizer.zero_grad()
        
        if scaler:
            with autocast():
                Z_anc_list, A, P_list = model(X_list)
                loss_rec = 0
                for v in range(m):
                    X_v_recon = Z_anc_list[v] @ A @ P_list[v]
                    loss_rec += criterion(X_v_recon, X_list[v])
                loss = loss_rec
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
            loss.backward()
            optimizer.step()
        
        # 评估
        if (epoch + 1) % GridSearchConfig.EVAL_INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                Z_anc_eval, _, _ = model(X_list)
                F_repr = model.get_clustering_representation(Z_anc_eval, n_clusters)
            
            F_np = F_repr.detach().cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters, max_iter=100, n_init=10, random_state=5489)
            labels_pred = kmeans.fit_predict(F_np)
            metrics = clustering_metrics(labels, labels_pred)
            
            # 获取学习到的参数
            current_gamma = F.softplus(model.gamma).item()
            current_lambda = F.softplus(model.lambda_noise).item()
            current_alpha = F.softplus(model.alpha).item()
            
            epoch_time = time.time() - epoch_start
            
            # 记录历史
            history['epochs'].append(epoch + 1)
            history['loss'].append(float(loss.item()))
            history['ACC'].append(float(metrics['ACC']))
            history['NMI'].append(float(metrics['NMI']))
            history['ARI'].append(float(metrics['ARI']))
            history['learned_gamma'].append(float(current_gamma))
            history['learned_lambda'].append(float(current_lambda))
            history['learned_alpha'].append(float(current_alpha))
            
            # 打印详细信息
            if verbose:
                is_best = metrics['ACC'] > best_acc
                best_marker = " ★" if is_best else ""
                print(f"    Epoch {epoch+1:3d}/{GridSearchConfig.EPOCHS} | "
                      f"Loss: {loss.item():.6f} | "
                      f"ACC: {metrics['ACC']:6.2f}% | "
                      f"NMI: {metrics['NMI']:6.2f}% | "
                      f"ARI: {metrics['ARI']:6.2f}% | "
                      f"γ={current_gamma:.4f} λ={current_lambda:.4f} α={current_alpha:.4f} | "
                      f"{epoch_time:.2f}s{best_marker}")
            
            if metrics['ACC'] > best_acc:
                best_acc = metrics['ACC']
                best_metrics = metrics.copy()
                best_metrics['epoch'] = epoch + 1
                best_metrics['learned_gamma'] = current_gamma
                best_metrics['learned_lambda'] = current_lambda
                best_metrics['learned_alpha'] = current_alpha
                best_metrics['final_loss'] = float(loss.item())
                best_model_state = model.state_dict().copy()
                best_F_np = F_np.copy()  # 保存最佳特征表示（用于t-SNE）
                best_labels_pred = labels_pred.copy()  # 保存最佳预测标签
    
    training_time = time.time() - start_time

    return best_metrics, best_model_state, training_time, history, best_F_np, best_labels_pred, labels


# ==================== 网格搜索主函数 ====================
def grid_search():
    """执行网格搜索"""
    
    # 创建保存目录
    os.makedirs(GridSearchConfig.SAVE_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 日志文件路径
    log_file = f"{GridSearchConfig.SAVE_DIR}/log_{timestamp}.txt"
    json_file = f"{GridSearchConfig.SAVE_DIR}/results_{timestamp}.json"
    
    # 日志写入函数
    def log(msg, print_msg=True):
        if print_msg:
            print(msg)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    
    log("=" * 80)
    log("ESTMC 网格搜索 - NUS数据集")
    log(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log(f"\n[系统信息]")
    log(f"  设备: {device}")
    if device.type == 'cuda':
        log(f"  GPU: {torch.cuda.get_device_name(0)}")
        log(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    log(f"  PyTorch版本: {torch.__version__}")
    log(f"  混合精度(AMP): {'可用' if AMP_AVAILABLE else '不可用'}")
    
    # 配置信息
    log(f"\n[训练配置]")
    log(f"  数据集: {GridSearchConfig.DATASET}")
    log(f"  Epochs: {GridSearchConfig.EPOCHS}")
    log(f"  学习率: {GridSearchConfig.LR}")
    log(f"  评估间隔: {GridSearchConfig.EVAL_INTERVAL}")
    log(f"  使用AMP: {GridSearchConfig.USE_AMP}")
    
    # 加载数据（只加载一次）
    log(f"\n[加载数据]")
    X_list, labels, n_clusters = load_multiview_data(
        GridSearchConfig.DATA_PATH, 
        GridSearchConfig.DATASET
    )
    X_list_device = [X.to(device) for X in X_list]
    
    log(f"  样本数: {X_list[0].shape[0]}")
    log(f"  视图数: {len(X_list)}")
    log(f"  类别数: {n_clusters}")
    log(f"  各视图维度: {[X.shape[1] for X in X_list]}")
    
    # 生成参数组合
    blocks_range = GridSearchConfig.BLOCKS_RANGE
    gamma_range = GridSearchConfig.GAMMA_RANGE
    alpha_range = GridSearchConfig.ALPHA_RANGE if GridSearchConfig.SEARCH_ALPHA else [GridSearchConfig.ALPHA_DEFAULT]
    lambda_range = GridSearchConfig.LAMBDA_RANGE if GridSearchConfig.SEARCH_LAMBDA else [GridSearchConfig.LAMBDA_DEFAULT]
    
    param_combinations = list(itertools.product(blocks_range, gamma_range, alpha_range, lambda_range))
    total_configs = len(param_combinations)
    
    log(f"\n[搜索空间]")
    log(f"  blocks: {blocks_range}")
    log(f"  gamma:  {gamma_range}")
    log(f"  alpha:  {alpha_range} {'(搜索中)' if GridSearchConfig.SEARCH_ALPHA else '(固定)'}")
    log(f"  lambda: {lambda_range} {'(搜索中)' if GridSearchConfig.SEARCH_LAMBDA else '(固定)'}")
    log(f"  总配置数: {total_configs}")
    
    log("\n" + "=" * 80)
    log("开始网格搜索")
    log("=" * 80)
    
    # 结果存储
    all_results = []
    all_histories = {}
    best_overall = {'best_ACC': 0.0}
    
    # 开始搜索
    total_start = time.time()
    
    for idx, (blocks, gamma, alpha, lambda_p) in enumerate(param_combinations):
        config = {
            'blocks': blocks,
            'gamma': gamma,
            'alpha': alpha,
            'lambda': lambda_p
        }
        
        config_name = f"blocks={blocks}_gamma={gamma}_alpha={alpha}_lambda={lambda_p}"
        
        log(f"\n{'─' * 80}")
        log(f"[配置 {idx+1}/{total_configs}] {config_name}")
        log(f"{'─' * 80}")
        
        # 训练
        try:
            metrics, model_state, train_time, history, F_np, labels_pred, true_labels = train_single_config(
                X_list_device, labels, n_clusters, config, device,
                use_amp=GridSearchConfig.USE_AMP,
                verbose=True
            )
        except Exception as e:
            log(f"  ❌ 训练出错: {str(e)}")
            import traceback
            log(f"  {traceback.format_exc()}")
            continue
        
        if metrics is None:
            log(f"  ❌ 训练失败，无有效结果")
            continue
        
        # 记录结果
        result = {
            'config_id': idx + 1,
            'config_name': config_name,
            'blocks': blocks,
            'gamma': gamma,
            'alpha': alpha,
            'lambda': lambda_p,
            'best_ACC': metrics['ACC'],
            'best_NMI': metrics['NMI'],
            'best_ARI': metrics['ARI'],
            'best_epoch': metrics['epoch'],
            'final_loss': metrics.get('final_loss', None),
            'learned_gamma': metrics.get('learned_gamma', None),
            'learned_lambda': metrics.get('learned_lambda', None),
            'learned_alpha': metrics.get('learned_alpha', None),
            'training_time_sec': train_time
        }
        all_results.append(result)
        all_histories[config_name] = history
        
        # 配置总结
        log(f"\n  [配置总结]")
        log(f"    最佳ACC: {metrics['ACC']:.2f}% (Epoch {metrics['epoch']})")
        log(f"    最佳NMI: {metrics['NMI']:.2f}%")
        log(f"    最佳ARI: {metrics['ARI']:.2f}%")
        log(f"    学习到的参数: γ={metrics.get('learned_gamma', 'N/A'):.4f}, "
            f"λ={metrics.get('learned_lambda', 'N/A'):.4f}, "
            f"α={metrics.get('learned_alpha', 'N/A'):.4f}")
        log(f"    训练耗时: {train_time:.1f}s")
        
        # 更新全局最佳
        if result['best_ACC'] > best_overall['best_ACC']:
            best_overall = result.copy()
            best_overall['model_state'] = model_state
            best_overall['F_np'] = F_np  # 保存最佳特征表示（用于t-SNE）
            best_overall['labels_pred'] = labels_pred  # 保存最佳预测标签
            best_overall['true_labels'] = true_labels  # 保存真实标签
            log(f"    ⭐ 新的全局最佳ACC!")
    
    total_time = time.time() - total_start
    
    # ==================== 输出最终结果 ====================
    log("\n" + "=" * 80)
    log("网格搜索完成!")
    log("=" * 80)
    
    log(f"\n[统计信息]")
    log(f"  成功配置数: {len(all_results)}/{total_configs}")
    log(f"  总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    if len(all_results) > 0:
        log(f"  平均每配置: {total_time/len(all_results):.1f}s")
    
    # 检查是否有结果
    if len(all_results) == 0:
        log("\n❌ 没有成功的配置!")
        return None, []
    
    log(f"\n[🏆 最佳配置]")
    log(f"  blocks = {best_overall['blocks']}")
    log(f"  gamma  = {best_overall['gamma']} (初始) -> {best_overall.get('learned_gamma', 'N/A'):.4f} (学习后)")
    log(f"  alpha  = {best_overall['alpha']} (初始) -> {best_overall.get('learned_alpha', 'N/A'):.4f} (学习后)")
    log(f"  lambda = {best_overall['lambda']} (初始) -> {best_overall.get('learned_lambda', 'N/A'):.4f} (学习后)")
    
    log(f"\n[📊 最佳结果]")
    log(f"  ACC: {best_overall['best_ACC']:.2f}%")
    log(f"  NMI: {best_overall['best_NMI']:.2f}%")
    log(f"  ARI: {best_overall['best_ARI']:.2f}%")
    log(f"  最佳Epoch: {best_overall['best_epoch']}")
    
    # ==================== Top 10 结果 ====================
    log(f"\n[Top 10 配置 (按ACC排序)]")
    log("─" * 100)
    log(f"{'Rank':<5} {'blocks':<8} {'gamma':<8} {'alpha':<10} {'lambda':<10} {'ACC':<10} {'NMI':<10} {'ARI':<10} {'Epoch':<8}")
    log("─" * 100)
    
    sorted_results = sorted(all_results, key=lambda x: x['best_ACC'], reverse=True)[:10]
    for rank, r in enumerate(sorted_results, 1):
        log(f"{rank:<5} {r['blocks']:<8} {r['gamma']:<8.1f} {r['alpha']:<10.4f} {r['lambda']:<10.2f} "
            f"{r['best_ACC']:<10.2f} {r['best_NMI']:<10.2f} {r['best_ARI']:<10.2f} {r['best_epoch']:<8}")
    log("─" * 100)
    
    # ==================== 按blocks分组的最佳结果 ====================
    log(f"\n[按blocks分组的最佳结果]")
    log("─" * 80)
    for b in sorted(set(r['blocks'] for r in all_results)):
        block_results = [r for r in all_results if r['blocks'] == b]
        best_for_block = max(block_results, key=lambda x: x['best_ACC'])
        log(f"  blocks={b}: ACC={best_for_block['best_ACC']:.2f}% | "
            f"gamma={best_for_block['gamma']:.1f} | "
            f"NMI={best_for_block['best_NMI']:.2f}% | ARI={best_for_block['best_ARI']:.2f}%")
    
    # ==================== 按gamma分组的最佳结果 ====================
    log(f"\n[按gamma分组的最佳结果]")
    log("─" * 80)
    for g in sorted(set(r['gamma'] for r in all_results)):
        gamma_results = [r for r in all_results if r['gamma'] == g]
        best_for_gamma = max(gamma_results, key=lambda x: x['best_ACC'])
        log(f"  gamma={g:.1f}: ACC={best_for_gamma['best_ACC']:.2f}% | "
            f"blocks={best_for_gamma['blocks']} | "
            f"NMI={best_for_gamma['best_NMI']:.2f}% | ARI={best_for_gamma['best_ARI']:.2f}%")
    
    # ==================== 保存JSON结果 ====================
    json_output = {
        'meta': {
            'dataset': GridSearchConfig.DATASET,
            'timestamp': timestamp,
            'total_configs': total_configs,
            'successful_configs': len(all_results),
            'total_time_sec': total_time,
            'device': str(device),
            'pytorch_version': torch.__version__
        },
        'search_space': {
            'blocks': blocks_range,
            'gamma': gamma_range,
            'alpha': alpha_range,
            'lambda': lambda_range,
            'search_alpha': GridSearchConfig.SEARCH_ALPHA,
            'search_lambda': GridSearchConfig.SEARCH_LAMBDA
        },
        'training_config': {
            'epochs': GridSearchConfig.EPOCHS,
            'learning_rate': GridSearchConfig.LR,
            'eval_interval': GridSearchConfig.EVAL_INTERVAL,
            'use_amp': GridSearchConfig.USE_AMP
        },
        'best_config': {k: v for k, v in best_overall.items() if k != 'model_state'},
        'all_results': all_results,
        'training_histories': all_histories
    }
    
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False)
    
    log(f"\n[文件已保存]")
    log(f"  日志文件: {log_file}")
    log(f"  JSON结果: {json_file}")
    
    # 保存最佳模型
    if GridSearchConfig.SAVE_CHECKPOINT and 'model_state' in best_overall:
        best_model_path = f"{GridSearchConfig.SAVE_DIR}/best_model_{timestamp}.pth"
        torch.save({
            'config': {k: v for k, v in best_overall.items() if k not in ['model_state', 'F_np', 'labels_pred', 'true_labels']},
            'model_state_dict': best_overall['model_state']
        }, best_model_path)
        log(f"  最佳模型: {best_model_path}")

    # 保存t-SNE所需的数据
    if 'F_np' in best_overall and best_overall['F_np'] is not None:
        tsne_dir = './tsne'
        os.makedirs(tsne_dir, exist_ok=True)
        tsne_data = {
            'features': best_overall['F_np'],  # 特征表示 (n_samples, n_clusters)
            'labels': best_overall['true_labels'],  # 真实标签
            'labels_pred': best_overall['labels_pred'],  # 预测标签
            'ACC': best_overall['best_ACC'],
            'NMI': best_overall['best_NMI'],
            'ARI': best_overall['best_ARI'],
            'epoch': best_overall['best_epoch'],
            'dataset': GridSearchConfig.DATASET
        }
        tsne_save_path = f"{tsne_dir}/{GridSearchConfig.DATASET}_tsne_data.npz"
        np.savez(tsne_save_path, **tsne_data)
        log(f"  t-SNE数据: {tsne_save_path}")
    
    log(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)
    
    return best_overall, all_results


# ==================== 主入口 ====================
if __name__ == '__main__':
    best, results = grid_search()