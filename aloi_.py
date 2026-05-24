"""
ALOI-100数据集 - 网格搜索脚本
主要搜索: blocks, gamma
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
    DATASET = 'ALOI-100'
    DATA_DIR = './data/aloi-100'
    N_CLASSES = 100  # 使用前100类
    
    # 训练固定参数
    EPOCHS = 35
    LR = 0.001
    EVAL_INTERVAL = 1
    USE_AMP = True
    
    # ==================== 搜索范围设置 ====================
    BLOCKS_RANGE = [3, 4, 5]
    GAMMA_RANGE = [10.0, 12.0, 15.0, 16.0, 18.0]
    
    # 预留参数 (暂时固定)
    SEARCH_ALPHA = False
    ALPHA_RANGE = [0.001, 0.005, 0.01]
    ALPHA_DEFAULT = 0.01
    
    SEARCH_LAMBDA = False
    LAMBDA_RANGE = [0.01, 0.1]
    LAMBDA_DEFAULT = 0.01
    
    # 结果保存
    SAVE_DIR = './grid_search_results/aloi100'
    SAVE_CHECKPOINT = True


# ==================== ALOI-100 数据加载器 ====================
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


# ==================== ESTMC展开网络 ====================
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
    t = l = n_clusters
    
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
                loss = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list[v]) for v in range(m))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            Z_anc_list, A, P_list = model(X_list)
            loss = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list[v]) for v in range(m))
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
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    training_time = time.time() - start_time
    
    return best_metrics, best_model_state, training_time, history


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
    log("ESTMC 网格搜索 - ALOI-100数据集")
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
    log(f"  类别数: {GridSearchConfig.N_CLASSES}")
    log(f"  Epochs: {GridSearchConfig.EPOCHS}")
    log(f"  学习率: {GridSearchConfig.LR}")
    log(f"  评估间隔: {GridSearchConfig.EVAL_INTERVAL}")
    log(f"  使用AMP: {GridSearchConfig.USE_AMP}")
    
    # 加载数据（只加载一次）
    log(f"\n[加载数据]")
    X_list, labels, n_clusters, view_names = load_aloi100(
        GridSearchConfig.DATA_DIR,
        GridSearchConfig.N_CLASSES
    )
    X_list_device = [X.to(device) for X in X_list]
    
    log(f"  样本数: {X_list[0].shape[0]}")
    log(f"  视图数: {len(X_list)}")
    log(f"  类别数: {n_clusters}")
    for i, (name, X) in enumerate(zip(view_names, X_list)):
        log(f"  视图{i+1} [{name}]: {X.shape[1]}维")
    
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
            metrics, model_state, train_time, history = train_single_config(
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
        log(f"{rank:<5} {r['blocks']:<8} {r['gamma']:<8.1f} {r['alpha']:<10.4f} {r['lambda']:<10.4f} "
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
        log(f"  gamma={g:5.1f}: ACC={best_for_gamma['best_ACC']:.2f}% | "
            f"blocks={best_for_gamma['blocks']} | "
            f"NMI={best_for_gamma['best_NMI']:.2f}% | ARI={best_for_gamma['best_ARI']:.2f}%")
    
    # ==================== 保存JSON结果 ====================
    json_output = {
        'meta': {
            'dataset': GridSearchConfig.DATASET,
            'n_classes': GridSearchConfig.N_CLASSES,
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
            'config': {k: v for k, v in best_overall.items() if k != 'model_state'},
            'model_state_dict': best_overall['model_state']
        }, best_model_path)
        log(f"  最佳模型: {best_model_path}")
    
    log(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 80)
    
    return best_overall, all_results


# ==================== 主入口 ====================
if __name__ == '__main__':
    best, results = grid_search()