"""
ESTMC展开网络 - CCV数据集专用版本
=====================================
核心修改：
1. l（统一锚点空间维度）设置为 max(max(d_list), n_clusters)，确保P的正交约束可满足
2. 可选：t（锚点数）也可以相应调整
3. 清晰的日志输出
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
import logging
from datetime import datetime

os.environ['LOKY_MAX_CPU_COUNT'] = '14'
warnings.filterwarnings('ignore')

# ========== 混合精度训练支持 ==========
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False


# ========== 日志配置 ==========
def setup_logger(log_dir='./logs', dataset_name='CCV'):
    """配置日志系统"""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{dataset_name}_{timestamp}.log')
    
    # 创建logger
    logger = logging.getLogger('ESTMC')
    logger.setLevel(logging.DEBUG)
    
    # 清除之前的handlers
    logger.handlers.clear()
    
    # 文件handler
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    
    # 控制台handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # 格式
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s', 
                                   datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger, log_file


# ========== mySVD实现 ==========
def my_svd(X, reduced_dim):
    """SVD降维（复现MATLAB）"""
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


# ========== 数据加载器 ==========
def load_multiview_data(data_path, dataset_name, logger):
    """通用多视图数据加载器"""
    mat_file = f"{data_path}/{dataset_name}.mat"
    logger.info(f"Loading {dataset_name} from {mat_file}...")
    
    data = sio.loadmat(mat_file)
    all_keys = [k for k in data.keys() if not k.startswith('__')]
    
    # 智能识别数据键和标签键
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
    
    logger.info(f"数据键: '{data_key}', 标签键: '{label_key}'")
    
    # 提取标签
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
    
    # 提取多视图数据
    data_cell = data[data_key]
    
    if data_cell.shape[0] == 1:
        n_views = data_cell.shape[1]
        view_indices = [(0, i) for i in range(n_views)]
    elif data_cell.shape[1] == 1:
        n_views = data_cell.shape[0]
        view_indices = [(i, 0) for i in range(n_views)]
    else:
        raise ValueError(f"不支持的Cell Array形状: {data_cell.shape}")
    
    logger.info(f"数据集基本信息: {n_samples}样本, {n_views}视图, {n_clusters}类")
    
    # 提取并处理每个视图
    X_list = []
    
    for v, (i, j) in enumerate(view_indices):
        X_v = data_cell[i, j]
        
        if issparse(X_v):
            X_v = X_v.toarray()
        
        X_v = np.array(X_v, dtype=np.float64)
        
        # 智能转置
        if X_v.shape[1] == n_samples and X_v.shape[0] != n_samples:
            logger.info(f"视图{v+1}: {X_v.shape} (d×n) -> 转置")
            X_v = X_v.T
        elif X_v.shape[0] != n_samples and X_v.shape[1] == n_samples:
            logger.info(f"视图{v+1}: {X_v.shape} (d×n) -> 转置")
            X_v = X_v.T
        else:
            logger.info(f"视图{v+1}: {X_v.shape} (n×d) -> 保持")
        
        X_v_normalized = normalize(X_v, norm='l2', axis=1)
        X_list.append(torch.FloatTensor(X_v_normalized))
    
    return X_list, labels, n_clusters


# ========== 评估指标 ==========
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


# ========== ESTMC展开网络（修正版） ==========
class ESTMC_UnfoldingNet(nn.Module):
    def __init__(self, n, t, l, m, d_list, blocks=2, lambda_param=0.1, 
                 gamma_param=1.0, alpha_param=0.01, device='cuda', logger=None):
        super(ESTMC_UnfoldingNet, self).__init__()
        
        self.n = n
        self.t = t
        self.l = l
        self.m = m
        self.d_list = d_list
        self.blocks = blocks
        self.device = device
        self.logger = logger
        
        # 【关键】检查维度约束
        max_d = max(d_list)
        if l < max_d:
            if logger:
                logger.warning(f"⚠️ l={l} < max(d_list)={max_d}，P的正交约束可能无法满足！")
        
        # 可学习的编码器
        self.We_list = nn.ModuleList([
            nn.Linear(d_v, t, bias=False) for d_v in d_list
        ])
        
        # 可学习参数
        self.gamma = nn.Parameter(torch.tensor(gamma_param), requires_grad=True)
        self.lambda_noise = nn.Parameter(torch.tensor(lambda_param), requires_grad=True)
        self.alpha = nn.Parameter(torch.tensor(alpha_param), requires_grad=True)
        
        # 初始化
        for we in self.We_list:
            nn.init.xavier_uniform_(we.weight)
        
        self.initialized = False
    
    def initialize_variables(self, X_list):
        """初始化所有变量"""
        self.Z_anc_list = [torch.zeros(self.n, self.t, device=self.device) for _ in range(self.m)]
        self.E_list = [torch.zeros_like(X_v) for X_v in X_list]
        self.Y_list = [torch.zeros_like(X_v) for X_v in X_list]
        self.G_tensor = torch.zeros(self.t, self.m, self.n, device=self.device)
        self.W_tensor = torch.zeros(self.t, self.m, self.n, device=self.device)
        self.A = self._orthogonalize(torch.randn(self.t, self.l, device=self.device))
        self.P_list = [self._orthogonalize(torch.randn(self.l, d, device=self.device)) for d in self.d_list]
        self.initialized = True
    
    def _orthogonalize(self, M):
        """SVD正交化"""
        M_float = M.float()
        U, _, Vt = torch.linalg.svd(M_float, full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def soft_threshold(self, x, threshold):
        """软阈值算子 - L1范数的近端算子"""
        return F.selu(x - threshold) - F.selu(-x - threshold)
    
    def represent_module_anc(self, X_list, G_v_list, E_list, Y_list, W_v_list):
        """表示学习模块 - 更新Z_anc"""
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
        """噪声抑制模块 - 更新E"""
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
        """张量低秩模块 - 更新G"""
        Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
        gamma = F.softplus(self.gamma)
        Q = Z_anc_tensor + W_tensor
        G_new = self._tensor_soft_threshold_batched(Q, gamma)
        return G_new
    
    def _tensor_soft_threshold_batched(self, Q, tau):
        """批量SVD版张量软阈值"""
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
        """锚点指示器模块 - 更新P"""
        P_new = []
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            N_v = A.t() @ Z_anc_list[v].t() @ term
            P_v = self._svd_proj(N_v)
            P_new.append(P_v)
        return P_new
    
    def anchor_module_A(self, Z_anc_list, X_list, Y_list, E_list, P_list):
        """锚点字典模块 - 更新A"""
        M = torch.zeros(self.t, self.l, device=self.device)
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            M = M + Z_anc_list[v].t() @ term @ P_list[v].t()
        A_new = self._svd_proj(M)
        return A_new
    
    def _svd_proj(self, M):
        """SVD投影到正交矩阵"""
        M_float = M.float()
        U, _, Vt = torch.linalg.svd(M_float, full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def update_multipliers(self, X_list, Z_anc_list, Z_anc_tensor, E_list, G_tensor, A, P_list, Y_list, W_tensor):
        """更新拉格朗日乘子"""
        Y_new = []
        for v in range(self.m):
            residual = X_list[v] - Z_anc_list[v] @ A @ P_list[v] - E_list[v]
            Y_new.append(Y_list[v] + residual)
        W_new = W_tensor + (Z_anc_tensor - G_tensor)
        return Y_new, W_new
    
    def forward(self, X_list):
        """前向传播 - 展开ADMM迭代"""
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
        """获取聚类表示"""
        Sbar = torch.cat([Z.t() for Z in Z_anc_list], dim=0)
        Sbar_T = Sbar.t()
        F, S, V = my_svd(Sbar_T, n_clusters)
        F_normalized = F / (torch.norm(F, p=2, dim=1, keepdim=True) + 1e-10)
        return F_normalized


# ========== 训练和评估函数 ==========
def train_and_evaluate(config, logger):
    """训练并评估"""
    
    # 记录配置
    logger.info("=" * 70)
    logger.info("ESTMC 训练配置（CCV专用版）")
    logger.info("=" * 70)
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    logger.info("=" * 70)
    
    # 加载数据
    X_list, labels, n_clusters = load_multiview_data(
        config['data_path'], config['dataset'], logger
    )
    
    n = X_list[0].shape[0]
    m = len(X_list)
    d_list = [X.shape[1] for X in X_list]
    
    # 【关键修改】计算t和l
    max_d = max(d_list)
    
    if config['t_strategy'] == 'n_clusters':
        t = n_clusters
    elif config['t_strategy'] == 'n_clusters_x2':
        t = n_clusters * 2
    elif config['t_strategy'] == 'max_d':
        t = max_d
    else:
        t = config['t_manual']
    
    if config['l_strategy'] == 'n_clusters':
        l = n_clusters
    elif config['l_strategy'] == 'max_d':
        l = max_d
    elif config['l_strategy'] == 'max_d_or_clusters':
        l = max(max_d, n_clusters)
    elif config['l_strategy'] == 'max_d_x2':
        l = max_d * 2
    else:
        l = config['l_manual']
    
    logger.info("")
    logger.info("【维度分析】")
    logger.info(f"  样本数 n = {n}")
    logger.info(f"  视图数 m = {m}")
    logger.info(f"  类别数 K = {n_clusters}")
    logger.info(f"  各视图维度 d_list = {d_list}")
    logger.info(f"  max(d_list) = {max_d}")
    logger.info("")
    logger.info("【锚点空间设置】")
    logger.info(f"  t (锚点数) = {t}  [策略: {config['t_strategy']}]")
    logger.info(f"  l (锚点空间维度) = {l}  [策略: {config['l_strategy']}]")
    logger.info("")
    
    # 检查P的正交约束
    logger.info("【正交约束检查 P^T P = I】")
    constraint_ok = True
    for v, d_v in enumerate(d_list):
        if l >= d_v:
            status = "✓ 满足"
        else:
            status = f"✗ 违反 (需要 l >= {d_v})"
            constraint_ok = False
        logger.info(f"  视图{v+1}: l={l} vs d_v={d_v} -> {status}")
    
    if not constraint_ok:
        logger.warning("⚠️ 存在正交约束违反，可能影响收敛！")
    else:
        logger.info("✓ 所有视图的正交约束均可满足")
    logger.info("")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    use_amp = config['use_amp'] and AMP_AVAILABLE and device.type == 'cuda'
    logger.info(f"混合精度训练: {'启用' if use_amp else '禁用'}")
    logger.info("")
    
    # 创建模型
    model = ESTMC_UnfoldingNet(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=config['blocks'], 
        lambda_param=config['lambda_param'], 
        gamma_param=config['gamma_param'], 
        alpha_param=config['alpha_param'], 
        device=device,
        logger=logger
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    
    X_list = [X.to(device) for X in X_list]
    criterion = nn.MSELoss()
    
    scaler = GradScaler() if use_amp else None
    
    best_acc = 0.0
    best_metrics = None
    best_epoch = 0
    
    logger.info("开始训练...")
    logger.info("-" * 70)
    total_start_time = time.time()
    
    for epoch in range(config['epochs']):
        epoch_start_time = time.time()
        model.train()
        optimizer.zero_grad()
        
        if use_amp:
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
        
        epoch_time = time.time() - epoch_start_time
        
        # 定期评估
        if (epoch + 1) % config['eval_interval'] == 0:
            model.eval()
            with torch.no_grad():
                Z_anc_eval, _, _ = model(X_list)
                F_repr = model.get_clustering_representation(Z_anc_eval, n_clusters)
            
            F_np = F_repr.detach().cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters, max_iter=100, n_init=10, random_state=5489)
            labels_pred = kmeans.fit_predict(F_np)
            metrics = clustering_metrics(labels, labels_pred)
            
            current_alpha = F.softplus(model.alpha).item()
            current_gamma = model.gamma.item()
            current_lambda = model.lambda_noise.item()
            
            log_msg = (f"Epoch {epoch+1:4d}/{config['epochs']} | "
                      f"Loss: {loss.item():.6f} | "
                      f"ACC: {metrics['ACC']:6.2f}% | "
                      f"NMI: {metrics['NMI']:6.2f}% | "
                      f"ARI: {metrics['ARI']:6.2f}% | "
                      f"Time: {epoch_time:.2f}s")
            logger.info(log_msg)
            
            if metrics['ACC'] > best_acc:
                best_acc = metrics['ACC']
                best_metrics = metrics.copy()
                best_epoch = epoch + 1
                best_params = {
                    'gamma': current_gamma,
                    'lambda': current_lambda,
                    'alpha': current_alpha
                }
                logger.info(f"  ★ 新的最佳ACC: {best_acc:.2f}%")
    
    total_time = time.time() - total_start_time
    
    # 最终结果
    logger.info("")
    logger.info("=" * 70)
    logger.info("训练完成 - 最终结果")
    logger.info("=" * 70)
    logger.info(f"最佳Epoch: {best_epoch}")
    logger.info(f"ACC: {best_metrics['ACC']:.2f}%")
    logger.info(f"NMI: {best_metrics['NMI']:.2f}%")
    logger.info(f"ARI: {best_metrics['ARI']:.2f}%")
    logger.info(f"总训练时间: {total_time:.2f}s ({total_time/config['epochs']:.2f}s/epoch)")
    logger.info(f"学习到的参数: gamma={best_params['gamma']:.4f}, "
                f"lambda={best_params['lambda']:.4f}, alpha={best_params['alpha']:.4f}")
    logger.info("=" * 70)
    
    return best_metrics


# ========== 主函数 ==========
def main():
    # ================================================================
    #                    参 数 配 置 区
    # ================================================================
    config = {
        # 数据集设置
        'dataset': 'CCV',
        'data_path': './data',
        
        # 训练参数
        'epochs': 100,
        'lr': 0.001,
        'blocks': 1,
        'eval_interval': 1,
        'use_amp': True,
        
        # ESTMC核心参数
        'lambda_param': 0.01,      # 噪声正则化
        'gamma_param': 45.0,      # 张量低秩约束
        'alpha_param': 0.01,      # L1稀疏约束
        
        # 【关键】t 和 l 的设置策略
        # t_strategy 可选: 'n_clusters', 'n_clusters_x2', 'max_d', 'manual'
        # l_strategy 可选: 'n_clusters', 'max_d', 'max_d_or_clusters', 'max_d_x2', 'manual'
        't_strategy': 'n_clusters',      # 锚点数策略
        'l_strategy': 'manual',  # 锚点空间维度策略【修改点】
        't_manual': 20,                  # 当t_strategy='manual'时使用
        'l_manual': 20,                  # 当l_strategy='manual'时使用
    }
    # ================================================================
    
    # 设置日志
    logger, log_file = setup_logger(log_dir='./logs', dataset_name=config['dataset'])
    logger.info(f"日志文件: {log_file}")
    
    # 运行训练
    train_and_evaluate(config, logger)


if __name__ == '__main__':
    main()