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
import json
import traceback
from datetime import datetime
import time
import warnings
import argparse

# ========== 环境配置 ==========
os.environ['LOKY_MAX_CPU_COUNT'] = '14'  # i7-14650HX: 6个性能核 + 8个能效核
warnings.filterwarnings('ignore')

# ========== 混合精度训练支持 ==========
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False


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
def load_multiview_data(data_path, dataset_name):
    """通用多视图数据加载器"""
    mat_file = f"{data_path}/{dataset_name}.mat"
    print(f"Loading {dataset_name} from {mat_file}...")
    
    data = sio.loadmat(mat_file)
    all_keys = [k for k in data.keys() if not k.startswith('__')]
    
    # 查找数据键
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
    
    # 查找标签键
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
    
    print(f"  数据键: '{data_key}', 标签键: '{label_key}'")
    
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
    
    print(f"  数据集信息: {n_samples}样本, {n_views}视图, {n_clusters}类")
    
    # 提取并处理每个视图
    X_list = []
    
    for v, (i, j) in enumerate(view_indices):
        X_v = data_cell[i, j]
        
        if issparse(X_v):
            X_v = X_v.toarray()
        
        X_v = np.array(X_v, dtype=np.float64)
        
        # 智能转置
        if X_v.shape[1] == n_samples and X_v.shape[0] != n_samples:
            X_v = X_v.T
        elif X_v.shape[0] != n_samples and X_v.shape[1] == n_samples:
            X_v = X_v.T
        
        X_v_normalized = normalize(X_v, norm='l2', axis=1)
        X_list.append(torch.FloatTensor(X_v_normalized))
    
    print(f"✅ 加载完成！\n")
    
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


# ========== ESTMC展开网络（L1稀疏约束版） ==========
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
        """软阈值算子 - SELU实现"""
        return F.selu(x - threshold) - F.selu(-x - threshold)
    
    def represent_module_anc(self, X_list, G_v_list, E_list, Y_list, W_v_list):
        """表示学习模块 - 更新Z_anc（含L1稀疏约束）"""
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
        """噪声抑制模块 - 更新E（向量化）"""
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
        """张量低秩模块 - 更新G（批量SVD）"""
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


# ========== 单次训练函数 ==========
def train_single_config(X_list, labels, n_clusters, lambda_param, gamma_param, alpha_param, lr, 
                       epochs=200, blocks=2, eval_interval=20, device='cuda', use_amp=True):
    """单次配置训练"""
    n = X_list[0].shape[0]
    m = len(X_list)
    d_list = [X.shape[1] for X in X_list]
    
    t = n_clusters
    l = n_clusters
    
    # 创建模型
    model = ESTMC_UnfoldingNet_L1(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=blocks, lambda_param=lambda_param, gamma_param=gamma_param, 
        alpha_param=alpha_param, device=device
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_list_gpu = [X.to(device) for X in X_list]
    criterion = nn.MSELoss()
    
    # 混合精度
    use_amp = use_amp and AMP_AVAILABLE and device.type == 'cuda'
    scaler = GradScaler() if use_amp else None
    
    best_acc = 0.0
    best_metrics = None
    best_F_np = None  # 保存最佳特征表示（用于t-SNE）
    best_labels_pred = None  # 保存最佳预测标签

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        if use_amp:
            with autocast():
                Z_anc_list, A, P_list = model(X_list_gpu)
                loss_rec = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list_gpu[v]) for v in range(m))
            scaler.scale(loss_rec).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            Z_anc_list, A, P_list = model(X_list_gpu)
            loss_rec = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list_gpu[v]) for v in range(m))
            loss_rec.backward()
            optimizer.step()
        
        # 定期评估
        if (epoch + 1) % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                Z_anc_eval, _, _ = model(X_list_gpu)
                F_repr = model.get_clustering_representation(Z_anc_eval, n_clusters)
            
            F_np = F_repr.detach().cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters, max_iter=100, n_init=10, random_state=5489)
            labels_pred = kmeans.fit_predict(F_np)
            metrics = clustering_metrics(labels, labels_pred)
            
            if metrics['ACC'] > best_acc:
                best_acc = metrics['ACC']
                best_metrics = metrics.copy()
                best_metrics['epoch'] = epoch + 1
                best_metrics['alpha'] = F.softplus(model.alpha).item()
                best_metrics['gamma'] = F.softplus(model.gamma).item()
                best_metrics['lambda'] = F.softplus(model.lambda_noise).item()
                best_F_np = F_np.copy()  # 保存最佳特征表示（用于t-SNE）
                best_labels_pred = labels_pred.copy()  # 保存最佳预测标签

    # 清理
    del model, optimizer, X_list_gpu
    torch.cuda.empty_cache()

    return best_metrics if best_metrics else {'ACC': 0, 'NMI': 0, 'ARI': 0}, best_F_np, best_labels_pred, labels


# ========== 网格搜索主函数 ==========
def grid_search(dataset_name, data_path='./data', epochs=150, eval_interval=10, use_amp=True):
    """通用网格搜索"""
    
    # 创建日志目录
    log_dir = './grid_search_logs'
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = f'{log_dir}/{dataset_name}_grid_search_{timestamp}.txt'
    results_file = f'{log_dir}/{dataset_name}_results_{timestamp}.json'
    
    # 定义搜索空间
    lambda_values = [0.01]
    gamma_values = [7.75, 7.8, 7.85, 8.1]
    alpha_values = [0.01]  # 0=消融实验（无L1）
    lr_values = [0.001]
    blocks_values = [3, 4, 5]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 日志函数
    def log(msg, console=True):
        if console:
            print(msg)
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
    
    # 开始
    log("=" * 70)
    log(f"{dataset_name} 网格搜索")
    log(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 70)
    log(f"搜索空间:")
    log(f"  lambda: {lambda_values}")
    log(f"  gamma: {gamma_values}")
    log(f"  alpha: {alpha_values}")
    log(f"  lr: {lr_values}")
    log(f"  blocks: {blocks_values}")
    total_configs = len(lambda_values) * len(gamma_values) * len(alpha_values) * len(lr_values) * len(blocks_values)
    log(f"总配置数: {total_configs}")
    log(f"固定参数: epochs={epochs}")
    log(f"设备: {device}, AMP: {use_amp and AMP_AVAILABLE}")
    log("=" * 70 + "\n")
    
    # 加载数据
    try:
        X_list, labels, n_clusters = load_multiview_data(data_path, dataset_name)
        log(f"数据: {len(labels)}样本, {n_clusters}类, {len(X_list)}视图\n")
    except Exception as e:
        log(f"❌ 数据加载失败: {e}")
        return
    
    # 搜索
    all_results = []
    best_overall = {'ACC': 0, 'params': None}
    current = 0
    start_time = time.time()
    
    for lam in lambda_values:
        for gam in gamma_values:
            for alp in alpha_values:
                for lr in lr_values:
                    for blk in blocks_values:
                        current += 1
                        
                        # ETA
                        if current > 1:
                            elapsed = time.time() - start_time
                            eta = elapsed / (current - 1) * (total_configs - current + 1)
                            eta_str = f"{eta/60:.1f}min" if eta < 3600 else f"{eta/3600:.1f}h"
                        else:
                            eta_str = "..."
                        
                        log(f"[{current}/{total_configs}] λ={lam}, γ={gam}, α={alp}, lr={lr}, blk={blk} | ETA: {eta_str}")
                        
                        try:
                            metrics, F_np, labels_pred, true_labels = train_single_config(
                                X_list=X_list, labels=labels, n_clusters=n_clusters,
                                lambda_param=lam, gamma_param=gam, alpha_param=alp, lr=lr,
                                epochs=epochs, blocks=blk, eval_interval=eval_interval,
                                device=device, use_amp=use_amp
                            )
                            
                            result = {
                                'lambda': lam, 'gamma': gam, 'alpha': alp, 'lr': lr, 'blocks': blk,
                                'ACC': metrics['ACC'], 'NMI': metrics['NMI'], 'ARI': metrics['ARI'],
                                'status': 'success'
                            }
                            all_results.append(result)
                            
                            log(f"  → ACC={metrics['ACC']:.2f}%, NMI={metrics['NMI']:.2f}%, ARI={metrics['ARI']:.2f}%")
                            
                            if metrics['ACC'] > best_overall['ACC']:
                                best_overall = {'ACC': metrics['ACC'], 'NMI': metrics['NMI'], 'ARI': metrics['ARI'],
                                              'params': {'lambda': lam, 'gamma': gam, 'alpha': alp, 'lr': lr, 'blocks': blk},
                                              'F_np': F_np, 'labels_pred': labels_pred, 'true_labels': true_labels}
                                log(f"  🌟 新最佳!")
                        
                        except Exception as e:
                            log(f"  ❌ 失败: {e}")
                            all_results.append({
                                'lambda': lam, 'gamma': gam, 'alpha': alp, 'lr': lr, 'blocks': blk,
                                'ACC': 0, 'NMI': 0, 'ARI': 0, 'status': 'failed', 'error': str(e)
                            })
                        
                        # 实时保存
                        with open(results_file, 'w', encoding='utf-8') as f:
                            json.dump({'results': all_results, 'best': best_overall}, f, indent=2)
    
    # 总结
    total_time = time.time() - start_time
    log(f"\n{'='*70}")
    log(f"完成! 总用时: {total_time/60:.1f}min")
    log(f"\n🏆 最佳结果:")
    log(f"ACC: {best_overall['ACC']:.2f}%, NMI: {best_overall['NMI']:.2f}%, ARI: {best_overall['ARI']:.2f}%")
    log(f"参数: {best_overall['params']}")
    
    # Top 5
    log(f"\n📊 Top 5:")
    sorted_results = sorted([r for r in all_results if r['status'] == 'success'], 
                          key=lambda x: x['ACC'], reverse=True)[:5]
    for i, r in enumerate(sorted_results, 1):
        log(f"{i}. λ={r['lambda']}, γ={r['gamma']}, α={r['alpha']}, lr={r['lr']}, blk={r['blocks']} → ACC={r['ACC']:.2f}%")
    
    log(f"\n结果已保存: {results_file}")

    # 保存t-SNE所需的数据
    if 'F_np' in best_overall and best_overall['F_np'] is not None:
        tsne_dir = './tsne'
        os.makedirs(tsne_dir, exist_ok=True)
        tsne_data = {
            'features': best_overall['F_np'],  # 特征表示 (n_samples, n_clusters)
            'labels': best_overall['true_labels'],  # 真实标签
            'labels_pred': best_overall['labels_pred'],  # 预测标签
            'ACC': best_overall['ACC'],
            'NMI': best_overall['NMI'],
            'ARI': best_overall['ARI'],
            'dataset': dataset_name
        }
        tsne_save_path = f"{tsne_dir}/{dataset_name}_tsne_data.npz"
        np.savez(tsne_save_path, **tsne_data)
        log(f"t-SNE数据已保存: {tsne_save_path}")

    return best_overall


# ========== 主函数 ==========
def main():
    parser = argparse.ArgumentParser(description='多视图聚类网格搜索')
    parser.add_argument('--dataset', type=str, default='Caltech101-all_fea', help='数据集名称')
    parser.add_argument('--data_path', type=str, default='./data', help='数据路径')
    parser.add_argument('--epochs', type=int, default=40, help='训练轮数')
    parser.add_argument('--eval_interval', type=int, default=10, help='评估间隔')
    parser.add_argument('--no_amp', action='store_true', help='禁用混合精度')
    
    args = parser.parse_args()
    
    print(f"开始 {args.dataset} 网格搜索...")
    grid_search(
        dataset_name=args.dataset,
        data_path=args.data_path,
        epochs=args.epochs,
        eval_interval=args.eval_interval,
        use_amp=not args.no_amp
    )


if __name__ == '__main__':
    main()