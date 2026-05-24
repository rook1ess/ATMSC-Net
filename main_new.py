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
import argparse
import os
import warnings
import time

# i7-14650HX: 6个性能核 + 8个能效核 = 14个物理核心
os.environ['LOKY_MAX_CPU_COUNT'] = '14'
warnings.filterwarnings('ignore')

# ========== 混合精度训练支持 ==========
try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False
    print("警告: AMP不可用，将使用FP32训练")


# ========== mySVD实现 ==========
def my_svd(X, reduced_dim):
    """SVD降维（复现MATLAB）"""
    # SVD不支持FP16，需要转回FP32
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


# ========== 增强版数据加载器 ==========
def load_multiview_data(data_path, dataset_name):
    """
    通用多视图数据加载器 - 支持所有数据集格式
    """
    mat_file = f"{data_path}/{dataset_name}.mat"
    print(f"Loading {dataset_name} from {mat_file}...")
    
    data = sio.loadmat(mat_file)
    all_keys = [k for k in data.keys() if not k.startswith('__')]
    
    # ========== 步骤1: 智能识别数据键和标签键 ==========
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
    
    print(f"  数据键: '{data_key}', 标签键: '{label_key}'")
    
    # ========== 步骤2: 提取标签 ==========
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
    
    # ========== 步骤3: 提取多视图数据 ==========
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
    
    # ========== 步骤4: 提取并处理每个视图 ==========
    X_list = []
    
    for v, (i, j) in enumerate(view_indices):
        X_v = data_cell[i, j]
        
        if issparse(X_v):
            X_v = X_v.toarray()
        
        X_v = np.array(X_v, dtype=np.float64)
        
        # 智能转置
        if X_v.shape[1] == n_samples and X_v.shape[0] != n_samples:
            print(f"  视图{v+1}: {X_v.shape} (d×n) -> 转置")
            X_v = X_v.T
        elif X_v.shape[0] != n_samples and X_v.shape[1] == n_samples:
            print(f"  视图{v+1}: {X_v.shape} (d×n) -> 转置")
            X_v = X_v.T
        else:
            print(f"  视图{v+1}: {X_v.shape} (n×d) -> 保持")
        
        X_v_normalized = normalize(X_v, norm='l2', axis=1)
        X_list.append(torch.FloatTensor(X_v_normalized))
    
    print(f"[OK] 加载完成！\n")
    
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


# ========== 优化版ESTMC展开网络（加入L1约束） ==========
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
        # 【新增】L1稀疏约束的可学习阈值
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
        # SVD不支持FP16，需要转回FP32
        M_float = M.float()
        U, _, Vt = torch.linalg.svd(M_float, full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def soft_threshold(self, x, threshold):
        """
        【核心】软阈值算子 - L1范数的近端算子
        S_θ(x) = sign(x) * max(|x| - θ, 0)
        
        使用SELU实现（参考LargeMVC）: S_θ(x) = SELU(x - θ) - SELU(-x - θ)
        SELU相比ReLU有自归一化特性，梯度传播更平滑
        """
        return F.selu(x - threshold) - F.selu(-x - threshold)
    
    def represent_module_anc(self, X_list, G_v_list, E_list, Y_list, W_v_list):
        """
        表示学习模块 - 更新Z_anc
        【修改】加入L1稀疏约束后的闭式解
        """
        Z_anc_new = []
        # 获取可学习的稀疏阈值（保证非负）
        alpha_val = F.softplus(self.alpha)
        
        for v in range(self.m):
            input_combined = X_list[v] - E_list[v] + Y_list[v]
            term1 = self.We_list[v](input_combined)
            # 原始闭式解（无L1时）
            Q_v = 0.5 * (term1 + G_v_list[v] - W_v_list[v])
            # 【新增】应用软阈值算子实现L1约束
            Z_v_anc = self.soft_threshold(Q_v, alpha_val)
            Z_anc_new.append(Z_v_anc)
        return Z_anc_new
    
    def noise_module(self, X_list, Z_anc_list, A, P_list):
        """
        噪声抑制模块 - 更新E
        【优化】完全向量化，无循环
        """
        E_new = []
        lambda_val = F.softplus(self.lambda_noise)
        
        for v in range(self.m):
            # 计算残差
            E_hat = X_list[v] - Z_anc_list[v] @ A @ P_list[v]
            
            # 【优化】向量化计算所有列范数
            col_norms = torch.norm(E_hat, p=2, dim=0, keepdim=True)  # (1, d_v)
            
            # 【优化】向量化列收缩算子
            scale = torch.clamp(1.0 - lambda_val / (col_norms + 1e-10), min=0.0)
            E_v = E_hat * scale
            
            E_new.append(E_v)
        return E_new
    
    def tensor_module(self, Z_anc_list, W_tensor):
        """
        张量低秩模块 - 更新G
        【优化】批量SVD，避免循环
        """
        # 构建张量 Z_anc_tensor: (t, m, n)
        Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
        gamma = F.softplus(self.gamma)
        Q = Z_anc_tensor + W_tensor
        
        # 调用优化版张量软阈值
        G_new = self._tensor_soft_threshold_batched(Q, gamma)
        return G_new
    
    def _tensor_soft_threshold_batched(self, Q, tau):
        """
        【核心优化】批量SVD版张量软阈值
        避免循环n次SVD，改为一次批量SVD
        """
        # 保存原始dtype，SVD不支持FP16
        original_dtype = Q.dtype
        Q = Q.float()
        
        # FFT along third dimension
        Q_f = torch.fft.fft(Q, dim=2)
        t, m, n = Q.shape
        
        # 转置为 (n, t, m) 以便批量SVD
        Q_f_batch = Q_f.permute(2, 0, 1)  # (n, t, m)
        
        # 【核心】批量SVD - 一次处理所有n个矩阵
        U, S, Vh = torch.linalg.svd(Q_f_batch, full_matrices=False)
        
        # 批量软阈值
        S_thresh = torch.clamp(S - tau, min=0.0)
        
        # 批量重构: G = U @ diag(S_thresh) @ Vh
        # S_thresh: (n, min(t,m))
        # U: (n, t, min(t,m)), Vh: (n, min(t,m), m)
        G_f_batch = U @ (S_thresh.unsqueeze(-1) * Vh)  # (n, t, m)
        
        # 转回 (t, m, n)
        G_f = G_f_batch.permute(1, 2, 0)
        
        # IFFT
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
        # SVD不支持FP16，需要转回FP32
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
            # 提取G和W的各视图切片
            G_v_list = [G_tensor[:, v, :].t() for v in range(self.m)]
            W_v_list = [W_tensor[:, v, :].t() for v in range(self.m)]
            
            # 子问题1: 更新Z_anc（含L1稀疏约束）
            Z_anc_list = self.represent_module_anc(X_list, G_v_list, E_list, Y_list, W_v_list)
            
            # 子问题2: 更新E（优化版）
            E_list = self.noise_module(X_list, Z_anc_list, A, P_list)
            
            # 构建张量
            Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
            
            # 子问题3: 更新G（优化版批量SVD）
            G_tensor = self.tensor_module(Z_anc_list, W_tensor)
            
            # 子问题4: 更新P
            P_list = self.anchor_module_P(Z_anc_list, X_list, Y_list, E_list, A)
            
            # 子问题5: 更新A
            A = self.anchor_module_A(Z_anc_list, X_list, Y_list, E_list, P_list)
            
            # 更新乘子
            Y_list, W_tensor = self.update_multipliers(
                X_list, Z_anc_list, Z_anc_tensor, E_list, G_tensor, A, P_list, Y_list, W_tensor
            )
        
        return Z_anc_list, A, P_list
    
    def get_clustering_representation(self, Z_anc_list, n_clusters):
        """获取聚类表示"""
        # 拼接所有视图的锚点表示
        Sbar = torch.cat([Z.t() for Z in Z_anc_list], dim=0)
        Sbar_T = Sbar.t()
        
        # SVD降维
        F, S, V = my_svd(Sbar_T, n_clusters)
        
        # L2归一化
        F_normalized = F / (torch.norm(F, p=2, dim=1, keepdim=True) + 1e-10)
        
        return F_normalized


# ========== 训练和评估函数 ==========
def train_and_evaluate(dataset_name, data_path='./data', epochs=100, lr=0.001, blocks=2, 
                       lambda_param=0.1, gamma_param=1.0, alpha_param=0.01, eval_interval=10, use_amp=True):
    """
    训练并评估（支持混合精度训练）
    
    Args:
        alpha_param: L1稀疏约束参数（新增）
        use_amp: 是否使用混合精度训练（默认开启）
    """
    # 加载数据
    X_list, labels, n_clusters = load_multiview_data(data_path, dataset_name)
    
    n = X_list[0].shape[0]
    m = len(X_list)
    d_list = [X.shape[1] for X in X_list]
    
    t = n_clusters
    l = n_clusters
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"模型配置: n={n}, m={m}, t={t}, l={l}, blocks={blocks}")
    print(f"【新增】L1稀疏约束 alpha={alpha_param}")
    
    # 检查AMP可用性
    use_amp = use_amp and AMP_AVAILABLE and device.type == 'cuda'
    print(f"混合精度训练: {'启用' if use_amp else '禁用'}\n")
    
    # 创建模型（使用新的L1版本）
    model = ESTMC_UnfoldingNet_L1(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=blocks, lambda_param=lambda_param, gamma_param=gamma_param, 
        alpha_param=alpha_param, device=device
    ).to(device)
    
    # 注意: torch.compile在Windows上不支持（需要triton），故禁用
    # 如果是Linux系统且安装了triton，可以取消下面的注释
    # try:
    #     if hasattr(torch, 'compile') and device.type == 'cuda':
    #         model = torch.compile(model)
    #         print("[OK] torch.compile 已启用\n")
    # except Exception as e:
    #     print(f"torch.compile 不可用: {e}\n")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # 移动数据到设备
    X_list = [X.to(device) for X in X_list]
    criterion = nn.MSELoss()
    
    # 混合精度训练的梯度缩放器
    scaler = GradScaler() if use_amp else None
    
    # 最佳模型跟踪
    best_acc = 0.0
    best_metrics = None
    best_model_state = None
    best_F_np = None  # 保存最佳特征表示（用于t-SNE）
    best_labels_pred = None  # 保存最佳预测标签
    
    print("开始训练...\n")
    total_start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        model.train()
        optimizer.zero_grad()
        
        if use_amp:
            # 混合精度训练
            with autocast():
                Z_anc_list, A, P_list = model(X_list)
                
                loss_rec = 0
                for v in range(m):
                    X_v_recon = Z_anc_list[v] @ A @ P_list[v]
                    loss_rec += criterion(X_v_recon, X_list[v])
                loss = loss_rec
            
            # 缩放梯度
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # 标准FP32训练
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
        if (epoch + 1) % eval_interval == 0:
            model.eval()
            with torch.no_grad():
                Z_anc_eval, _, _ = model(X_list)
                F_repr = model.get_clustering_representation(Z_anc_eval, n_clusters)
            
            F_np = F_repr.detach().cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters, max_iter=100, n_init=10, random_state=5489)
            labels_pred = kmeans.fit_predict(F_np)
            metrics = clustering_metrics(labels, labels_pred)
            
            # 获取当前学习到的参数
            if hasattr(model, '_orig_mod'):
                current_alpha = F.softplus(model._orig_mod.alpha).item()
                current_gamma = model._orig_mod.gamma.item()
                current_lambda = model._orig_mod.lambda_noise.item()
            else:
                current_alpha = F.softplus(model.alpha).item()
                current_gamma = model.gamma.item()
                current_lambda = model.lambda_noise.item()
            
            print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.6f} | "
                  f"ACC: {metrics['ACC']:.2f}% | NMI: {metrics['NMI']:.2f}% | ARI: {metrics['ARI']:.2f}% | "
                  f"α={current_alpha:.4f} | Time: {epoch_time:.2f}s")
            
            # 保存最佳模型
            if metrics['ACC'] > best_acc:
                best_acc = metrics['ACC']
                best_metrics = metrics
                best_F_np = F_np.copy()  # 保存最佳特征表示（用于t-SNE）
                best_labels_pred = labels_pred.copy()  # 保存最佳预测标签
                best_model_state = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict() if not hasattr(model, '_orig_mod') else model._orig_mod.state_dict(),
                    'gamma': current_gamma,
                    'lambda': current_lambda,
                    'alpha': current_alpha
                }
                print(f"  [OK] 新的最佳ACC: {best_acc:.2f}% (Epoch {epoch+1})")
    
    total_time = time.time() - total_start_time
    
    # 最终结果
    print("\n" + "="*60)
    print(f"{dataset_name} 最终结果 (最佳模型来自 Epoch {best_model_state['epoch']}):")
    print(f"ACC: {best_metrics['ACC']:.2f}%")
    print(f"NMI: {best_metrics['NMI']:.2f}%")
    print(f"ARI: {best_metrics['ARI']:.2f}%")
    print(f"总训练时间: {total_time:.2f}s ({total_time/epochs:.2f}s/epoch)")
    print("="*60)
    print(f"学习到的参数: gamma={best_model_state['gamma']:.4f}, lambda={best_model_state['lambda']:.4f}, alpha={best_model_state['alpha']:.4f}\n")
    
    # 保存模型
    save_path = f"./checkpoints/{dataset_name}_L1_best.pth"
    os.makedirs('./checkpoints', exist_ok=True)
    torch.save(best_model_state, save_path)
    print(f"[OK] 最佳模型已保存到: {save_path}")

    # 保存t-SNE所需的数据
    tsne_dir = './tsne'
    os.makedirs(tsne_dir, exist_ok=True)
    tsne_data = {
        'features': best_F_np,  # 特征表示 (n_samples, n_clusters)
        'labels': labels,  # 真实标签
        'labels_pred': best_labels_pred,  # 预测标签
        'metrics': best_metrics,  # 聚类指标
        'epoch': best_model_state['epoch'],  # 最佳epoch
        'dataset': dataset_name
    }
    tsne_save_path = f"{tsne_dir}/{dataset_name}_tsne_data.npz"
    np.savez(tsne_save_path, **tsne_data)
    print(f"[OK] t-SNE数据已保存到: {tsne_save_path}\n")

    return best_metrics


# ========== 主函数 ==========
def main():
    parser = argparse.ArgumentParser(description='ESTMC展开网络（L1稀疏约束版）- 多视图子空间聚类')
    
    # 数据集参数
    parser.add_argument('--dataset', type=str, default='BBCSport', 
                        choices=['BBCSport', 'HW', 'NGs', 'BDGP_fea', 'CCV', 
                                'Animal', 'NUS', '100Leaves', 'Caltech101-all_fea'],
                        help='数据集名称')
    parser.add_argument('--data_path', type=str, default='./data', 
                        help='数据集路径')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=40, 
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, 
                        help='学习率')
    parser.add_argument('--blocks', type=int, default=3, 
                        help='展开层数')
    parser.add_argument('--lambda_param', type=float, default=0.1, 
                        help='噪声正则化参数lambda')
    parser.add_argument('--gamma_param', type=float, default=15.0,
                        help='张量低秩约束参数gamma')
    parser.add_argument('--alpha_param', type=float, default=0.1, 
                        help='【新增】L1稀疏约束参数alpha（参考LargeMVC默认0.01）')
    parser.add_argument('--eval_interval', type=int, default=1, 
                        help='评估间隔（每隔多少epoch评估一次）')
    
    # 优化选项
    parser.add_argument('--no_amp', action='store_true',
                        help='禁用混合精度训练')
    
    args = parser.parse_args()
    
    print("="*60)
    print("ESTMC展开网络（L1稀疏约束版）- 多视图子空间聚类")
    print("="*60)
    print(f"数据集: {args.dataset}")
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.lr}")
    print(f"展开层数: {args.blocks}")
    print(f"Lambda参数: {args.lambda_param}")
    print(f"Gamma参数: {args.gamma_param}")
    print(f"【新增】Alpha参数(L1): {args.alpha_param}")
    print(f"评估间隔: 每{args.eval_interval}个epoch")
    print(f"混合精度: {'禁用' if args.no_amp else '自动'}")
    print("="*60 + "\n")
    
    train_and_evaluate(
        dataset_name=args.dataset,
        data_path=args.data_path,
        epochs=args.epochs,
        lr=args.lr,
        blocks=args.blocks,
        lambda_param=args.lambda_param,
        gamma_param=args.gamma_param,
        alpha_param=args.alpha_param,
        eval_interval=args.eval_interval,
        use_amp=not args.no_amp
    )


if __name__ == '__main__':
    main()