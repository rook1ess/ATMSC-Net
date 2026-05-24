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
from datetime import datetime
import traceback

# 设置环境
os.environ['LOKY_MAX_CPU_COUNT'] = '14'
warnings.filterwarnings('ignore')

# ========== mySVD实现 ==========
def my_svd(X, reduced_dim):
    """SVD降维（复现MATLAB）"""
    N, D = X.shape
    
    if D / N > 1.0713:
        ddata = torch.mm(X, X.t())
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
        V = torch.mm(X.t(), U * eigvalue_minus_half.unsqueeze(0))
    else:
        ddata = torch.mm(X.t(), X)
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
        U = torch.mm(X, V * eigvalue_minus_half.unsqueeze(0))
    
    return U, S, V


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


# ========== ESTMC展开网络 ==========
class ESTMC_UnfoldingNet(nn.Module):
    def __init__(self, n, t, l, m, d_list, blocks=2, lambda_param=0.1, gamma_param=1.0, device='cuda'):
        super(ESTMC_UnfoldingNet, self).__init__()
        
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
        
        for we in self.We_list:
            nn.init.xavier_uniform_(we.weight)
        
        self.initialized = False
    
    def initialize_variables(self, X_list):
        self.Z_anc_list = [torch.zeros(self.n, self.t).to(self.device) for _ in range(self.m)]
        self.E_list = [torch.zeros_like(X_v) for X_v in X_list]
        self.Y_list = [torch.zeros_like(X_v) for X_v in X_list]
        self.G_tensor = torch.zeros(self.t, self.m, self.n).to(self.device)
        self.W_tensor = torch.zeros(self.t, self.m, self.n).to(self.device)
        self.A = self._orthogonalize(torch.randn(self.t, self.l).to(self.device))
        self.P_list = [self._orthogonalize(torch.randn(self.l, d).to(self.device)) for d in self.d_list]
        self.initialized = True
    
    def _orthogonalize(self, M):
        U, _, Vt = torch.linalg.svd(M, full_matrices=False)
        return torch.mm(U, Vt)
    
    def represent_module_anc(self, X_list, G_v_list, E_list, Y_list, W_v_list):
        Z_anc_new = []
        for v in range(self.m):
            input_combined = X_list[v] - E_list[v] + Y_list[v]
            term1 = self.We_list[v](input_combined)
            Z_v_anc = 0.5 * (term1 + G_v_list[v] - W_v_list[v])
            Z_anc_new.append(Z_v_anc)
        return Z_anc_new
    
    def noise_module(self, X_list, Z_anc_list, A, P_list):
        E_new = []
        lambda_val = F.softplus(self.lambda_noise)
        
        for v in range(self.m):
            E_hat = X_list[v] - torch.mm(torch.mm(Z_anc_list[v], A), P_list[v])
            E_v = torch.zeros_like(E_hat)
            for j in range(E_hat.shape[1]):
                col = E_hat[:, j]
                col_norm = torch.norm(col, p=2)
                if col_norm > lambda_val:
                    E_v[:, j] = (col_norm - lambda_val) / col_norm * col
            E_new.append(E_v)
        return E_new
    
    def tensor_module(self, Z_anc_list, W_tensor):
        Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
        gamma = F.softplus(self.gamma)
        Q = Z_anc_tensor + W_tensor
        G_new = self._tensor_soft_threshold(Q, gamma)
        return G_new
    
    def _tensor_soft_threshold(self, Q, tau):
        Q_f = torch.fft.fft(Q, dim=2)
        t, m, n = Q.shape
        G_f = torch.zeros_like(Q_f)
        
        for k in range(n):
            Q_f_k = Q_f[:, :, k]
            U, S, Vh = torch.linalg.svd(Q_f_k, full_matrices=False)
            S_thresh = torch.clamp(S - tau, min=0.0)
            S_matrix = torch.diag(S_thresh).to(U.dtype)
            G_f[:, :, k] = torch.mm(torch.mm(U, S_matrix), Vh)
        
        G = torch.fft.ifft(G_f, dim=2).real
        return G
    
    def anchor_module_P(self, Z_anc_list, X_list, Y_list, E_list, A):
        P_new = []
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            N_v = torch.mm(torch.mm(A.t(), Z_anc_list[v].t()), term)
            P_v = self._svd_proj(N_v)
            P_new.append(P_v)
        return P_new
    
    def anchor_module_A(self, Z_anc_list, X_list, Y_list, E_list, P_list):
        M = torch.zeros(self.t, self.l).to(self.device)
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            M += torch.mm(torch.mm(Z_anc_list[v].t(), term), P_list[v].t())
        A_new = self._svd_proj(M)
        return A_new
    
    def _svd_proj(self, M):
        U, _, Vt = torch.linalg.svd(M, full_matrices=False)
        return torch.mm(U, Vt)
    
    def update_multipliers(self, X_list, Z_anc_list, Z_anc_tensor, E_list, G_tensor, A, P_list, Y_list, W_tensor):
        Y_new = []
        for v in range(self.m):
            residual = X_list[v] - torch.mm(torch.mm(Z_anc_list[v], A), P_list[v]) - E_list[v]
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
            Y_list, W_tensor = self.update_multipliers(X_list, Z_anc_list, Z_anc_tensor, E_list, G_tensor, A, P_list, Y_list, W_tensor)
        
        return Z_anc_list, A, P_list
    
    def get_clustering_representation(self, Z_anc_list, n_clusters):
        Sbar = torch.cat([Z.t() for Z in Z_anc_list], dim=0)
        Sbar_T = Sbar.t()
        F, S, V = my_svd(Sbar_T, n_clusters)
        
        F_normalized = torch.zeros_like(F)
        for i in range(F.shape[0]):
            row_norm = torch.norm(F[i, :], p=2) + 1e-10
            F_normalized[i, :] = F[i, :] / row_norm
        
        return F_normalized


# ========== 单次训练函数 ==========
def train_single_config(X_list, labels, n_clusters, lambda_param, gamma_param, 
                       epochs=200, lr=0.001, blocks=2, eval_interval=10, device='cuda'):
    """训练单个配置并返回最佳结果"""
    
    n = X_list[0].shape[0]
    m = len(X_list)
    d_list = [X.shape[1] for X in X_list]
    t = n_clusters
    l = n_clusters
    
    # 创建模型
    model = ESTMC_UnfoldingNet(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=blocks, lambda_param=lambda_param, gamma_param=gamma_param, device=device
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    X_list_gpu = [X.to(device) for X in X_list]
    criterion = nn.MSELoss()
    
    # 最佳模型跟踪
    best_acc = 0.0
    best_metrics = None
    best_epoch = 0
    
    # 训练日志
    train_log = []
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        Z_anc_list, A, P_list = model(X_list_gpu)
        
        loss_rec = 0
        for v in range(m):
            X_v_recon = torch.mm(torch.mm(Z_anc_list[v], A), P_list[v])
            loss_rec += criterion(X_v_recon, X_list_gpu[v])
        
        loss = loss_rec
        loss.backward()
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
            
            log_entry = {
                'epoch': epoch + 1,
                'loss': loss.item(),
                'ACC': metrics['ACC'],
                'NMI': metrics['NMI'],
                'ARI': metrics['ARI'],
                'gamma': model.gamma.item(),
                'lambda': model.lambda_noise.item()
            }
            train_log.append(log_entry)
            
            # 更新最佳结果
            if metrics['ACC'] > best_acc:
                best_acc = metrics['ACC']
                best_metrics = metrics
                best_epoch = epoch + 1
    
    return best_metrics, best_epoch, train_log


# ========== 网格搜索主函数 ==========
def grid_search_bdgp():
    """BDGP数据集网格搜索"""
    
    # 网格搜索参数
    lambda_values =  [0.005, 0.01, 0.02, 0.03]
    gamma_values = [9.0, 10.0, 11.0, 12.0, 14.0]
    
    # 固定参数
    dataset_name = 'BDGP_fea'
    data_path = './data'
    epochs = 100
    lr = 0.001
    blocks = 2
    eval_interval = 10
    
    # 创建日志目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f'./grid_search_logs/BDGP_{timestamp}'
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建主日志文件
    main_log_file = f'{log_dir}/grid_search_summary.txt'
    
    def log_print(message, file=None):
        """同时打印到控制台和文件"""
        print(message)
        if file:
            file.write(message + '\n')
            file.flush()
    
    # 加载数据（只加载一次）
    print("="*80)
    print(f"BDGP数据集网格搜索 - {timestamp}")
    print("="*80)
    
    try:
        X_list, labels, n_clusters = load_multiview_data(data_path, dataset_name)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}\n")
    except Exception as e:
        print(f"❌ 数据加载失败: {str(e)}")
        print(traceback.format_exc())
        return
    
    # 开始网格搜索
    total_configs = len(lambda_values) * len(gamma_values)
    current_config = 0
    
    # 存储所有结果
    all_results = []
    
    # 全局最佳结果
    global_best_acc = 0.0
    global_best_config = None
    global_best_metrics = None
    
    with open(main_log_file, 'w', encoding='utf-8') as log_f:
        log_print("="*80, log_f)
        log_print("BDGP数据集网格搜索", log_f)
        log_print("="*80, log_f)
        log_print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_f)
        log_print(f"数据集: {dataset_name}", log_f)
        log_print(f"样本数: {X_list[0].shape[0]}, 类别数: {n_clusters}", log_f)
        log_print(f"训练轮数: {epochs}", log_f)
        log_print(f"学习率: {lr}", log_f)
        log_print(f"展开层数: {blocks}", log_f)
        log_print(f"Lambda搜索范围: {lambda_values}", log_f)
        log_print(f"Gamma搜索范围: {gamma_values}", log_f)
        log_print(f"总配置数: {total_configs}", log_f)
        log_print("="*80 + "\n", log_f)
        
        # 遍历所有参数组合
        for lambda_param in lambda_values:
            for gamma_param in gamma_values:
                current_config += 1
                config_name = f"lambda_{lambda_param}_gamma_{gamma_param}"
                
                log_print("\n" + "="*80, log_f)
                log_print(f"配置 [{current_config}/{total_configs}]: Lambda={lambda_param}, Gamma={gamma_param}", log_f)
                log_print("="*80, log_f)
                log_print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_f)
                
                try:
                    start_time = time.time()
                    
                    # 训练模型
                    best_metrics, best_epoch, train_log = train_single_config(
                        X_list=X_list,
                        labels=labels,
                        n_clusters=n_clusters,
                        lambda_param=lambda_param,
                        gamma_param=gamma_param,
                        epochs=epochs,
                        lr=lr,
                        blocks=blocks,
                        eval_interval=eval_interval,
                        device=device
                    )
                    
                    elapsed_time = time.time() - start_time
                    
                    # 记录结果
                    result = {
                        'lambda': lambda_param,
                        'gamma': gamma_param,
                        'best_epoch': best_epoch,
                        'ACC': best_metrics['ACC'],
                        'NMI': best_metrics['NMI'],
                        'ARI': best_metrics['ARI'],
                        'time': elapsed_time,
                        'status': 'success'
                    }
                    all_results.append(result)
                    
                    # 打印结果
                    log_print(f"\n✅ 训练完成!", log_f)
                    log_print(f"最佳结果 (Epoch {best_epoch}):", log_f)
                    log_print(f"  ACC: {best_metrics['ACC']:.2f}%", log_f)
                    log_print(f"  NMI: {best_metrics['NMI']:.2f}%", log_f)
                    log_print(f"  ARI: {best_metrics['ARI']:.2f}%", log_f)
                    log_print(f"训练时间: {elapsed_time:.2f}秒", log_f)
                    
                    # 更新全局最佳
                    if best_metrics['ACC'] > global_best_acc:
                        global_best_acc = best_metrics['ACC']
                        global_best_config = {'lambda': lambda_param, 'gamma': gamma_param}
                        global_best_metrics = best_metrics
                        log_print(f"\n🌟 新的全局最佳ACC: {global_best_acc:.2f}%", log_f)
                    
                    # 保存详细训练日志
                    detail_log_file = f'{log_dir}/{config_name}_detail.txt'
                    with open(detail_log_file, 'w', encoding='utf-8') as detail_f:
                        detail_f.write(f"配置: Lambda={lambda_param}, Gamma={gamma_param}\n")
                        detail_f.write("="*60 + "\n\n")
                        detail_f.write("Epoch\tLoss\t\tACC(%)\t\tNMI(%)\t\tARI(%)\t\tGamma\t\tLambda\n")
                        detail_f.write("-"*100 + "\n")
                        for log_entry in train_log:
                            detail_f.write(f"{log_entry['epoch']}\t"
                                         f"{log_entry['loss']:.6f}\t"
                                         f"{log_entry['ACC']:.2f}\t\t"
                                         f"{log_entry['NMI']:.2f}\t\t"
                                         f"{log_entry['ARI']:.2f}\t\t"
                                         f"{log_entry['gamma']:.4f}\t\t"
                                         f"{log_entry['lambda']:.4f}\n")
                        detail_f.write("\n" + "="*60 + "\n")
                        detail_f.write(f"最佳结果 (Epoch {best_epoch}):\n")
                        detail_f.write(f"ACC: {best_metrics['ACC']:.2f}%\n")
                        detail_f.write(f"NMI: {best_metrics['NMI']:.2f}%\n")
                        detail_f.write(f"ARI: {best_metrics['ARI']:.2f}%\n")
                    
                    log_print(f"详细日志已保存: {detail_log_file}", log_f)
                    
                except Exception as e:
                    # 异常处理
                    log_print(f"\n❌ 配置训练失败!", log_f)
                    log_print(f"错误信息: {str(e)}", log_f)
                    log_print("详细错误堆栈:", log_f)
                    log_print(traceback.format_exc(), log_f)
                    
                    # 记录失败结果
                    result = {
                        'lambda': lambda_param,
                        'gamma': gamma_param,
                        'best_epoch': -1,
                        'ACC': 0.0,
                        'NMI': 0.0,
                        'ARI': 0.0,
                        'time': 0.0,
                        'status': 'failed',
                        'error': str(e)
                    }
                    all_results.append(result)
                    
                    log_print("继续下一个配置...\n", log_f)
                    continue
        
        # 打印最终汇总
        log_print("\n\n" + "="*80, log_f)
        log_print("网格搜索完成 - 最终汇总", log_f)
        log_print("="*80, log_f)
        log_print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", log_f)
        log_print(f"\n总配置数: {total_configs}", log_f)
        log_print(f"成功配置数: {sum(1 for r in all_results if r['status'] == 'success')}", log_f)
        log_print(f"失败配置数: {sum(1 for r in all_results if r['status'] == 'failed')}", log_f)
        
        # 打印所有结果表格
        log_print("\n" + "-"*80, log_f)
        log_print("所有配置结果:", log_f)
        log_print("-"*80, log_f)
        log_print(f"{'Lambda':<10}{'Gamma':<10}{'Best Epoch':<12}{'ACC(%)':<10}{'NMI(%)':<10}{'ARI(%)':<10}{'Time(s)':<10}{'Status':<10}", log_f)
        log_print("-"*80, log_f)
        
        for result in all_results:
            if result['status'] == 'success':
                log_print(f"{result['lambda']:<10.2f}{result['gamma']:<10.1f}{result['best_epoch']:<12}"
                         f"{result['ACC']:<10.2f}{result['NMI']:<10.2f}{result['ARI']:<10.2f}"
                         f"{result['time']:<10.2f}{result['status']:<10}", log_f)
            else:
                log_print(f"{result['lambda']:<10.2f}{result['gamma']:<10.1f}{'N/A':<12}"
                         f"{'N/A':<10}{'N/A':<10}{'N/A':<10}{'N/A':<10}{result['status']:<10}", log_f)
        
        log_print("-"*80 + "\n", log_f)
        
        # 打印全局最佳结果
        if global_best_config:
            log_print("🏆 全局最佳配置:", log_f)
            log_print(f"  Lambda: {global_best_config['lambda']}", log_f)
            log_print(f"  Gamma: {global_best_config['gamma']}", log_f)
            log_print(f"  最佳ACC: {global_best_metrics['ACC']:.2f}%", log_f)
            log_print(f"  最佳NMI: {global_best_metrics['NMI']:.2f}%", log_f)
            log_print(f"  最佳ARI: {global_best_metrics['ARI']:.2f}%", log_f)
        
        log_print("\n" + "="*80, log_f)
        log_print(f"所有日志已保存到: {log_dir}", log_f)
        log_print("="*80, log_f)
    
    # 保存结果为CSV
    import csv
    csv_file = f'{log_dir}/results.csv'
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        if all_results:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
    print(f"\n✅ 结果已保存为CSV: {csv_file}")
    
    return all_results, global_best_config, global_best_metrics


# ========== 主函数 ==========
if __name__ == '__main__':
    print("开始BDGP数据集网格搜索...\n")
    results, best_config, best_metrics = grid_search_bdgp()
    print("\n✅ 网格搜索完成!")