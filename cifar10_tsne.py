import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import h5py
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import normalize
from sklearn.manifold import TSNE
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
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


# ========== CIFAR-10 数据加载器（支持HDF5格式）==========
def load_cifar10_data(data_path='./data'):
    """
    CIFAR-10 数据加载器 - 支持MATLAB v7.3 (HDF5)格式
    """
    mat_file = f"{data_path}/cifar10.mat"
    print(f"Loading CIFAR-10 from {mat_file}...")

    with h5py.File(mat_file, 'r') as f:
        # 获取视图数据 (X是引用数组)
        X_refs = f['X']
        n_views = X_refs.shape[0]

        X_list = []
        for v in range(n_views):
            # 解引用获取实际数据
            view_ref = X_refs[v, 0]
            view_data = np.array(f[view_ref], dtype=np.float32)
            # 数据格式是 (features, samples)，需要转置为 (samples, features)
            view_data = view_data.T
            print(f"  视图{v+1}: {view_data.shape} (n×d)")
            X_list.append(view_data)

        # 获取标签
        label_refs = f['truelabel']
        label_ref = label_refs[0, 0]
        labels = np.array(f[label_ref], dtype=np.int32).flatten()

        # 标签从1开始，转为从0开始
        if labels.min() == 1:
            labels = labels - 1

    n_samples = X_list[0].shape[0]
    n_clusters = len(np.unique(labels))

    print(f"  数据集信息: {n_samples}样本, {n_views}视图, {n_clusters}类")

    # L2归一化
    X_normalized = []
    for X_v in X_list:
        X_v_norm = normalize(X_v, norm='l2', axis=1)
        X_normalized.append(torch.FloatTensor(X_v_norm))

    print(f"✅ CIFAR-10 加载完成！\n")

    return X_normalized, labels, n_clusters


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


# ========== t-SNE 可视化函数 ==========
def plot_tsne(features, labels, labels_pred, metrics, epoch, save_path='./results'):
    """
    绘制 t-SNE 可视化图
    
    Args:
        features: 特征表示 (n_samples, n_features)
        labels: 真实标签
        labels_pred: 预测标签
        metrics: 聚类指标字典
        epoch: 当前epoch
        save_path: 保存路径
    """
    os.makedirs(save_path, exist_ok=True)
    
    print("\n🎨 正在计算 t-SNE 降维...（这可能需要几分钟）")
    
    # t-SNE 降维到 2D
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42, verbose=1)
    features_2d = tsne.fit_transform(features)
    
    # 创建图形 - 两个子图
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # CIFAR-10 类别名称
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # 颜色映射
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    # 左图：真实标签
    ax1 = axes[0]
    for i in range(10):
        mask = labels == i
        ax1.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=[colors[i]], label=class_names[i], alpha=0.6, s=5)
    ax1.set_title('Ground Truth Labels', fontsize=14, fontweight='bold')
    ax1.set_xlabel('t-SNE Dimension 1')
    ax1.set_ylabel('t-SNE Dimension 2')
    ax1.legend(loc='best', fontsize=8, markerscale=3)
    ax1.grid(True, alpha=0.3)
    
    # 右图：预测标签
    ax2 = axes[1]
    for i in range(10):
        mask = labels_pred == i
        ax2.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=[colors[i]], label=f'Cluster {i}', alpha=0.6, s=5)
    ax2.set_title('Predicted Clusters', fontsize=14, fontweight='bold')
    ax2.set_xlabel('t-SNE Dimension 1')
    ax2.set_ylabel('t-SNE Dimension 2')
    ax2.legend(loc='best', fontsize=8, markerscale=3)
    ax2.grid(True, alpha=0.3)
    
    # 添加总标题
    fig.suptitle(f"CIFAR-10 Clustering Results (Epoch {epoch})\n"
                 f"ACC: {metrics['ACC']:.2f}% | NMI: {metrics['NMI']:.2f}% | ARI: {metrics['ARI']:.2f}%",
                 fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # 保存图片
    save_file = f"{save_path}/cifar10_tsne_epoch{epoch}.png"
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    print(f"✅ t-SNE 图已保存到: {save_file}")
    
    plt.show()
    
    return features_2d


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
def train_and_evaluate(epochs=100, lr=0.001, blocks=5,
                       lambda_param=0.1, gamma_param=1.0, alpha_param=0.01,
                       eval_interval=10, use_amp=True):
    """训练并评估CIFAR-10"""

    # 加载数据
    X_list, labels, n_clusters = load_cifar10_data('./data')

    n = X_list[0].shape[0]
    m = len(X_list)
    d_list = [X.shape[1] for X in X_list]

    t = n_clusters
    l = n_clusters

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"模型配置: n={n}, m={m}, t={t}, l={l}, blocks={blocks}")
    print(f"L1稀疏约束 alpha={alpha_param}")

    use_amp = use_amp and AMP_AVAILABLE and device.type == 'cuda'
    print(f"混合精度训练: {'启用' if use_amp else '禁用'}\n")

    # 创建模型
    model = ESTMC_UnfoldingNet_L1(
        n=n, t=t, l=l, m=m, d_list=d_list,
        blocks=blocks, lambda_param=lambda_param, gamma_param=gamma_param,
        alpha_param=alpha_param, device=device
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_list = [X.to(device) for X in X_list]
    criterion = nn.MSELoss()

    scaler = GradScaler() if use_amp else None

    best_acc = 0.0
    best_metrics = None
    best_model_state = None

    print("开始训练...\n")
    total_start_time = time.time()

    for epoch in range(epochs):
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
        if (epoch + 1) % eval_interval == 0:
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

            print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.6f} | "
                  f"ACC: {metrics['ACC']:.2f}% | NMI: {metrics['NMI']:.2f}% | ARI: {metrics['ARI']:.2f}% | "
                  f"Time: {epoch_time:.2f}s")

            if metrics['ACC'] > best_acc:
                best_acc = metrics['ACC']
                best_metrics = metrics
                best_F_np = F_np  # 保存最佳表示
                best_labels_pred = labels_pred
                best_model_state = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'gamma': current_gamma,
                    'lambda': current_lambda,
                    'alpha': current_alpha
                }
                print(f"  ✅ 新的最佳ACC: {best_acc:.2f}% (Epoch {epoch+1})")
            
            # 🎯 早停：当 ACC, NMI, ARI 全部达到 100% 时退出
            if metrics['ACC'] >= 99.995 and metrics['NMI'] >= 99.995 and metrics['ARI'] >= 99.995:
                print(f"\n🎉 完美聚类达成！ACC={metrics['ACC']:.2f}%, NMI={metrics['NMI']:.2f}%, ARI={metrics['ARI']:.2f}%")
                print("提前停止训练，开始绘制 t-SNE 图...")

                # 绘制 t-SNE
                plot_tsne(F_np, labels, labels_pred, metrics, epoch + 1)

                # 保存模型
                total_time = time.time() - total_start_time
                save_path = f"./checkpoints/cifar10_tsne_perfect.pth"
                os.makedirs('./checkpoints', exist_ok=True)
                torch.save(best_model_state, save_path)
                print(f"\n✅ 模型已保存到: {save_path}")
                print(f"总训练时间: {total_time:.2f}s")

                # 保存t-SNE所需的数据
                tsne_dir = './tsne'
                os.makedirs(tsne_dir, exist_ok=True)
                tsne_data = {
                    'features': F_np,
                    'labels': labels,
                    'labels_pred': labels_pred,
                    'metrics': metrics,
                    'epoch': epoch + 1,
                    'dataset': 'CIFAR10'
                }
                tsne_save_path = f"{tsne_dir}/CIFAR10_tsne_data.npz"
                np.savez(tsne_save_path, **tsne_data)
                print(f"✅ t-SNE数据已保存到: {tsne_save_path}")

                return best_metrics

    total_time = time.time() - total_start_time

    # 最终结果
    print("\n" + "="*60)
    print(f"CIFAR-10 最终结果 (最佳模型来自 Epoch {best_model_state['epoch']}):")
    print(f"ACC: {best_metrics['ACC']:.2f}%")
    print(f"NMI: {best_metrics['NMI']:.2f}%")
    print(f"ARI: {best_metrics['ARI']:.2f}%")
    print(f"总训练时间: {total_time:.2f}s ({total_time/epochs:.2f}s/epoch)")
    print("="*60)
    print(f"学习到的参数: gamma={best_model_state['gamma']:.4f}, lambda={best_model_state['lambda']:.4f}, alpha={best_model_state['alpha']:.4f}\n")

    # 绘制最佳模型的 t-SNE
    print("训练完成，绘制最佳模型的 t-SNE 图...")
    plot_tsne(best_F_np, labels, best_labels_pred, best_metrics, best_model_state['epoch'])

    # 保存模型
    save_path = f"./checkpoints/cifar10_tsne_best.pth"
    os.makedirs('./checkpoints', exist_ok=True)
    torch.save(best_model_state, save_path)
    print(f"✅ 最佳模型已保存到: {save_path}")

    # 保存t-SNE所需的数据
    tsne_dir = './tsne'
    os.makedirs(tsne_dir, exist_ok=True)
    tsne_data = {
        'features': best_F_np,
        'labels': labels,
        'labels_pred': best_labels_pred,
        'metrics': best_metrics,
        'epoch': best_model_state['epoch'],
        'dataset': 'CIFAR10'
    }
    tsne_save_path = f"{tsne_dir}/CIFAR10_tsne_data.npz"
    np.savez(tsne_save_path, **tsne_data)
    print(f"✅ t-SNE数据已保存到: {tsne_save_path}\n")

    return best_metrics


# ========== 主函数 ==========
def main():
    parser = argparse.ArgumentParser(description='ESTMC展开网络 - CIFAR-10多视图子空间聚类')

    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--blocks', type=int, default=5, help='展开层数')
    parser.add_argument('--lambda_param', type=float, default=0.1, help='噪声正则化参数')
    parser.add_argument('--gamma_param', type=float, default=15.0, help='张量低秩约束参数')
    parser.add_argument('--alpha_param', type=float, default=0.1, help='L1稀疏约束参数')
    parser.add_argument('--eval_interval', type=int, default=1, help='评估间隔')
    parser.add_argument('--no_amp', action='store_true', help='禁用混合精度训练')

    args = parser.parse_args()

    print("="*60)
    print("ESTMC展开网络 - CIFAR-10多视图子空间聚类")
    print("="*60)
    print(f"训练轮数: {args.epochs}")
    print(f"学习率: {args.lr}")
    print(f"展开层数: {args.blocks}")
    print(f"Lambda参数: {args.lambda_param}")
    print(f"Gamma参数: {args.gamma_param}")
    print(f"Alpha参数(L1): {args.alpha_param}")
    print(f"评估间隔: 每{args.eval_interval}个epoch")
    print(f"混合精度: {'禁用' if args.no_amp else '自动'}")
    print("="*60 + "\n")

    train_and_evaluate(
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
